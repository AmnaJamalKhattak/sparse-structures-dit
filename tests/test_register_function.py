"""The register-function experiments on real diffusers blocks at toy width.

The synthetic models re-draw their inputs at every step, so an edit at one step never
reaches the next: every check reads the step it edits.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from ditsinks import register_function as RF
from ditsinks.adapters import InterventionPoint
from ditsinks.causal_engine import EditContext

from test_q16_main_e2e import _context


def _settings(model, **overrides):
    base = dict(checkpoint=model, n_steps=4, zone=(5, 9), selection_block=5,
                edit_steps=(0, 1), highnorm_ratio=1.2, probe_steps=(0,), probe_layers=(5, 7),
                persistence_step=0, persistence_layer=5, direction_step=0, dominant_channel=3,
                edit_branches="both" if "pixart" in model else "conditional")
    base.update(overrides)
    return RF.FunctionSettings(**base)


@pytest.fixture(scope="module", params=["tiny-flux1", "tiny-pixart"])
def setup(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(request.param)
    ctx = _context(request.param, tmp)
    settings = _settings(request.param)
    result = RF.run_routing_unit(ctx, settings, prompt_id=0, prompt="a", seed=0,
                                 root=tmp / "routing", donor_prompt="b", donor_prompt_id=1,
                                 donor_seed=1, check=True, log=lambda *a, **k: None)
    unit = RF.unit_directory(tmp / "routing", 0, 0)
    return dict(ctx=ctx, settings=settings, result=result, unit=unit, root=tmp,
                model=request.param)


# ------------------------------------------------------------------ settings
def test_settings_come_from_the_model_defaults_and_round_trip(tmp_path):
    s = RF.settings_for("flux1-dev")
    assert s.zone == (18, 41) and s.selection_block == 22 and s.edit_steps == tuple(range(0, 9))
    assert s.persistence_step == 21 and s.dominant_channel == 154
    assert s.probe_layers == (22, 30) and s.probe_steps == (4, 8)
    s.to_json(tmp_path / "s.json")
    assert RF.FunctionSettings.from_json(tmp_path / "s.json") == s
    p = RF.settings_for("pixart-sigma-1024")
    assert p.edit_branches == "both" and p.edit_steps == tuple(range(0, 7))
    with pytest.raises(ValueError):
        RF.FunctionSettings(checkpoint="x", n_steps=4, zone=(5, 3), selection_block=4,
                            edit_steps=(0,))


# ------------------------------------------------------------- kernel ops
def _call(positions, n=6, heads=2, dim=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    image = torch.randn(heads, n, dim, generator=g)
    return RF.KernelCall(which="v", step=0, layer=3, row=0, branch_index=0, n_rows=1,
                         positions=positions, image=image, text=None)


def test_kernel_ops_answer_at_the_named_positions():
    call = _call([1, 4])
    mean = RF.MeanOther()(call)
    keep = [0, 2, 3, 5]
    assert torch.allclose(mean[:, 0], call.image[:, keep].mean(1))
    assert torch.equal(RF.Zero()(call), torch.zeros(2, 2, 4))
    rolled = RF.Permute()(call)
    assert torch.equal(rolled[:, 0], call.image[:, 4]) and torch.equal(rolled[:, 1], call.image[:, 1])
    assert RF.Permute()(_call([2])) is None
    shift = RF.Shift({3: torch.ones(2, 4)}, scale=-2.0)(call)
    assert torch.allclose(shift, call.image[:, [1, 4]] - 2.0)
    assert RF.Shift({7: torch.ones(2, 4)})(call) is None
    matched = RF.NormMatched({3: torch.ones(2, 4)}, scale=1.0)(call)
    assert torch.allclose(matched.norm(dim=-1), call.image[:, [1, 4]].norm(dim=-1), atol=1e-5)


def test_stored_values_are_matched_by_rank_and_recycled():
    store = RF.KVStore("donor")
    store.put(0, 3, "v", torch.arange(2 * 1 * 4, dtype=torch.float).reshape(1, 2, 1, 4))
    out = RF.Stored(store)(_call([0, 3, 5]))
    assert out.shape == (2, 3, 4)
    assert torch.equal(out[:, 0], out[:, 2])                     # one donor token, recycled
    assert RF.Stored(store)(RF.KernelCall("v", 5, 3, 0, 0, 1, [0], torch.zeros(2, 4, 4), None)) is None


# ----------------------------------------------------------- residual edits
def _ctx(step=0):
    return EditContext(layer=2, step=step, point=InterventionPoint.BLOCK_INPUT, targets=None)


def test_residual_edits_do_what_they_say():
    torch.manual_seed(0)
    x = torch.randn(8, 16)
    v = torch.randn(16)
    u = v / v.norm()
    y = RF.remove_direction_edit({0: [1, 2]}, v)(x, _ctx())
    assert torch.allclose(y[[1, 2]] @ u, torch.zeros(2), atol=1e-5)
    assert torch.equal(y[0], x[0])
    assert RF.remove_direction_edit({0: [1]}, v)(x, _ctx(step=3)) is None
    y = RF.scale_edit({0: [3]}, 0.5)(x, _ctx())
    assert torch.allclose(y[3], 0.5 * x[3])
    y = RF.rotate_edit({0: [4]}, v, 20.0)(x, _ctx())
    assert torch.allclose(y[4].norm(), x[4].norm(), atol=1e-5)
    y = RF.write_direction_edit({0: [5]}, v, {0: 7.0})(x, _ctx())
    assert float(y[5] @ u) == pytest.approx(7.0, abs=1e-4)
    store = RF.KVStore()
    RF.RowRecorder({0: [6, 7]}, store)(x, _ctx())
    y = RF.transplant_rows_edit({0: [0, 1, 2]}, store)(torch.zeros(8, 16), _ctx())
    assert torch.equal(y[0], x[6]) and torch.equal(y[1], x[7]) and torch.equal(y[2], x[6])


def test_rotation_moves_the_angle_by_theta_for_an_aligned_token():
    v = torch.zeros(16)
    v[0] = 1.0
    x = torch.zeros(1, 16)
    x[0, 0] = 5.0
    y = RF.rotate_edit({0: [0]}, v, 30.0)(x, _ctx())
    cos = float(y[0] @ v / y[0].norm())
    assert np.degrees(np.arccos(cos)) == pytest.approx(30.0, abs=1e-3)


# ---------------------------------------------------------------- locality
def test_a_change_on_the_register_patch_is_enriched_there():
    a = Image.new("RGB", (64, 64), (100, 100, 100))
    b = a.copy()
    b.paste((200, 0, 0), (16, 16, 32, 32))                      # token (1, 1) of a 4x4 grid
    out = RF.localized_change(a, b, [5], (4, 4), dilate=0)
    assert out["change_share_register_patches"] == pytest.approx(1.0)
    assert out["change_enrichment_register_patches"] == pytest.approx(16.0)
    pred = RF.prediction_change(torch.ones(16, 3), torch.ones(16, 3) + torch.eye(16)[5][:, None],
                                [5], (4, 4), dilate=0)
    assert pred["prediction_change_share_register"] == pytest.approx(1.0)


# --------------------------------------------------------------- routing unit
def test_the_routing_unit_runs_every_condition_and_the_check_is_exact(setup):
    assert setup["result"]["status"] == "done"
    summary = json.loads((setup["unit"] / "unit.json").read_text())
    assert summary["record_pass_max_prediction_difference"] == 0.0
    prediction = pd.read_csv(setup["unit"] / "prediction.csv")
    check = prediction[prediction.condition == "hooks_only"]
    assert len(check) and float(check.prediction_change.abs().max()) == 0.0
    removed = prediction[prediction.condition == "remove_vstar"]
    assert float(removed.prediction_change.max()) > 0.0


def test_value_edits_leave_the_attention_alone_and_key_edits_move_it(setup):
    att = pd.read_csv(setup["unit"] / "attention.csv")
    first = att[(att.layer == 5) & (att.group == "register")].set_index("condition").mass
    for condition in ("values_mean", "values_zero", "values_from_removed"):
        assert first[condition] == pytest.approx(first["reference"], abs=1e-6)
    assert first["keys_mean"] < first["reference"]


def test_group_masses_sum_to_one_per_head_average(setup):
    att = pd.read_csv(setup["unit"] / "attention.csv")
    totals = att.groupby(["condition", "step", "layer"]).mass.sum()
    assert np.allclose(totals.to_numpy(), 1.0, atol=1e-4)
    content = pd.read_csv(setup["unit"] / "content.csv")
    zero = content[content.condition == "hooks_only"]
    assert float(zero.output_change.abs().max()) < 1e-5


def test_a_finished_unit_is_skipped(setup):
    again = RF.run_routing_unit(setup["ctx"], setup["settings"], prompt_id=0, prompt="a",
                                seed=0, root=setup["root"] / "routing", donor_prompt="b",
                                donor_prompt_id=1, donor_seed=1, check=True,
                                log=lambda *a, **k: None)
    assert again["status"] == "skipped"
    tables = RF.collect_tables(setup["root"] / "routing", "images")
    assert set(tables.condition) >= {"remove_vstar", "keys_mean", "values_mean"}


# ---------------------------------------------------------------- persistence
def test_persistence_rows_follow_the_scale_of_the_edit(setup):
    root = setup["root"] / "persistence"
    out = RF.run_persistence_unit(setup["ctx"], setup["settings"], prompt_id=0, prompt="a",
                                  seed=0, root=root, log=lambda *a, **k: None)
    assert out["status"] == "done"
    frame = pd.read_csv(RF.unit_directory(root, 0, 0) / "persistence.csv")
    assert set(frame.condition) == {c.key for c in RF.PERSISTENCE_CONDITIONS}
    first = frame[frame.layer == 5].set_index("condition")
    assert first.loc["norm_x0.25", "norm_ratio"] < first.loc["norm_x0.5", "norm_ratio"] < 1.0
    assert first.loc["norm_x2", "norm_ratio"] > 1.0
    assert first.loc["rotate20", "cos_vstar_edited"] < first.loc["rotate20", "cos_vstar_reference"]
    for column in ("perturbation_retained", "update_ratio", "restoring_gain_vstar",
                   "sink_share_vs_uniform_edited", "sink_share_vs_uniform_reference"):
        assert column in frame.columns


# ------------------------------------------------------------------ direction
def test_direction_report_recovers_planted_directions():
    rng = np.random.default_rng(0)
    d = 32
    v = np.zeros(d)
    v[0], v[1] = 3.0, 1.0
    v /= np.linalg.norm(v)
    channel = np.zeros(d)
    channel[0] = 1.0
    rows, meta = [], []
    for prompt in range(6):
        for role, base, n in (("highnorm", v, 6), ("channel_matched", channel, 6),
                              ("ordinary", None, 12)):
            for _ in range(n):
                x = rng.normal(size=d) * 0.05 + (base * 10 if base is not None else rng.normal(size=d))
                rows.append(x)
                meta.append(dict(prompt_id=prompt, seed=0, step=0, layer=4, role=role, token=0))
    pop, pairs = RF.direction_report(np.array(rows), meta, torch.tensor(v), dominant_channel=0)
    get = lambda p, e, c: float(pop[(pop.population == p) & (pop.exclusion == e)][c].iloc[0])
    assert get("highnorm", "none", "cos_with_vstar") > 0.99
    assert get("highnorm", "none", "concentration") > 0.95
    assert get("ordinary", "none", "concentration") < 0.5
    # The channel-only population matches v* through the channel alone, and loses it once
    # that channel is excluded; the planted register direction keeps its match.
    assert get("channel_matched", "none", "cos_with_vstar") > 0.9
    assert get("channel_matched", "dominant", "cos_with_vstar") < 0.5
    assert get("highnorm", "dominant", "cos_with_vstar") > 0.99
    assert set(pairs.exclusion) == {"none", "dominant", "top2", "top5"}
    assert int(pop[pop.exclusion == "top5"].channels_dropped.iloc[0]) == 5


def test_direction_rows_and_the_transfer_arm_run(setup):
    rows, meta = RF.collect_direction_rows(setup["ctx"], setup["settings"], prompt_id=0,
                                           prompt="a", seed=0, layers=[4, 5, 6], n_channel=3)
    assert rows.shape[0] == len(meta) > 0 and rows.dtype == np.float16
    roles = {m["role"] for m in meta}
    assert {"ordinary"} <= roles
    root = setup["root"] / "transfer"
    out = RF.run_transfer_unit(setup["ctx"], setup["settings"], prompt_id=0, prompt="a", seed=0,
                               root=root, readout_step=0, read_layers=3,
                               log=lambda *a, **k: None)
    assert out["status"] == "done"
    frame = pd.read_csv(RF.unit_directory(root, 0, 0) / "transfer.csv")
    assert set(frame.direction) == {"none", *RF.TRANSFER_DIRECTIONS}
    written = frame[(frame.direction == "vstar") & (frame.layer == 5)]
    assert float(written.target_cos_with_direction.iloc[0]) > 0.5


def test_transfer_directions_are_unit_and_split_v_star():
    v = torch.randn(16)
    dirs = RF.transfer_directions(v, 3, torch.randn(16))
    for d in dirs.values():
        assert float(d.norm()) == pytest.approx(1.0, abs=1e-5)
    assert float(dirs["vstar_without_channel"][3]) == 0.0
    assert float(dirs["dominant_channel"].abs().sum()) == pytest.approx(1.0)


# --------------------------------------------------------------------- probes
def test_probe_grid_is_a_full_factorial():
    grid = RF.probe_prompt_grid()
    assert len(grid) == 4 * 4 * 2 * 2
    assert len({g["prompt"] for g in grid}) == len(grid)


def test_probe_features_and_scores(setup):
    with pytest.raises(ValueError):
        RF.collect_probe_features(setup["ctx"], setup["settings"], prompt_id=0, prompt="a",
                                  seed=0, layers=[5])
    feats = RF.collect_probe_features(setup["ctx"], setup["settings"], prompt_id=0, prompt="a",
                                      seed=0, layers=[6, 7])
    assert any(k.startswith("register_value_mean@") for k in feats)
    assert any(k.startswith("ordinary_state_mean@") for k in feats)


def test_probe_scores_find_an_informative_feature_and_not_noise():
    rng = np.random.default_rng(0)
    labels, features = [], {}
    for pid in range(24):
        colour = ["red", "blue", "green"][pid % 3]
        labels.append(dict(prompt_id=pid, color=colour, object=["a", "b"][pid % 2]))
        onehot = np.eye(3)[pid % 3]
        for seed in range(2):
            features[(pid, seed)] = {
                "informative@s0_l1": np.concatenate([onehot * 3, rng.normal(size=5)]),
                "noise@s0_l1": rng.normal(size=8)}
    table = RF.probe_scores(features, labels, targets=("color",), n_splits=4)
    acc = table.set_index("feature").accuracy
    assert acc["informative"] > 0.9 and acc["noise"] < 0.7
    assert float(table.chance.iloc[0]) == pytest.approx(1 / 3)


def test_effect_summary_reports_shares_of_a_reference():
    frame = pd.DataFrame([dict(prompt_id=p, seed=0, condition=c, lpips=v * (1 + 0.01 * p))
                          for p in range(5) for c, v in (("remove_vstar", 0.2), ("values_mean", 0.05))])
    table = RF.effect_summary(frame, "lpips", reference="remove_vstar", iterations=200)
    share = table.set_index("condition")["share_of_remove_vstar"]
    assert share["remove_vstar"] == pytest.approx(1.0)
    assert share["values_mean"] == pytest.approx(0.25, rel=1e-6)
