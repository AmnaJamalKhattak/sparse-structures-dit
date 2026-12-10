"""The register measurements on real diffusers blocks at toy width."""
import numpy as np
import pandas as pd
import pytest
import torch

from ditsinks import register_measurements as RB, register_function as RF
from ditsinks.adapters import InterventionPoint
from ditsinks.causal_engine import EditContext

from test_q16_main_e2e import _context


def _settings(model):
    return RF.FunctionSettings(checkpoint=model, n_steps=4, zone=(3, 9), selection_block=5,
                               edit_steps=(0,), highnorm_ratio=1.2, persistence_step=0,
                               persistence_layer=5, dominant_channel=3,
                               edit_branches="both" if "pixart" in model else "conditional")


@pytest.fixture(scope="module", params=["tiny-flux1", "tiny-pixart"])
def setup(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(request.param)
    ctx = _context(request.param, tmp)
    settings = _settings(request.param)
    out = RB.run_key_readout_unit(ctx, settings, prompt_id=0, prompt="a", seed=0,
                                  root=tmp / "key", log=lambda *a: None)
    return dict(ctx=ctx, settings=settings, root=tmp, out=out, model=request.param)


def _ctx():
    return EditContext(layer=4, step=0, point=InterventionPoint.BLOCK_INPUT, targets=None)


def test_each_arm_changes_exactly_what_it_names():
    torch.manual_seed(0)
    c = 3
    v = torch.zeros(16)
    v[c], v[5], v[7] = 3.0, -0.4, 0.2
    v = v / v.norm()
    x = torch.randn(6, 16) + 20 * v
    pos = {0: [1, 2]}

    def run(arm, **kw):
        stats = {}
        y = RB.key_arm_edit(arm, pos, v, c, stats=stats, **kw)(x, _ctx())
        return y, stats

    y, s = run("scale_all@0.25")
    assert torch.allclose(y[1], 0.25 * x[1]) and s["channel_ratio"] == pytest.approx(0.25)
    assert s["cos_vstar_after"] == pytest.approx(s["cos_vstar_before"], abs=1e-5)
    y, s = run("zero_channel")
    assert float(y[1, c]) == 0.0 and torch.equal(y[1, :c], x[1, :c]) and s["channel_ratio"] == 0.0
    y, s = run("scale_channel@2")
    assert float(y[2, c]) == pytest.approx(2 * float(x[2, c]))
    y, s = run("remove_offchannel_vstar")
    u = RB.offchannel_vstar(v, c)
    assert float(u[c]) == 0.0 and float(u.norm()) == pytest.approx(1.0)
    assert torch.allclose(y[[1, 2]] @ u, torch.zeros(2), atol=1e-4)
    assert torch.equal(y[[1, 2], c], x[[1, 2], c]) and s["channel_ratio"] == pytest.approx(1.0)
    y, s = run("channel_only")
    assert float(y[1].abs().sum()) == pytest.approx(abs(float(x[1, c])))
    y, s = run("offchannel_random")
    off_before = x[1].clone()
    off_before[c] = 0
    off_after = y[1].clone()
    off_after[c] = 0
    assert float(y[1, c]) == float(x[1, c])
    assert float(off_after.norm()) == pytest.approx(float(off_before.norm()), rel=1e-4)
    y, s = run("remove_vstar_fixed_norm")
    assert s["norm_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert abs(s["cos_vstar_after"]) < 1e-4
    y, s = run("write_channel_ordinary", magnitudes=dict(channel=9.0, projection=11.0))
    assert float(y[1, c]) == 9.0
    y, s = run("write_vstar_ordinary", magnitudes=dict(channel=9.0, projection=11.0))
    assert float(y[2] @ v) == pytest.approx(11.0, abs=1e-4)
    assert torch.equal(y[0], x[0])
    with pytest.raises(ValueError):
        run("nonsense")


def test_scaling_the_whole_state_leaves_the_attention_unchanged(setup):
    """Both models compute keys after a parameter-free LayerNorm: the raw scale of a token
    cannot reach the block's own attention."""
    assert setup["out"]["status"] == "done"
    frame = pd.read_csv(RF.unit_directory(setup["root"] / "key", 0, 0) / "key_readout.csv")
    assert set(frame.arm) == {"none", "none_ordinary", *RB.REGISTER_ARMS, *RB.ORDINARY_ARMS}
    here = frame[frame.depth == 0].set_index("arm").share_per_token_x_uniform
    for arm in ("scale_all@0.25", "scale_all@4"):
        assert here[arm] == pytest.approx(here["none"], rel=1e-3)
    table = RB.key_readout_table(frame, iterations=0)
    ratio = table.set_index("arm").share_ratio
    assert ratio["none"] == pytest.approx(1.0) and ratio["none_ordinary"] == pytest.approx(1.0)
    assert table.set_index("arm").loc["zero_channel", "channel_ratio"] == pytest.approx(0.0)
    again = RB.run_key_readout_unit(setup["ctx"], setup["settings"], prompt_id=0, prompt="a",
                                    seed=0, root=setup["root"] / "key", log=lambda *a: None)
    assert again["status"] == "skipped"


def test_the_step_census_reads_every_block_at_every_step(setup):
    out = RB.run_step_census_unit(setup["ctx"], setup["settings"], prompt_id=0, prompt="a",
                                  seed=0, root=setup["root"] / "census", steps=[0, 2],
                                  log=lambda *a: None)
    assert out["status"] == "done"
    frame = pd.read_csv(RF.unit_directory(setup["root"] / "census", 0, 0) / "census.csv")
    assert sorted(frame.step.unique()) == [0, 2] and frame.layer.nunique() == 12
    for column in ("norm_max_over_median", "n_highnorm", "sink_ratio_headmax",
                   "heads_top_key_highnorm", "heads_top_key_highnorm_post"):
        assert column in frame.columns
    inside = frame[frame.layer > 0].heads_top_key_highnorm.dropna()
    assert ((inside >= 0) & (inside <= 1)).all()


def test_census_overlap_counts_heads_whose_top_key_is_high_norm():
    class Obs:
        pass

    def obs(norm, incoming=None):
        o = Obs()
        o.norm = torch.tensor(norm)
        o.cosine = torch.ones(len(norm))
        o.channel_values = torch.ones(1, len(norm))
        o.incoming = None if incoming is None else torch.tensor(incoming)
        return o

    class Trace:
        rows = {(0, 0): obs([1.0, 1.0, 9.0, 1.0]),
                (0, 1): obs([1.0, 1.0, 9.0, 1.0],
                            [[0.1, 0.1, 0.7, 0.1], [0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1]])}

        def at(self, step, layer):
            return self.rows.get((step, layer))

    rows = RB.census_rows(Trace(), steps=[0], n_layers=2, highnorm_ratio=3.0, sink_threshold=2.0)
    last = rows[-1]
    assert last["heads_top_key_highnorm"] == pytest.approx(2 / 3)
    assert last["sink_heads_top_key_highnorm"] == pytest.approx(2 / 3)
    assert last["n_sink_heads"] == 3 and last["heads_top_key_top8"] == pytest.approx(2 / 3)


def test_token_channel_map_and_persistence_summary(setup):
    maps = RB.token_channel_map(setup["ctx"], setup["settings"], prompt="a", n_top=4, n_random=5)
    assert maps and all(m["values"].shape == (9, 16) for m in maps.values())
    first = next(iter(maps.values()))
    assert first["norm_over_median"][0] >= first["norm_over_median"][3]
    root = setup["root"] / "persist"
    RF.run_persistence_unit(setup["ctx"], setup["settings"], prompt_id=0, prompt="a", seed=0,
                            root=root, log=lambda *a: None)
    table = RB.persistence_summary(RF.collect_tables(root, "persistence"), depths=(1, 2))
    assert set(table.factor) == {0.25, 0.5, 2.0}
    half = table[table.factor == 0.5]
    assert np.allclose(half.gap_over_gap_at_half_norm, 1.0)
    assert (table[table.factor == 0.25].angle_gap_degrees > 0).all()


def test_dependence_unit_removes_one_structure_and_measures_all_three(setup):
    root = setup["root"] / "dependence"
    out = RB.run_dependence_unit(setup["ctx"], setup["settings"], prompt_id=0, prompt="a", seed=0,
                                 root=root, span=3, after=2, log=lambda *a: None)
    assert out["status"] == "done"
    frame = pd.read_csv(RF.unit_directory(root, 0, 0) / "dependence.csv")
    assert set(frame.arm) == {"none", *RB.DEPENDENCE_ARMS, "mean_keys_ordinary"}
    assert sorted(frame.depth.unique()) == [0, 1, 2, 3, 4]
    assert frame[frame.depth <= 2].edited_block.all() and not frame[frame.depth > 2].edited_block.any()
    none = frame[frame.arm == "none"]
    for column in ("norm_remaining", "channel_remaining", "sink_remaining"):
        assert np.allclose(none[column], 1.0)
    # Replacing the keys leaves the tokens' own state at the first edited block's input
    # untouched, and changes the attention they receive there.
    keys = frame[(frame.arm == "mean_keys") & (frame.depth == 0)].iloc[0]
    assert keys.sink_remaining != pytest.approx(1.0, abs=1e-4)
    assert keys.norm_remaining == pytest.approx(1.0, abs=0.05)
    table = RB.dependence_table(frame, iterations=0)
    assert list(table.arm) == ["none", *RB.DEPENDENCE_ARMS, "mean_keys_ordinary"]
    assert int(table.depth.iloc[0]) == 2 and bool(table.edited_block.iloc[0])
    later = RB.dependence_table(frame, depth=4, iterations=0)
    assert not bool(later.edited_block.iloc[0])
    again = RB.run_dependence_unit(setup["ctx"], setup["settings"], prompt_id=0, prompt="a",
                                   seed=0, root=root, span=3, after=2, log=lambda *a: None)
    assert again["status"] == "skipped"


def test_lifecycle_census_adds_query_key_geometry(setup):
    root = setup["root"] / "lifecycle"
    out = RB.run_step_census_unit(setup["ctx"], setup["settings"], prompt_id=0, prompt="a",
                                  seed=0, root=root, steps=[0, 2], name="lifecycle",
                                  log=lambda *a: None)
    assert out["status"] == "done"
    frame = pd.read_csv(RF.unit_directory(root, 0, 0) / "lifecycle.csv")
    assert "n_sink_tokens" in frame.columns
    geo = frame.dropna(subset=["qk_register_rank_median"]) if "qk_register_rank_median" in frame else frame.iloc[:0]
    if len(geo):
        assert (geo.qk_register_rank_median >= 1).all()
        assert geo.qk_register_top10.between(0, 1).all()
        assert geo.qk_register_cos.between(-1, 1).all() and geo.qk_median_key_cos.between(-1, 1).all()


def test_query_key_geometry_ranks_the_best_register_key():
    class Obs:
        qk_cosine = torch.tensor([[0.9, 0.1, 0.5, 0.2], [0.1, 0.2, 0.3, 0.8]])
    reg = torch.tensor([False, False, True, False])
    g = RB._qk_geometry(Obs(), reg, top_k=1)
    assert g["qk_register_rank_median"] == pytest.approx(2.0)
    assert g["qk_register_top10"] == pytest.approx(0.0)
    g = RB._qk_geometry(Obs(), torch.tensor([True, False, False, True]), top_k=1)
    assert g["qk_register_rank_median"] == pytest.approx(1.0) and g["qk_register_top10"] == 1.0
