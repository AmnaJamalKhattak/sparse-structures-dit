"""Measurements on the register state and the three sparse structures.

Five measurements, each answering one question.

**What does the attention key read?** (:func:`run_key_readout_unit`). One hypothesis
is that the raw dot product with ``v*``, that is the magnitude of the massive
channel, decides which token is the sink. Both models compute keys after a parameter-free
LayerNorm, so the raw scale never reaches the key; what remains to be tested is *which part
of the direction* the key reads. One edit is made to the register tokens at the input of one
block, at one denoising step, and the attention of that same block is read (so nothing
downstream is involved):

=========================== ======================== =========================
arm                         raw channel magnitude    direction
=========================== ======================== =========================
``scale_all@s``             multiplied by ``s``      unchanged
``zero_channel``            zero                     off-channel part only
``scale_channel@s``         multiplied by ``s``      channel share changes
``remove_offchannel_vstar`` unchanged                loses the part of ``v*``
                                                     outside the channel
``channel_only``            unchanged                the channel axis alone
``offchannel_random``       unchanged                off-channel part replaced
                                                     by noise of the same norm
``remove_vstar_fixed_norm`` almost zero              ``v*`` removed, norm kept
=========================== ======================== =========================

and two sufficiency arms on count-matched ordinary tokens: ``write_channel_ordinary``
(the channel set to the registers' median value) and ``write_vstar_ordinary`` (the ``v*``
projection set to the registers' median).

**Do the three structures coincide at every denoising step?**
(:func:`run_step_census_unit`). At a grid of steps and every block: the largest norm over the
median, the number of high-norm tokens, their alignment with ``v*``, the share of their
squared norm in the dominant channel, the strongest sink, and the fraction of heads whose
top image key is a high-norm token.

**Does a larger norm make the direction persist?** Uses
:func:`ditsinks.register_function.run_persistence_unit` (one-shot norm changes at fixed
direction); :func:`persistence_summary` reduces it to the angular drift per norm factor.

**The token-by-channel picture** (:func:`token_channel_map`): absolute activations of the
largest-norm tokens and a sample of ordinary tokens over every channel.

**What causes what among the three structures?** (:func:`run_dependence_unit`). One structure
is removed at a time over a few consecutive blocks. The first arm replaces the register tokens
by ordinary tokens and the second sets the massive channel to zero. The third replaces the
register keys by the mean image key, which removes the sink and leaves the tokens' state
alone. The token norm and the massive channel are then measured on the same register tokens,
together with the attention they receive.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .adapters import InterventionPoint
from .causal_engine import EditContext, EditPlan
from .register_function import (FunctionSettings, KernelHook, MeanOther, _jsonable, _targets,
                                _unit, make_tracer, ordinary_positions, register_positions,
                                traced, unit_directory, unit_is_complete)

__all__ = [
    "REGISTER_ARMS", "ORDINARY_ARMS", "offchannel_vstar", "key_arm_edit",
    "run_key_readout_unit", "key_readout_table", "run_step_census_unit", "census_rows",
    "persistence_summary", "token_channel_map", "DEPENDENCE_ARMS", "run_dependence_unit",
    "dependence_table",
]

REGISTER_ARMS: Tuple[str, ...] = (
    "scale_all@0.25", "scale_all@4", "zero_channel", "scale_channel@0.5", "scale_channel@2",
    "remove_offchannel_vstar", "channel_only", "offchannel_random", "remove_vstar_fixed_norm",
)
ORDINARY_ARMS: Tuple[str, ...] = ("write_channel_ordinary", "write_vstar_ordinary")
# One structure removed at a time; all three are then measured on the same register tokens.
DEPENDENCE_ARMS: Tuple[str, ...] = ("replace_tokens", "zero_channel", "mean_keys")
DEPENDENCE_LABELS = {
    "replace_tokens": "register tokens replaced by ordinary tokens",
    "zero_channel": "massive channel set to zero in the register tokens",
    "mean_keys": "register keys replaced by the mean image key (sink removed)",
    "mean_keys_ordinary": "control: ordinary keys replaced by the mean image key",
}

ARM_LABELS = {
    "none": "unmodified",
    "scale_all@0.25": "whole state x0.25 (channel x0.25, direction kept)",
    "scale_all@4": "whole state x4 (channel x4, direction kept)",
    "zero_channel": "massive channel set to zero",
    "scale_channel@0.5": "massive channel x0.5",
    "scale_channel@2": "massive channel x2",
    "remove_offchannel_vstar": "off-channel part of v* removed (channel untouched)",
    "channel_only": "only the massive channel kept",
    "offchannel_random": "off-channel part replaced by noise (channel untouched)",
    "remove_vstar_fixed_norm": "v* removed, norm kept",
    "none_ordinary": "ordinary tokens, unmodified",
    "write_channel_ordinary": "ordinary tokens: massive channel written in",
    "write_vstar_ordinary": "ordinary tokens: v* projection written in",
}


# ================================================================== the edits
def offchannel_vstar(vstar: torch.Tensor, channel: int) -> torch.Tensor:
    """The unit direction of ``v*`` with its dominant channel removed."""
    v = _unit(vstar).clone()
    v[int(channel)] = 0.0
    return v / v.norm().clamp_min(1e-12)


def key_arm_edit(arm: str, positions: Mapping[int, Sequence[int]], vstar: torch.Tensor,
                 channel: int, *, magnitudes: Optional[Mapping[str, float]] = None,
                 seed: int = 0, stats: Optional[Dict[str, float]] = None) -> Callable:
    """The token edit of one arm. ``stats`` (if given) receives what the edit did to the
    edited tokens on the conditional pass: the channel, the ``v*`` projection and the norm
    as ratios to their unedited values, and the cosine with ``v*`` before and after."""
    v = _unit(vstar)
    c = int(channel)
    u_off = offchannel_vstar(v, c)
    name, _, value = arm.partition("@")
    factor = float(value) if value else 1.0
    magnitudes = dict(magnitudes or {})

    def edit(x: torch.Tensor, ctx: EditContext):
        ids = [int(t) for t in positions.get(int(ctx.step), ()) if 0 <= int(t) < int(x.shape[0])]
        if not ids:
            return None
        y = x.clone()
        vv, uu = v.to(x.device, y.dtype), u_off.to(x.device, y.dtype)
        rows = y[ids]
        if name == "scale_all":
            new = rows * factor
        elif name == "zero_channel":
            new = rows.clone()
            new[:, c] = 0.0
        elif name == "scale_channel":
            new = rows.clone()
            new[:, c] = rows[:, c] * factor
        elif name == "remove_offchannel_vstar":
            new = rows - (rows @ uu)[:, None] * uu[None, :]
        elif name == "channel_only":
            new = torch.zeros_like(rows)
            new[:, c] = rows[:, c]
        elif name == "offchannel_random":
            off = rows.clone()
            off[:, c] = 0.0
            g = torch.Generator().manual_seed(int(seed) * 7919 + int(ctx.layer))
            noise = torch.randn(rows.shape, generator=g).to(x.device, y.dtype)
            noise[:, c] = 0.0
            noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            new = noise * off.norm(dim=-1, keepdim=True)
            new[:, c] = rows[:, c]
        elif name == "remove_vstar_fixed_norm":
            rest = rows - (rows @ vv)[:, None] * vv[None, :]
            new = rest * (rows.norm(dim=-1, keepdim=True)
                          / rest.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        elif name == "write_channel_ordinary":
            new = rows.clone()
            new[:, c] = float(magnitudes["channel"])
        elif name == "write_vstar_ordinary":
            new = rows - (rows @ vv)[:, None] * vv[None, :] + float(magnitudes["projection"]) * vv
        else:
            raise ValueError(f"unknown arm {arm!r}")
        y[ids] = new
        if stats is not None and ctx.branch == "conditional":
            before, after = rows.float(), new.float()
            def ratio(a, b):
                safe = torch.where(b.abs() < 1e-12, torch.full_like(b, 1e-12), b)
                return float((a / safe).mean())
            stats.update(
                n_tokens=len(ids),
                channel_ratio=ratio(after[:, c], before[:, c]),
                projection_ratio=ratio(after @ vv.float(), before @ vv.float()),
                norm_ratio=ratio(after.norm(dim=-1), before.norm(dim=-1)),
                cos_vstar_before=float(((before @ vv.float()) / before.norm(dim=-1)).mean()),
                cos_vstar_after=float(((after @ vv.float())
                                       / after.norm(dim=-1).clamp_min(1e-12)).mean()),
                channel_energy_share_after=float((after[:, c] ** 2
                                                  / after.pow(2).sum(-1).clamp_min(1e-12)).mean()))
        return y
    return edit


# ================================================================ key read-out
def _sink_metrics(obs, tokens: Sequence[int], reference=None) -> Dict[str, float]:
    """Attention the tokens receive at one block (image keys only, averaged over image
    queries, as in the paper), and how many heads have one of them as their top key."""
    out = dict(share_per_token_x_uniform=float("nan"), share_max_head_x_uniform=float("nan"),
               share_total=float("nan"), heads_top_key_on_tokens=float("nan"),
               heads_kept=float("nan"), n_heads_affected=0)
    if obs is None or obs.incoming is None or not tokens:
        return out
    incoming = obs.incoming.float()                        # [H, N]
    n = int(incoming.shape[-1])
    idx = torch.as_tensor([int(t) for t in tokens if 0 <= int(t) < n], dtype=torch.long)
    if idx.numel() == 0:
        return out
    on = incoming[:, idx]
    top = incoming.argmax(-1)
    out.update(share_per_token_x_uniform=float(on.sum(-1).mean() / idx.numel() * n),
               share_max_head_x_uniform=float(on.max() * n),
               share_total=float(on.sum(-1).mean()),
               heads_top_key_on_tokens=float(torch.isin(top, idx).float().mean()))
    if reference is not None and reference.incoming is not None:
        ref_top = reference.incoming.float().argmax(-1)
        affected = torch.isin(ref_top, idx)
        out["n_heads_affected"] = int(affected.sum())
        if int(affected.sum()):
            out["heads_kept"] = float((top[affected] == ref_top[affected]).float().mean())
    return out


def run_key_readout_unit(ctx, settings: FunctionSettings, *, prompt_id: int, prompt: str,
                         seed: int, root, step: Optional[int] = None,
                         layer: Optional[int] = None, read_depth: int = 3,
                         register_arms: Sequence[str] = REGISTER_ARMS,
                         ordinary_arms: Sequence[str] = ORDINARY_ARMS,
                         log: Callable = print) -> Dict[str, Any]:
    """Every arm for one ``(prompt, seed)``: one edit at the input of block ``layer`` at
    denoising step ``step``; the attention of that block and the next ``read_depth`` is read.

    Register tokens are those passing the register test at the output of block
    ``layer - 1`` in the unmodified run. Runs stop after ``step``, so no image is made.
    Resumable; writes ``key_readout.csv``.
    """
    import pandas as pd

    step = int(step if step is not None else (settings.persistence_step
                                              if settings.persistence_step is not None
                                              else settings.edit_steps[-1]))
    layer = int(layer if layer is not None else settings.selection_block + 1)
    arms = list(register_arms) + list(ordinary_arms)
    fingerprint = settings.fingerprint() + f"|key_readout {step} {layer} {read_depth}|" + ",".join(arms)
    if unit_is_complete(root, prompt_id, seed, fingerprint):
        return dict(status="skipped", prompt_id=int(prompt_id), seed=int(seed))
    started = time.time()
    directory = unit_directory(root, prompt_id, seed)
    directory.mkdir(parents=True, exist_ok=True)
    keys = dict(checkpoint=settings.checkpoint, prompt_id=int(prompt_id), seed=int(seed),
                step=step, edit_layer=layer)
    n_layers = int(ctx.driver.n_layers)
    read = [l for l in range(layer, min(layer + int(read_depth), n_layers - 1) + 1)]
    traced_layers = sorted({layer - 1, *read})
    channel = int(settings.dominant_channel if settings.dominant_channel is not None
                  else ctx.dominant_channel)

    def tracer():
        return make_tracer(ctx, steps=[step], attention_steps=[step], layers=traced_layers)

    reference, _ = traced(ctx, tracer(), prompt=prompt, seed=seed, prompt_id=prompt_id,
                          condition="none", last_step=step)
    registers = register_positions(reference, steps=[step], layer=layer - 1,
                                   highnorm_ratio=settings.highnorm_ratio,
                                   alignment_quantile=settings.alignment_quantile,
                                   max_count=settings.max_registers)
    if not registers:
        (directory / "unit.json").write_text(json.dumps(dict(
            keys, complete=True, status="no_register", fingerprint=fingerprint), indent=2))
        return dict(status="no_register", **keys)
    ordinary = ordinary_positions(reference, registers, layer=layer - 1,
                                  seed=settings.ordinary_seed, salt=(prompt_id, seed, 31))
    before = reference.at(step, layer - 1)
    ids = registers[step]
    if channel not in list(ctx.channels):
        raise ValueError(f"channel {channel} is not one of the traced channels {ctx.channels}")
    channel_row = list(ctx.channels).index(channel)
    magnitudes = dict(channel=float(before.channel_values[channel_row][ids].float().median()),
                      projection=float(before.projection[ids].float().median()))
    med_norm = float(before.norm.float().median())
    rows: List[Dict[str, Any]] = []

    def collect(arm, trace, tokens, stats):
        for l in read:
            row = dict(keys, arm=arm, label=ARM_LABELS.get(arm, arm), layer=int(l),
                       depth=int(l) - layer, n_registers=len(ids),
                       register_norm_over_median=float(before.norm[ids].float().mean()) / med_norm)
            row.update(stats)
            row.update(_sink_metrics(trace.at(step, l), tokens, reference.at(step, l)))
            rows.append(row)

    collect("none", reference, ids, {})
    collect("none_ordinary", reference, ordinary[step], {})
    for arm in arms:
        on_ordinary = arm in ordinary_arms
        where = ordinary if on_ordinary else registers
        stats: Dict[str, float] = {}
        plan = EditPlan(edit=key_arm_edit(arm, where, ctx.vstar, channel, magnitudes=magnitudes,
                                          seed=seed, stats=stats),
                        point=InterventionPoint.BLOCK_INPUT, layers=[layer], steps=[step],
                        label=arm, all_batch_rows=settings.edit_branches == "both")
        trace, _ = traced(ctx, tracer(), prompt=prompt, seed=seed, prompt_id=prompt_id,
                          condition=arm, plans=[plan],
                          targets=_targets(prompt_id, seed, settings), last_step=step)
        collect(arm, trace, where[step], stats)
        log(f"    {arm}")
    pd.DataFrame(rows).to_csv(directory / "key_readout.csv", index=False)
    (directory / "unit.json").write_text(json.dumps(dict(
        keys, complete=True, status="done", fingerprint=fingerprint, prompt=prompt,
        registers=ids, magnitudes=magnitudes, dominant_channel=channel,
        total_seconds=round(time.time() - started, 1)), indent=2, default=_jsonable))
    return dict(status="done", **keys)


def key_readout_table(frame, depth: int = 0, iterations: int = 2000):
    """Per arm at ``depth`` blocks after the edit: what the edit did to the tokens, the
    attention they receive (with a prompt-clustered 95% interval), and its ratio to the
    unmodified tokens of the same unit."""
    import pandas as pd
    from .causal_stats import bootstrap_mean

    if frame is None or frame.empty:
        return pd.DataFrame()
    part = frame[frame.depth == int(depth)].copy()
    base = part[part.arm.isin(["none", "none_ordinary"])].set_index(
        ["prompt_id", "seed", "arm"]).share_per_token_x_uniform
    out = []
    order = ["none", *REGISTER_ARMS, "none_ordinary", *ORDINARY_ARMS]
    for arm in [a for a in order if a in set(part.arm)]:
        rows = part[part.arm == arm].copy()
        ref_arm = "none_ordinary" if arm in ORDINARY_ARMS or arm == "none_ordinary" else "none"
        ref = rows.apply(lambda r: base.get((r.prompt_id, r.seed, ref_arm), np.nan), axis=1)
        rows["share_ratio"] = rows.share_per_token_x_uniform / ref
        share = bootstrap_mean(rows, "share_per_token_x_uniform", iterations=iterations)
        ratio = bootstrap_mean(rows, "share_ratio", iterations=iterations)
        entry = dict(arm=arm, label=ARM_LABELS.get(arm, arm), n_units=share.n_units,
                     share_x_uniform=share.value, share_ci_low=share.ci_low,
                     share_ci_high=share.ci_high, share_ratio=ratio.value,
                     ratio_ci_low=ratio.ci_low, ratio_ci_high=ratio.ci_high,
                     heads_kept=float(rows.heads_kept.mean()),
                     heads_top_key_on_tokens=float(rows.heads_top_key_on_tokens.mean()))
        for col in ("channel_ratio", "projection_ratio", "norm_ratio", "cos_vstar_after",
                    "channel_energy_share_after"):
            entry[col] = float(rows[col].mean()) if col in rows and rows[col].notna().any() \
                else float("nan")
        out.append(entry)
    return pd.DataFrame(out)


# ================================================================= step census
def census_rows(trace, *, steps: Sequence[int], n_layers: int, highnorm_ratio: float = 3.0,
                sink_threshold: float = 10.0, top_k: int = 8) -> List[Dict[str, Any]]:
    """Per ``(step, block)`` of one unmodified generation: the three structures and their
    overlap. High-norm tokens are read at the block's *input* (the previous block's output),
    which is what the block's attention sees; ``*_post`` columns use the block's own output,
    the convention of the paper's layer panels."""
    rows = []
    for step in steps:
        for layer in range(int(n_layers)):
            obs = trace.at(int(step), layer)
            if obs is None or obs.norm is None:
                continue
            norm = obs.norm.float()
            n = int(norm.shape[0])
            median = float(norm.median())
            hn_post = norm >= highnorm_ratio * median
            row = dict(step=int(step), layer=layer, n_img=n,
                       norm_max_over_median=float(norm.max()) / max(median, 1e-9),
                       n_highnorm=int(hn_post.sum()))
            if int(hn_post.sum()):
                row["highnorm_abs_cos_vstar"] = float(obs.cosine.float()[hn_post].abs().mean())
                if obs.channel_values is not None:
                    c = obs.channel_values[0].float()
                    row["highnorm_channel_energy_share"] = float((c[hn_post] ** 2
                                                                  / norm[hn_post] ** 2).mean())
            if obs.incoming is not None:
                incoming = obs.incoming.float()
                top = incoming.argmax(-1)
                strength = incoming.max(-1).values * n
                sink_heads = strength >= sink_threshold
                row.update(sink_ratio_headmax=float(strength.max()),
                           sink_ratio_headmean=float(strength.mean()),
                           n_sink_heads=int(sink_heads.sum()), n_heads=int(top.numel()))

                def overlap(mask, tag):
                    if mask is None or not bool(mask.any()):
                        row[f"heads_top_key_highnorm{tag}"] = 0.0 if mask is not None else float("nan")
                        row[f"sink_heads_top_key_highnorm{tag}"] = float("nan")
                        return
                    hit = mask[top]
                    row[f"heads_top_key_highnorm{tag}"] = float(hit.float().mean())
                    row[f"sink_heads_top_key_highnorm{tag}"] = (
                        float(hit[sink_heads].float().mean()) if bool(sink_heads.any())
                        else float("nan"))

                overlap(hn_post, "_post")
                prev = trace.at(int(step), layer - 1) if layer > 0 else None
                if prev is not None and prev.norm is not None:
                    pn = prev.norm.float()
                    hn_in = pn >= highnorm_ratio * float(pn.median())
                    overlap(hn_in, "")
                    row["n_highnorm_input"] = int(hn_in.sum())
                    if bool(hn_in.any()):
                        k = min(int(top_k), int(hn_in.sum()))
                        capped = torch.zeros_like(hn_in)
                        capped[torch.topk(torch.where(hn_in, pn, torch.zeros_like(pn)), k).indices] = True
                        row["heads_top_key_top8"] = float(capped[top].float().mean())
                        row.update(_qk_geometry(obs, capped))
                else:
                    overlap(None, "")
                sink_tokens = top[sink_heads]
                row["n_sink_tokens"] = int(torch.unique(sink_tokens).numel()) if sink_tokens.numel() else 0
            rows.append(row)
    return rows


def _qk_geometry(obs, registers: torch.Tensor, top_k: int = 10) -> Dict[str, float]:
    """The paper's query-key geometry for one block: each image key's cosine with the head's
    mean image query (recorded by the tracer), the rank of the best register key among all
    image keys (1 = most aligned), the share of heads with a register key in their top
    ``top_k``, and the register and median image-key cosines (medians over heads)."""
    qk = getattr(obs, "qk_cosine", None)
    if qk is None or not bool(registers.any()):
        return {}
    qk = qk.float()                                        # [H, N]
    best = qk[:, registers].max(dim=-1).values             # [H]
    rank = 1 + (qk > best[:, None]).sum(dim=-1)            # [H]
    return dict(qk_register_rank_median=float(rank.float().median()),
                qk_register_top10=float((rank <= int(top_k)).float().mean()),
                qk_register_cos=float(best.median()),
                qk_median_key_cos=float(qk.median(dim=-1).values.median()))


def run_step_census_unit(ctx, settings: FunctionSettings, *, prompt_id: int, prompt: str,
                         seed: int, root, steps: Sequence[int], sink_threshold: float = 10.0,
                         name: str = "census", log: Callable = print) -> Dict[str, Any]:
    """One unmodified generation, read at every block at each of ``steps``. Resumable;
    writes ``<name>.csv`` (``census.csv`` by default)."""
    import pandas as pd

    steps = sorted({int(s) for s in steps})
    tag = "census" if name == "census" else f"census {name} v2"
    fingerprint = settings.fingerprint() + f"|{tag} {steps} {sink_threshold}"
    if unit_is_complete(root, prompt_id, seed, fingerprint):
        return dict(status="skipped", prompt_id=int(prompt_id), seed=int(seed))
    directory = unit_directory(root, prompt_id, seed)
    directory.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tracer = make_tracer(ctx, steps=steps, attention_steps=steps)
    trace, _ = traced(ctx, tracer, prompt=prompt, seed=seed, prompt_id=prompt_id,
                      condition="census", last_step=max(steps))
    rows = census_rows(trace, steps=steps, n_layers=int(ctx.driver.n_layers),
                       highnorm_ratio=settings.highnorm_ratio, sink_threshold=sink_threshold)
    keys = dict(checkpoint=settings.checkpoint, prompt_id=int(prompt_id), seed=int(seed))
    pd.DataFrame([dict(keys, **r) for r in rows]).to_csv(directory / f"{name}.csv", index=False)
    (directory / "unit.json").write_text(json.dumps(dict(
        keys, complete=True, status="done", fingerprint=fingerprint, prompt=prompt, steps=steps,
        total_seconds=round(time.time() - started, 1)), indent=2))
    return dict(status="done", **keys)


# ================================================================== dependence
def _replace_with_ordinary_edit(registers: Mapping[int, Sequence[int]],
                                ordinary: Mapping[int, Sequence[int]]) -> Callable:
    """Overwrite each register token with the state an ordinary token has in the same run."""

    def edit(x: torch.Tensor, ctx: EditContext):
        ids = [int(t) for t in registers.get(int(ctx.step), [])]
        src = [int(t) for t in ordinary.get(int(ctx.step), [])]
        if not ids or not src:
            return None
        y = x.clone()
        y[ids] = x[[src[i % len(src)] for i in range(len(ids))]]
        return y
    return edit


def run_dependence_unit(ctx, settings: FunctionSettings, *, prompt_id: int, prompt: str,
                        seed: int, root, step: Optional[int] = None,
                        layer: Optional[int] = None, span: int = 4, after: int = 2,
                        arms: Sequence[str] = DEPENDENCE_ARMS, control: bool = True,
                        log: Callable = print) -> Dict[str, Any]:
    """Remove one structure at a time and measure all three on the same register tokens.

    Each arm acts at blocks ``layer .. layer + span - 1`` at denoising step ``step``:
    ``replace_tokens`` and ``zero_channel`` edit the register tokens at each block's input,
    ``mean_keys`` shows every head the mean image key in their place (their state is left
    alone). Read at the output of each of those blocks and of the next ``after``: the
    tokens' norm, their massive-channel magnitude and the attention they receive, each as
    a ratio to the unmodified run. ``mean_keys_ordinary`` is the same key edit on
    count-matched ordinary tokens. Runs stop after ``step``. Resumable; writes
    ``dependence.csv``.
    """
    import pandas as pd

    step = int(step if step is not None else (settings.persistence_step
                                              if settings.persistence_step is not None
                                              else settings.edit_steps[-1]))
    layer = int(layer if layer is not None else settings.selection_block + 1)
    arms = list(arms) + (["mean_keys_ordinary"] if control and "mean_keys" in arms else [])
    fingerprint = (settings.fingerprint() + f"|dependence {step} {layer} {span} {after}|"
                   + ",".join(arms))
    if unit_is_complete(root, prompt_id, seed, fingerprint):
        return dict(status="skipped", prompt_id=int(prompt_id), seed=int(seed))
    started = time.time()
    directory = unit_directory(root, prompt_id, seed)
    directory.mkdir(parents=True, exist_ok=True)
    keys = dict(checkpoint=settings.checkpoint, prompt_id=int(prompt_id), seed=int(seed),
                step=step, first_edited_layer=layer)
    n_layers = int(ctx.driver.n_layers)
    edited = [l for l in range(layer, min(layer + int(span), n_layers))]
    read = [l for l in range(layer, min(edited[-1] + int(after), n_layers - 1) + 1)]
    traced_layers = sorted({layer - 1, *read})
    channel = int(settings.dominant_channel if settings.dominant_channel is not None
                  else ctx.dominant_channel)
    if channel not in list(ctx.channels):
        raise ValueError(f"channel {channel} is not one of the traced channels {ctx.channels}")
    channel_row = list(ctx.channels).index(channel)
    rows_mode = "both" if settings.edit_branches == "both" else "conditional"

    def tracer():
        return make_tracer(ctx, steps=[step], attention_steps=[step], layers=traced_layers)

    reference, _ = traced(ctx, tracer(), prompt=prompt, seed=seed, prompt_id=prompt_id,
                          condition="none", last_step=step)
    registers = register_positions(reference, steps=[step], layer=layer - 1,
                                   highnorm_ratio=settings.highnorm_ratio,
                                   alignment_quantile=settings.alignment_quantile,
                                   max_count=settings.max_registers)
    if not registers:
        (directory / "unit.json").write_text(json.dumps(dict(
            keys, complete=True, status="no_register", fingerprint=fingerprint), indent=2))
        return dict(status="no_register", **keys)
    ordinary = ordinary_positions(reference, registers, layer=layer - 1,
                                  seed=settings.ordinary_seed, salt=(prompt_id, seed, 47))
    ids = registers[step]

    def state(obs, tokens):
        norm = obs.norm.float()
        return dict(norm=float(norm[tokens].mean()),
                    norm_over_median=float(norm[tokens].mean() / norm.median()),
                    channel=float(obs.channel_values[channel_row][tokens].float().abs().mean()),
                    abs_cos_vstar=float(obs.cosine[tokens].float().abs().mean()))

    rows: List[Dict[str, Any]] = []

    def collect(arm, trace, tokens):
        for l in read:
            obs, ref = trace.at(step, l), reference.at(step, l)
            if obs is None or ref is None:
                continue
            now, was = state(obs, tokens), state(ref, tokens)
            sink = _sink_metrics(obs, tokens, ref)
            sink_ref = _sink_metrics(ref, tokens)
            share, share_ref = sink["share_per_token_x_uniform"], sink_ref["share_per_token_x_uniform"]
            rows.append(dict(
                keys, arm=arm, label=DEPENDENCE_LABELS.get(arm, ARM_LABELS.get(arm, arm)),
                layer=int(l), depth=int(l) - layer, edited_block=bool(l in edited),
                n_tokens=len(tokens), **{f"{k}_edited": v for k, v in now.items()},
                **{f"{k}_reference": v for k, v in was.items()},
                sink_x_uniform_edited=share, sink_x_uniform_reference=share_ref,
                norm_remaining=now["norm"] / max(was["norm"], 1e-12),
                channel_remaining=now["channel"] / max(was["channel"], 1e-12),
                sink_remaining=share / max(share_ref, 1e-12),
                heads_kept=sink["heads_kept"],
                heads_top_key_on_tokens=sink["heads_top_key_on_tokens"]))

    collect("none", reference, ids)
    for arm in arms:
        tokens = ordinary[step] if arm.endswith("_ordinary") else ids
        where = ordinary if arm.endswith("_ordinary") else registers
        if not tokens:
            continue
        tr = tracer()
        plans, hook = [], None
        if arm == "replace_tokens":
            plans = [EditPlan(edit=_replace_with_ordinary_edit(registers, ordinary),
                              point=InterventionPoint.BLOCK_INPUT, layers=edited, steps=[step],
                              label=arm, all_batch_rows=rows_mode == "both")]
        elif arm == "zero_channel":
            plans = [EditPlan(edit=key_arm_edit("zero_channel", registers, ctx.vstar, channel),
                              point=InterventionPoint.BLOCK_INPUT, layers=edited, steps=[step],
                              label=arm, all_batch_rows=rows_mode == "both")]
        elif arm in ("mean_keys", "mean_keys_ordinary"):
            hook = KernelHook(tr, layers=edited, steps=[step], positions=where, rows=rows_mode,
                              key_op=MeanOther())
        else:
            raise ValueError(f"unknown dependence arm {arm!r}")
        trace, _ = traced(ctx, tr, prompt=prompt, seed=seed, prompt_id=prompt_id,
                          condition=arm, plans=plans, hook=hook,
                          targets=_targets(prompt_id, seed, settings) if plans else None,
                          last_step=step)
        collect(arm, trace, tokens)
        log(f"    {arm}")
    pd.DataFrame(rows).to_csv(directory / "dependence.csv", index=False)
    (directory / "unit.json").write_text(json.dumps(dict(
        keys, complete=True, status="done", fingerprint=fingerprint, prompt=prompt,
        registers=ids, edited_layers=edited, dominant_channel=channel,
        total_seconds=round(time.time() - started, 1)), indent=2, default=_jsonable))
    return dict(status="done", **keys)


def dependence_table(frame, depth: Optional[int] = None, iterations: int = 2000):
    """Per arm at ``depth`` blocks after the first edited block (default: the last edited
    block): what remains of the tokens' norm, massive channel and attention, as ratios to
    the unmodified run, each with a prompt-clustered 95% interval."""
    import pandas as pd
    from .causal_stats import bootstrap_mean

    if frame is None or frame.empty:
        return pd.DataFrame()
    if depth is None:
        depth = int(frame[frame.edited_block].depth.max())
    part = frame[frame.depth == int(depth)]
    out = []
    for arm in [a for a in ("none", *DEPENDENCE_ARMS, "mean_keys_ordinary") if a in set(part.arm)]:
        rows = part[part.arm == arm]
        entry = dict(arm=arm, label=DEPENDENCE_LABELS.get(arm, ARM_LABELS.get(arm, arm)),
                     depth=int(depth), edited_block=bool(rows.edited_block.iloc[0]))
        for column in ("norm_remaining", "channel_remaining", "sink_remaining"):
            est = bootstrap_mean(rows, column, iterations=iterations)
            entry[column] = est.value
            entry[f"{column}_ci_low"], entry[f"{column}_ci_high"] = est.ci_low, est.ci_high
            entry["n_units"] = est.n_units
        entry["norm_over_median"] = float(rows.norm_over_median_edited.mean())
        entry["sink_x_uniform"] = float(rows.sink_x_uniform_edited.mean())
        out.append(entry)
    return pd.DataFrame(out)


# ================================================================== persistence
def persistence_summary(frame, depths: Sequence[int] = (1, 4, 8)):
    """From the one-shot norm edits of ``run_persistence_unit``: per norm factor and depth,
    the angle to ``v*`` relative to the sham run, the share of the perturbation still
    present, and the attention the register receives relative to the sham run."""
    import pandas as pd

    if frame is None or frame.empty:
        return pd.DataFrame()
    part = frame[(frame.theta == 0) & frame.depth_after_edit.isin(list(depths))].copy()
    part["sink_share_ratio"] = (part.sink_share_vs_uniform_edited
                                / part.sink_share_vs_uniform_reference)
    table = part.groupby(["factor", "depth_after_edit"]).agg(
        angle_gap_degrees=("angle_gap_degrees", "mean"),
        perturbation_retained=("perturbation_retained", "mean"),
        sink_share_ratio=("sink_share_ratio", "mean"),
        norm_ratio=("norm_ratio", "mean"),
        n_units=("prompt_id", "count")).reset_index()
    # If later blocks add the same update whatever the norm, a state scaled by s turns by
    # 1/s of the unscaled angle, so its gap to the sham run scales as (1/s - 1).
    half = table[table.factor == 0.5].set_index("depth_after_edit").angle_gap_degrees
    table["gap_over_gap_at_half_norm"] = [
        g / half.get(d, np.nan) if half.get(d, 0) else np.nan
        for g, d in zip(table.angle_gap_degrees, table.depth_after_edit)]
    table["predicted_if_passive"] = 1.0 / table.factor - 1.0
    return table


# ============================================================ token x channel
def token_channel_map(ctx, settings: FunctionSettings, *, prompt: str, seed: int = 0,
                      step: Optional[int] = None, layers: Optional[Sequence[int]] = None,
                      n_top: int = 48, n_random: int = 80) -> Dict[int, Dict[str, np.ndarray]]:
    """``|activation|`` of tokens (rows) over every channel (columns) at a few blocks.

    Rows are the ``n_top`` largest-norm image tokens, largest first, then ``n_random``
    other tokens. One unmodified generation, stopped after ``step``.
    """
    step = int(step if step is not None else (settings.persistence_step
                                              or settings.edit_steps[-1]))
    layers = [int(l) for l in (layers if layers is not None
                               else [max(settings.zone[0] - 6, 0), settings.selection_block,
                                     min(settings.zone[1] + 6, int(ctx.driver.n_layers) - 1)])]
    tracer = make_tracer(ctx, steps=[step], full_state_layers=layers, layers=layers)
    trace, _ = traced(ctx, tracer, prompt=prompt, seed=seed, condition="map", last_step=step)
    out = {}
    rng = np.random.default_rng(seed)
    for layer in layers:
        obs = trace.at(step, layer)
        if obs is None or obs.states is None:
            continue
        states = obs.states.float()
        norm = states.norm(dim=-1)
        order = torch.argsort(norm, descending=True)
        top = order[:int(n_top)].tolist()
        rest = order[int(n_top):].tolist()
        pick = sorted(rng.choice(len(rest), size=min(int(n_random), len(rest)), replace=False))
        tokens = top + [rest[i] for i in pick]
        out[layer] = dict(values=states[tokens].abs().numpy().astype(np.float32),
                          tokens=np.asarray(tokens),
                          norm_over_median=(norm[tokens] / norm.median()).numpy())
    return out
