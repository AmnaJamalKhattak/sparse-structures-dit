"""What the register tokens do: route attention, carry content, persist, and why ``v*``.

The register is the sparse set of high-norm, ``v*``-aligned image tokens that act as
attention sinks. Every experiment here is a paired comparison: one unit is a
``(prompt, seed)`` pair, its unmodified generation is run first, and every condition
re-runs the identical generation (same initial noise) with one set of hooks installed.

Four questions are answered from this module. The functions refer to them by number:
question 1 is routing or content and question 3 is information or sink. Question 4 is
persistence and question 5 asks whether ``v*`` is special.

**Routing or content** (:func:`run_routing_unit`). Removing ``v*`` from the register
changes the image. Three things change at once when it is removed: the key the register
shows (so attention goes elsewhere), the value it hands to every head that still attends
to it, and the register token's own state, which is also one patch of the image. The unit
first removes ``v*``, records the keys and values the register then shows, and transplants
them separately into the unmodified run (keys only, values only, both). A last condition
removes ``v*`` but shows the heads the unmodified keys and values, which leaves only the
register's own patch changed. ``keys_mean`` removes the sink altogether by showing the mean
image key at the register positions.

**Information or sink** (also :func:`run_routing_unit`, plus :func:`collect_probe_features`
and :func:`probe_scores`). The register values are replaced while the keys are kept, so the
attention the register receives is unchanged and only what it delivers differs: by the mean
image value, by zero, by the register values of another prompt or another seed, and
permuted among the register tokens. Count-matched ordinary positions get the same edits as
controls. Linear probes then ask what prompt attributes can be read off the register's
state, key and value, against ordinary tokens.

**Persistence** (:func:`run_persistence_unit`). One-shot edits at one block and one
denoising step scale the register's norm or rotate it off ``v*``. If later blocks add the
same updates whatever the register's state (passive geometric stability), the perturbation
``x_edited - x_unmodified`` stays constant in absolute size, so a larger norm turns the
same updates into a smaller rotation. If they repair the state (active reconstruction), the
perturbation shrinks. The readouts separate the two.

**Is v* special** (:func:`collect_direction_rows`, :func:`direction_report`,
:func:`run_transfer_unit`). Directions are fitted to high-norm tokens, to tokens chosen
only because heads attend to them, to tokens that carry the dominant channel but are not
high-norm, and to ordinary tokens, with and without the dominant massive channel. A causal
arm writes ``v*``, the dominant channel alone, and ``v*`` without that channel into ordinary
tokens at matched norm, and measures which of them attracts attention.

Keys and values are edited at the tensors the attention kernel receives (after the key
norm and RoPE), through the tracer's single attention tap, at every chosen denoising step.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from . import lifecycle as LC
from .adapters import InterventionPoint
from .attention_patch import sequence_axis, to_bhsd
from .causal_engine import (CausalTracer, EditContext, EditPlan, FrozenTargets, hook_site,
                            image_span, run_traced_generation)

__all__ = [
    "MODEL_DEFAULTS", "FunctionSettings", "settings_for", "register_positions",
    "ordinary_positions", "KVStore", "KernelHook", "GroupObserver", "MeanOther", "Zero",
    "Stored", "Shift", "NormMatched", "NormScaledShift", "Permute", "remove_direction_edit", "scale_edit",
    "rotate_edit", "write_direction_edit", "transplant_rows_edit", "RowRecorder",
    "PredictionProbe", "localized_change", "prediction_change", "make_tracer", "traced",
    "ROUTING_CONDITIONS", "run_routing_unit", "run_persistence_unit",
    "collect_direction_rows", "direction_report", "run_transfer_unit",
    "probe_prompt_grid", "collect_probe_features", "probe_scores", "collect_tables",
    "unit_directory", "unit_is_complete", "NoRegister",
]


# =================================================================== settings
# The natural register interval and the block the register test is read at, per model.
# The zones are the paper's natural register intervals; a frozen retiming
# protocol on Drive overrides them in the notebook. ``persistence_step`` is the step of the
# paper's restoration experiment, so the one-shot edits sit where that one did.
MODEL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "flux1-dev": dict(size=1024, steps=28, guidance=3.5, edit_branches="conditional",
                      zone=(18, 41), selection_block=22, persistence_step=21,
                      direction_step=14, dominant_channel=154),
    "pixart-sigma-1024": dict(size=1024, steps=20, guidance=4.5, edit_branches="both",
                              zone=(13, 20), selection_block=14, persistence_step=15,
                              direction_step=10, dominant_channel=293),
}


@dataclass
class FunctionSettings:
    """Everything a unit needs to know that is not the prompt or the seed."""

    checkpoint: str
    n_steps: int
    zone: Tuple[int, int]
    selection_block: int
    edit_steps: Tuple[int, ...]
    edit_branches: str = "conditional"
    highnorm_ratio: float = 3.0
    alignment_quantile: float = 0.999
    probe_steps: Tuple[int, ...] = ()
    probe_layers: Tuple[int, ...] = ()
    ordinary_seed: int = 0
    max_registers: Optional[int] = None
    persistence_step: Optional[int] = None
    persistence_layer: Optional[int] = None
    direction_step: Optional[int] = None
    dominant_channel: Optional[int] = None

    def __post_init__(self):
        self.zone = (int(self.zone[0]), int(self.zone[1]))
        if self.zone[0] > self.zone[1]:
            raise ValueError(f"zone {self.zone} is reversed")
        if self.edit_branches not in ("conditional", "both"):
            raise ValueError("edit_branches is 'conditional' or 'both'")
        self.edit_steps = tuple(sorted({int(s) for s in self.edit_steps}))
        if not self.edit_steps:
            raise ValueError("at least one edited denoising step is needed")
        if any(s < 0 or s >= int(self.n_steps) for s in self.edit_steps):
            raise ValueError(f"edit steps {self.edit_steps} fall outside 0..{self.n_steps - 1}")
        self.probe_steps = tuple(sorted({int(s) for s in self.probe_steps}))
        self.probe_layers = tuple(sorted({int(l) for l in self.probe_layers}))

    @property
    def zone_layers(self) -> List[int]:
        return list(range(self.zone[0], self.zone[1] + 1))

    @property
    def probe_points(self) -> List[Tuple[int, int]]:
        return [(s, l) for s in self.probe_steps for l in self.probe_layers]

    def row(self) -> Dict[str, Any]:
        out = asdict(self)
        out["zone"] = list(self.zone)
        return out

    def fingerprint(self) -> str:
        keys = ("checkpoint", "n_steps", "zone", "selection_block", "edit_steps",
                "edit_branches", "highnorm_ratio", "alignment_quantile", "probe_steps",
                "probe_layers", "max_registers")
        return json.dumps({k: self.row()[k] for k in keys}, sort_keys=True, default=list)

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(self.row(), indent=2, default=list))

    @classmethod
    def from_json(cls, path) -> "FunctionSettings":
        data = json.loads(Path(path).read_text())
        data["zone"] = tuple(data["zone"])
        for key in ("edit_steps", "probe_steps", "probe_layers"):
            data[key] = tuple(data.get(key) or ())
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def settings_for(checkpoint: str, *, edit_phase="early", zone=None, selection_block=None,
                 probe_steps=None, probe_layers=None, **overrides) -> FunctionSettings:
    """Settings from :data:`MODEL_DEFAULTS`, with any field overridden by keyword."""
    base = dict(MODEL_DEFAULTS[checkpoint])
    steps = int(overrides.pop("n_steps", base["steps"]))
    zone = tuple(zone or base["zone"])
    selection = int(selection_block if selection_block is not None else base["selection_block"])
    edit_steps = LC.denoising_phase_steps(edit_phase, steps)
    if probe_steps is None:
        probe_steps = sorted({edit_steps[len(edit_steps) // 2], edit_steps[-1]})
    if probe_layers is None:
        probe_layers = sorted({selection, min(selection + 8, zone[1])})
    return FunctionSettings(
        checkpoint=checkpoint, n_steps=steps, zone=zone, selection_block=selection,
        edit_steps=tuple(edit_steps), edit_branches=overrides.pop("edit_branches",
                                                                  base["edit_branches"]),
        probe_steps=tuple(probe_steps), probe_layers=tuple(probe_layers),
        persistence_step=overrides.pop("persistence_step", base["persistence_step"]),
        persistence_layer=overrides.pop("persistence_layer", selection),
        direction_step=overrides.pop("direction_step", base["direction_step"]),
        dominant_channel=overrides.pop("dominant_channel", base["dominant_channel"]),
        **overrides)


# ================================================================== positions
Positions = Union[Mapping[int, Sequence[int]], Callable[[int], Sequence[int]]]


def register_positions(trace, *, steps: Sequence[int], layer: int, highnorm_ratio: float = 3.0,
                       alignment_quantile: float = 0.999,
                       max_count: Optional[int] = None) -> Dict[int, List[int]]:
    """The register at each step: tokens passing the paper's register test at ``layer``.

    The test is the one every table of the paper uses: a norm at least ``highnorm_ratio``
    times the block's median token norm, and an alignment with ``v*`` beyond the
    ``alignment_quantile`` of the ordinary tokens. Positions are ordered by norm, largest
    first, which is what lets two runs' registers be matched by rank.
    """
    reference = LC.CleanStateReference(highnorm_ratio=highnorm_ratio,
                                       alignment_quantile=alignment_quantile)
    reference.add(trace, steps=list(steps), layers=[int(layer)])
    out: Dict[int, List[int]] = {}
    for step in steps:
        bars = reference.at(int(step), int(layer))
        obs = trace.at(int(step), int(layer))
        if bars is None or obs is None or int(bars.step) != int(step):
            continue
        ids = [int(t) for t in bars.carriers]
        if not ids:
            continue
        norm = obs.norm.float()
        ids.sort(key=lambda t: -float(norm[t]))
        if max_count:
            ids = ids[:int(max_count)]
        out[int(step)] = ids
    return out


def ordinary_positions(trace, registers: Mapping[int, Sequence[int]], *, layer: int,
                       seed: int = 0, salt: Sequence[int] = (),
                       count: Optional[int] = None) -> Dict[int, List[int]]:
    """Count-matched positions that are neither high-norm nor ``v*``-aligned.

    A token qualifies when its norm is below twice the median and its cosine with ``v*``
    is below the 90th percentile of the block, so a control never lands on a register or
    a near-register.
    """
    out: Dict[int, List[int]] = {}
    for step, ids in registers.items():
        obs = trace.at(int(step), int(layer))
        if obs is None or obs.norm is None:
            continue
        norm = obs.norm.float()
        cosine = obs.cosine.float() if obs.cosine is not None else torch.zeros_like(norm)
        median = float(norm.median())
        bar = float(torch.quantile(cosine, 0.9))
        taken = {int(t) for t in ids}
        pool = [t for t in range(int(norm.shape[0])) if t not in taken
                and float(norm[t]) < 2.0 * median and float(cosine[t]) < bar]
        want = len(ids) if count is None else int(count)
        rng = np.random.default_rng([int(seed), *[int(s) for s in salt], int(step)])
        chosen = rng.choice(pool, size=min(want, len(pool)), replace=False) if pool else []
        out[int(step)] = [int(t) for t in chosen]
    return out


def _positions_at(positions: Positions, step: int) -> List[int]:
    if callable(positions):
        return [int(t) for t in (positions(int(step)) or ())]
    return [int(t) for t in positions.get(int(step), ())]


class LivePositions:
    """Register positions read from the run in flight, for blocks after the selection block.

    The register test needs the selection block's output, so it can only steer hooks at
    later blocks of the same step. Each step is computed once, the first time it is asked.
    """

    def __init__(self, tracer: CausalTracer, *, layer: int, highnorm_ratio: float = 3.0,
                 alignment_quantile: float = 0.999, max_count: Optional[int] = None):
        self.tracer = tracer
        self.layer = int(layer)
        self.highnorm_ratio = float(highnorm_ratio)
        self.alignment_quantile = float(alignment_quantile)
        self.max_count = max_count
        self.cache: Dict[int, List[int]] = {}

    def __call__(self, step: int) -> List[int]:
        step = int(step)
        if step not in self.cache:
            if self.tracer.trace.at(step, self.layer) is None:
                return []
            found = register_positions(self.tracer.trace, steps=[step], layer=self.layer,
                                       highnorm_ratio=self.highnorm_ratio,
                                       alignment_quantile=self.alignment_quantile,
                                       max_count=self.max_count)
            self.cache[step] = found.get(step, [])
        return self.cache[step]


# ===================================================================== stores
class KVStore:
    """Tensors read at the attention kernel, per ``(step, layer)`` and name.

    ``k`` and ``v`` hold ``[rows, heads, positions, head_dim]`` at named image positions, in
    the order the positions were given. ``v_mean`` holds ``[rows, heads, head_dim]``, the
    mean value over all image tokens; ``v_text`` holds ``[rows, heads, tokens, head_dim]`` at
    text positions. Rows are the edited batch rows, unconditional first under CFG.
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.data: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
        self.positions: Dict[int, List[int]] = {}

    def put(self, step: int, layer: int, which: str, tensor: torch.Tensor) -> None:
        self.data.setdefault((int(step), int(layer)), {})[which] = tensor.detach().cpu().clone()

    def get(self, step: int, layer: int, which: str) -> Optional[torch.Tensor]:
        return self.data.get((int(step), int(layer)), {}).get(which)

    def keys(self) -> List[Tuple[int, int]]:
        return sorted(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for d in self.data.values() for t in d.values())

    def layer_mean(self, which: str, *, rows: Optional[int] = None) -> Dict[int, torch.Tensor]:
        """Average over steps (and over positions for ``k``/``v``/``v_text``), per layer."""
        by_layer: Dict[int, List[torch.Tensor]] = {}
        for (step, layer), entry in self.data.items():
            tensor = entry.get(which)
            if tensor is None:
                continue
            t = tensor.float()
            if t.ndim == 4:
                t = t.mean(dim=2)
            by_layer.setdefault(layer, []).append(t)
        return {layer: torch.stack(ts).mean(0) for layer, ts in by_layer.items()}


# ========================================================== kernel operations
@dataclass
class KernelCall:
    """One edit site: which tensor, where, and the row's image block before the edit."""

    which: str                          # "k" or "v"
    step: int
    layer: int
    row: int                            # batch row in the kernel tensor
    branch_index: int                   # position of that row among the edited rows
    n_rows: int
    positions: List[int]                # image-token ids, in the order the op answers
    image: torch.Tensor                 # [heads, n_img, head_dim], unedited
    text: Optional[torch.Tensor]        # [heads, n_txt, head_dim] or None


class MeanOther:
    """The mean over the image tokens that are not edited (the ordinary key or value)."""

    label = "mean image token"

    def __call__(self, call: KernelCall) -> Optional[torch.Tensor]:
        n = int(call.image.shape[1])
        keep = torch.ones(n, dtype=torch.bool, device=call.image.device)
        keep[torch.as_tensor(call.positions, device=call.image.device, dtype=torch.long)] = False
        if int(keep.sum()) == 0:
            return None
        mean = call.image[:, keep, :].float().mean(dim=1, keepdim=True)
        return mean.expand(-1, len(call.positions), -1)


class Zero:
    label = "zero"

    def __call__(self, call: KernelCall) -> Optional[torch.Tensor]:
        heads, _, dim = call.image.shape
        return torch.zeros(heads, len(call.positions), dim, device=call.image.device)


class Stored:
    """What another run's kernel saw: matched by rank, recycled when it has fewer tokens."""

    def __init__(self, store: KVStore, which: Optional[str] = None, label: str = "stored"):
        self.store = store
        self.which = which
        self.label = label

    def __call__(self, call: KernelCall) -> Optional[torch.Tensor]:
        tensor = self.store.get(call.step, call.layer, self.which or call.which)
        if tensor is None or tensor.ndim != 4 or int(tensor.shape[2]) == 0:
            return None
        row = call.branch_index if int(tensor.shape[0]) == int(call.n_rows) else -1
        source = tensor[row]
        index = [i % int(source.shape[1]) for i in range(len(call.positions))]
        return source[:, index, :].to(call.image.device)


class Shift:
    """Add a fixed vector per layer (and row): ``x + scale * vector``."""

    def __init__(self, vectors: Mapping[int, torch.Tensor], scale: float = 1.0,
                 label: str = "shift"):
        self.vectors = {int(k): torch.as_tensor(v).float() for k, v in vectors.items()}
        self.scale = float(scale)
        self.label = label

    def _vector(self, call: KernelCall) -> Optional[torch.Tensor]:
        vector = self.vectors.get(int(call.layer))
        if vector is None:
            return None
        if vector.ndim == 3:                                   # [rows, heads, dim]
            row = call.branch_index if int(vector.shape[0]) == int(call.n_rows) else -1
            vector = vector[row]
        return vector.to(call.image.device)

    def __call__(self, call: KernelCall) -> Optional[torch.Tensor]:
        vector = self._vector(call)
        if vector is None:
            return None
        current = call.image[:, call.positions, :].float()
        return current + self.scale * vector[:, None, :]


class NormMatched(Shift):
    """Replace with a fixed direction per layer, at the edited token's own norm (per head)."""

    def __call__(self, call: KernelCall) -> Optional[torch.Tensor]:
        vector = self._vector(call)
        if vector is None:
            return None
        current = call.image[:, call.positions, :].float()
        size = current.norm(dim=-1, keepdim=True)
        unit = torch.nn.functional.normalize(vector, dim=-1)[:, None, :]
        return self.scale * size * unit


class NormScaledShift(Shift):
    """Add a fixed unit direction per layer, sized by the edited token's own per-head norm.

    ``x + scale * |x| * unit(vector)``: the same relative push for every token and head,
    whatever their scale.
    """

    def __call__(self, call: KernelCall) -> Optional[torch.Tensor]:
        vector = self._vector(call)
        if vector is None:
            return None
        current = call.image[:, call.positions, :].float()
        unit = torch.nn.functional.normalize(vector.float(), dim=-1)[:, None, :]
        return current + self.scale * current.norm(dim=-1, keepdim=True) * unit


class Permute:
    """Hand each edited token another edited token's tensor (a cyclic shift by half)."""

    label = "permuted among the edited tokens"

    def __call__(self, call: KernelCall) -> Optional[torch.Tensor]:
        n = len(call.positions)
        if n < 2:
            return None
        current = call.image[:, call.positions, :]
        return torch.roll(current, shifts=max(1, n // 2), dims=1)


# ================================================================ kernel hook
class KernelHook:
    """Record and edit keys and values at named image positions, at every chosen step.

    Hand :meth:`key_transform` and :meth:`value_transform` to
    :func:`~ditsinks.causal_engine.run_traced_generation` as ``key_patch`` and
    ``value_patch``. Both run inside the tracer's one attention tap, before the kernel:
    the key first, then the value, so a value edit never depends on whether a key edit ran.
    Edits fire at the image self-attention of the named blocks, at the named steps, on the
    conditional row or on every row (``rows='both'``, for classifier-free guidance).

    ``records`` is a list of ``(store, positions)``: the unedited keys and values at those
    positions are written to the store. ``record_image_mean`` keeps the mean value over all
    image tokens, and ``record_text`` keeps the values at given text positions (FLUX's joint
    attention, where text tokens lead the sequence).
    """

    def __init__(self, tracer: CausalTracer, *, layers: Iterable[int],
                 steps: Optional[Iterable[int]] = None, positions: Positions = None,
                 rows: str = "conditional", key_op: Optional[Callable] = None,
                 value_op: Optional[Callable] = None,
                 records: Sequence[Tuple[KVStore, Positions]] = (),
                 record_image_mean: Optional[KVStore] = None,
                 record_text: Optional[Tuple[KVStore, Sequence[int]]] = None,
                 observer: Optional["GroupObserver"] = None):
        if rows not in ("conditional", "both"):
            raise ValueError("rows is 'conditional' or 'both'")
        self.tracer = tracer
        self.layers = {int(l) for l in layers}
        self.steps = None if steps is None else {int(s) for s in steps}
        self.positions = positions if positions is not None else {}
        self.rows = rows
        self.key_op = key_op
        self.value_op = value_op
        self.records = list(records)
        self.record_image_mean = record_image_mean
        self.record_text = record_text
        self.observer = observer
        self.edits = 0
        self.recorded = 0
        self._pending: Optional[Tuple[int, int, torch.Tensor]] = None

    # ------------------------------------------------------------- plumbing
    def _where(self) -> Optional[Tuple[int, int]]:
        ref = self.tracer._active
        if ref is None or int(ref.index) not in self.layers or self.tracer.pass_idx != 0:
            return None
        step = int(self.tracer.step)
        observing = self.observer is not None and (step, int(ref.index)) in self.observer.points
        if self.steps is not None and step not in self.steps and not observing:
            return None
        return int(ref.index), step

    def _heads(self, tensor: torch.Tensor) -> int:
        heads = self.tracer._heads or self.tracer.trace.n_heads
        if heads:
            return int(heads)
        return int(min(tensor.shape[1], tensor.shape[2]))

    def _geometry(self, tensor: torch.Tensor, heads: int) -> Tuple[int, int, int]:
        axis = sequence_axis(tensor, heads)
        length = int(tensor.shape[axis])
        n_img = int(self.tracer.n_img or length)
        if n_img > length:
            n_img = length
        return length, length - n_img, n_img

    def _row_list(self, tensor: torch.Tensor) -> List[int]:
        batch = int(tensor.shape[0])
        return [batch - 1] if self.rows == "conditional" else list(range(batch))

    def _edits_now(self, step: int) -> bool:
        return self.steps is None or int(step) in self.steps

    def _record(self, step: int, layer: int, key, value, heads: int, query=None) -> None:
        length, offset, n_img = self._geometry(key, heads)
        rows = self._row_list(key)
        kv = to_bhsd(key, heads)
        vv = to_bhsd(value, heads)
        for store, positions in self.records:
            ids = [t for t in _positions_at(positions, step) if 0 <= t < n_img]
            if not ids:
                continue
            index = [offset + t for t in ids]
            store.put(step, layer, "k", torch.stack([kv[r][:, index, :] for r in rows]))
            store.put(step, layer, "v", torch.stack([vv[r][:, index, :] for r in rows]))
            store.positions[int(step)] = list(ids)
            self.recorded += 1
        if self.record_image_mean is not None:
            means = torch.stack([vv[r][:, offset:offset + n_img, :].float().mean(dim=1)
                                 for r in rows])
            self.record_image_mean.put(step, layer, "v_mean", means)
            kk = torch.stack([kv[r][:, offset:offset + n_img, :].float().mean(dim=1)
                              for r in rows])
            self.record_image_mean.put(step, layer, "k_mean", kk)
            if query is not None and int(query.shape[sequence_axis(query, heads)]) == length:
                qv = to_bhsd(query, heads)
                qq = torch.stack([qv[r][:, offset:offset + n_img, :].float().mean(dim=1)
                                  for r in rows])
                self.record_image_mean.put(step, layer, "q_mean", qq)
        if self.record_text is not None and offset > 0:
            store, text_positions = self.record_text
            ids = [t for t in text_positions if 0 <= t < offset]
            if ids:
                store.put(step, layer, "v_text", torch.stack([vv[r][:, ids, :] for r in rows]))

    def _apply(self, op: Callable, which: str, tensor: torch.Tensor, step: int, layer: int,
               heads: int) -> torch.Tensor:
        length, offset, n_img = self._geometry(tensor, heads)
        ids = [t for t in _positions_at(self.positions, step) if 0 <= t < n_img]
        if not ids:
            return tensor
        rows = self._row_list(tensor)
        view = to_bhsd(tensor, heads)
        out = None
        for branch_index, row in enumerate(rows):
            call = KernelCall(which=which, step=step, layer=layer, row=row,
                              branch_index=branch_index, n_rows=len(rows), positions=ids,
                              image=view[row][:, offset:offset + n_img, :],
                              text=view[row][:, :offset, :] if offset else None)
            new = op(call)
            if new is None:
                continue
            if out is None:
                out = tensor.clone()
                out_view = to_bhsd(out, heads)
            out_view[row][:, [offset + t for t in ids], :] = new.to(device=out.device,
                                                                    dtype=out.dtype)
        if out is None:
            return tensor
        self.edits += 1
        return out

    # ----------------------------------------------------------- transforms
    @torch.no_grad()
    def key_transform(self, query, key, value, kwargs):
        self._pending = None
        where = self._where()
        if where is None or key.ndim != 4:
            return key
        layer, step = where
        heads = self._heads(key)
        if self._edits_now(step):
            self._record(step, layer, key, value, heads, query=query)
        new_key = key
        if self.key_op is not None and self._edits_now(step):
            new_key = self._apply(self.key_op, "k", key, step, layer, heads)
        self._pending = (layer, step, new_key)
        return new_key

    @torch.no_grad()
    def value_transform(self, query, key, value, kwargs):
        where = self._where()
        if where is None or value.ndim != 4:
            self._pending = None
            return value
        layer, step = where
        heads = self._heads(value)
        new_value = value
        if self.value_op is not None and self._edits_now(step):
            new_value = self._apply(self.value_op, "v", value, step, layer, heads)
        if self.observer is not None and (step, layer) in self.observer.points:
            patched_key = (self._pending[2] if self._pending is not None
                           and self._pending[:2] == (layer, step) else key)
            length, offset, n_img = self._geometry(value, heads)
            self.observer.observe(step, layer, query, patched_key, new_value, heads=heads,
                                  row=self._row_list(value)[-1], offset=offset, n_img=n_img,
                                  scale=(kwargs or {}).get("scale"))
        self._pending = None
        return new_value


# =========================================================== attention groups
class GroupObserver:
    """Where image queries send their attention, and what each token group delivers.

    At each observed ``(step, layer)`` the attention each key receives is averaged over the
    image queries (the softmax over every key the kernel sees, text included), so the
    group masses of one head sum to one. ``content`` is the part of the mean attention
    output each group delivers, ``sum_k mass_k * value_k`` over the group's keys, per head;
    the groups' contents add up to the mean attention output exactly. Comparing two runs'
    contents says whether attention that leaves the register brings back the same content
    from elsewhere.
    """

    def __init__(self, points: Iterable[Tuple[int, int]],
                 groups: Callable[[int, int], Mapping[str, Sequence[int]]],
                 chunk: int = 1024):
        self.points = {(int(s), int(l)) for s, l in points}
        self.groups = groups
        self.chunk = int(chunk)
        self.rows: List[Dict[str, Any]] = []
        self.content: Dict[Tuple[int, int, str], torch.Tensor] = {}

    @torch.no_grad()
    def observe(self, step: int, layer: int, query, key, value, *, heads: int, row: int,
                offset: int, n_img: int, scale=None) -> None:
        q = to_bhsd(query, heads)[row].float()
        k = to_bhsd(key, heads)[row].float()
        v = to_bhsd(value, heads)[row].float()
        n_heads, length, dim = k.shape
        if int(q.shape[1]) != length:
            return
        scale = float(scale) if scale else 1.0 / math.sqrt(dim)
        image_queries = q[:, offset:offset + n_img, :]
        mass = torch.zeros(n_heads, length, device=k.device)
        for start in range(0, n_img, self.chunk):
            scores = image_queries[:, start:start + self.chunk, :] @ k.transpose(-1, -2)
            mass += torch.softmax(scores * scale, dim=-1).sum(dim=1)
        mass /= max(n_img, 1)
        named = {name: sorted({int(t) for t in ids if 0 <= int(t) < n_img})
                 for name, ids in self.groups(step, layer).items()}
        taken: set = set()
        groups: Dict[str, List[int]] = {}
        for name, ids in named.items():
            ids = [t for t in ids if t not in taken]
            taken.update(ids)
            groups[name] = [offset + t for t in ids]
        groups["ordinary"] = [offset + t for t in range(n_img) if t not in taken]
        if offset:
            groups["text"] = list(range(offset))
        for name, index in groups.items():
            if not index:
                share = torch.zeros(n_heads, device=k.device)
                content = torch.zeros(n_heads, dim, device=k.device)
            else:
                idx = torch.as_tensor(index, device=k.device, dtype=torch.long)
                weights = mass[:, idx]
                share = weights.sum(-1)
                content = torch.einsum("hn,hnd->hd", weights, v[:, idx, :])
            self.content[(int(step), int(layer), name)] = content.cpu()
            self.rows.append(dict(step=int(step), layer=int(layer), group=name,
                                  n_tokens=len(index), mass=float(share.mean()),
                                  mass_max_head=float(share.max()),
                                  per_token_vs_uniform=(float(share.mean()) / len(index)
                                                        * length if index else 0.0)))


def content_comparison(reference: GroupObserver, other: GroupObserver,
                       register: str = "register") -> List[Dict[str, Any]]:
    """What the attention that left the register delivered instead.

    ``lost`` is the content the register no longer delivers, ``gained`` is the extra
    content every other group delivers. Their difference is exactly the change in the mean
    attention output. A small ``net_over_lost`` means the redistributed attention brought
    back what the register gave; a value near one means it did not replace it.
    """
    rows = []
    points = sorted({(s, l) for (s, l, _) in reference.content})
    for step, layer in points:
        names = {g for (s, l, g) in reference.content if (s, l) == (step, layer)}
        if register not in names or (step, layer, register) not in other.content:
            continue
        ref_total = sum(reference.content[(step, layer, g)] for g in names)
        new_total = sum(other.content.get((step, layer, g), torch.zeros_like(ref_total))
                        for g in names)
        lost = reference.content[(step, layer, register)] - other.content[(step, layer, register)]
        gained = sum(other.content.get((step, layer, g), torch.zeros_like(ref_total))
                     - reference.content[(step, layer, g)] for g in names if g != register)
        net = new_total - ref_total

        def norm(x):
            return x.norm(dim=-1)

        lost_norm, gained_norm, net_norm = norm(lost), norm(gained), norm(net)
        cos = torch.nn.functional.cosine_similarity(gained, lost, dim=-1)
        size = norm(ref_total).clamp_min(1e-9)
        rows.append(dict(
            step=int(step), layer=int(layer),
            output_change=float((net_norm / size).mean()),
            register_content_lost=float((lost_norm / size).mean()),
            content_gained_elsewhere=float((gained_norm / size).mean()),
            gained_vs_lost_cosine=float(cos.mean()),
            net_over_lost=float((net_norm / lost_norm.clamp_min(1e-9)).mean())))
    return rows


# ============================================================= residual edits
def _ids(positions: Positions, step: int, n: int) -> List[int]:
    return [t for t in _positions_at(positions, step) if 0 <= t < n]


def _unit(v: torch.Tensor) -> torch.Tensor:
    v = torch.as_tensor(v).float().flatten()
    return v / v.norm().clamp_min(1e-12)


def remove_direction_edit(positions: Positions, direction: torch.Tensor) -> Callable:
    """Remove the component along ``direction`` from the named tokens."""
    v = _unit(direction)

    def edit(x: torch.Tensor, ctx: EditContext) -> Optional[torch.Tensor]:
        ids = _ids(positions, ctx.step, int(x.shape[0]))
        if not ids:
            return None
        y = x.clone()
        d = v.to(x.device)
        rows = y[ids]
        y[ids] = rows - (rows @ d)[:, None] * d[None, :]
        return y
    return edit


def scale_edit(positions: Positions, factor: float) -> Callable:
    """Multiply the named tokens by ``factor`` (direction kept). 1.0 is the sham."""
    factor = float(factor)

    def edit(x: torch.Tensor, ctx: EditContext) -> Optional[torch.Tensor]:
        ids = _ids(positions, ctx.step, int(x.shape[0]))
        if not ids:
            return None
        y = x.clone()
        y[ids] = y[ids] * factor
        return y
    return edit


def orthogonal_direction(direction: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """A fixed random unit vector orthogonal to ``direction``."""
    v = _unit(direction)
    g = torch.Generator().manual_seed(int(seed))
    u = torch.randn(v.numel(), generator=g)
    u = u - (u @ v) * v
    return u / u.norm().clamp_min(1e-12)


def rotate_edit(positions: Positions, direction: torch.Tensor, theta_degrees: float, *,
                factor: float = 1.0, seed: int = 0) -> Callable:
    """Rotate each named token by ``theta`` off ``direction``, then scale by ``factor``.

    The rotation acts in the plane of ``direction`` and a fixed random orthogonal vector,
    so the norm is kept exactly before the scaling.
    """
    v = _unit(direction)
    u = orthogonal_direction(v, seed)
    theta = math.radians(float(theta_degrees))
    c, s = math.cos(theta), math.sin(theta)
    factor = float(factor)

    def edit(x: torch.Tensor, ctx: EditContext) -> Optional[torch.Tensor]:
        ids = _ids(positions, ctx.step, int(x.shape[0]))
        if not ids:
            return None
        y = x.clone()
        dv, du = v.to(x.device), u.to(x.device)
        rows = y[ids]
        a, b = rows @ dv, rows @ du
        a2, b2 = a * c - b * s, a * s + b * c
        rows = rows + (a2 - a)[:, None] * dv[None, :] + (b2 - b)[:, None] * du[None, :]
        y[ids] = rows * factor
        return y
    return edit


def write_direction_edit(positions: Positions, direction: torch.Tensor,
                         magnitude: Union[float, Mapping[int, float]]) -> Callable:
    """Set each named token's component along ``direction`` to ``magnitude``."""
    d = _unit(direction)

    def edit(x: torch.Tensor, ctx: EditContext) -> Optional[torch.Tensor]:
        ids = _ids(positions, ctx.step, int(x.shape[0]))
        m = magnitude.get(int(ctx.step)) if isinstance(magnitude, Mapping) else magnitude
        if not ids or m is None:
            return None
        y = x.clone()
        dd = d.to(x.device)
        rows = y[ids]
        y[ids] = rows - (rows @ dd)[:, None] * dd[None, :] + float(m) * dd[None, :]
        return y
    return edit


class RowRecorder:
    """An identity edit that keeps the named tokens' rows, per step, layer and branch."""

    def __init__(self, positions: Positions, store: KVStore, which: str = "x"):
        self.positions = positions
        self.store = store
        self.which = which

    def __call__(self, x: torch.Tensor, ctx: EditContext) -> Optional[torch.Tensor]:
        ids = _ids(self.positions, ctx.step, int(x.shape[0]))
        if ids:
            self.store.put(ctx.step, ctx.layer, f"{self.which}:{ctx.branch}", x[ids])
            self.store.positions[int(ctx.step)] = list(ids)
        return x


def transplant_rows_edit(positions: Positions, store: KVStore, which: str = "x") -> Callable:
    """Replace the named tokens' rows by another run's rows (rank-matched, recycled)."""

    def edit(x: torch.Tensor, ctx: EditContext) -> Optional[torch.Tensor]:
        ids = _ids(positions, ctx.step, int(x.shape[0]))
        source = store.get(ctx.step, ctx.layer, f"{which}:{ctx.branch}")
        if source is None:
            source = store.get(ctx.step, ctx.layer, f"{which}:conditional")
        if not ids or source is None or int(source.shape[0]) == 0:
            return None
        y = x.clone()
        index = [i % int(source.shape[0]) for i in range(len(ids))]
        y[ids] = source[index].to(device=x.device, dtype=x.dtype)
        return y
    return edit


# ===================================================================== probes
class _EarlyStop(Exception):
    """Raised to end a generation once every needed step has been read."""


class StopAfterStep:
    """End the generation when the tracer reaches a step past ``last_step``.

    Enter it after the tracer (``extra_contexts``): the tracer's own pre-hook advances the
    step counter, and this hook has to see the advanced value.
    """

    def __init__(self, transformer, tracer: CausalTracer, last_step: int):
        self.transformer = transformer
        self.tracer = tracer
        self.last_step = int(last_step)
        self._handle = None

    def __enter__(self):
        def hook(module, args, kwargs):
            if int(self.tracer.step) > self.last_step:
                raise _EarlyStop()
            return None
        self._handle = self.transformer.register_forward_pre_hook(hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False


class PredictionProbe:
    """The model's prediction at named steps, conditional row, one row per image token.

    FLUX returns packed latents, already one row per token. PixArt returns a latent image
    (with the learned variance in the second half of the channels when present); its noise
    prediction is cut into the transformer's patches, row-major, so the rows line up with
    the image tokens.
    """

    def __init__(self, transformer, tracer: CausalTracer, steps: Iterable[int]):
        self.transformer = transformer
        self.tracer = tracer
        self.steps = {int(s) for s in steps}
        self.outputs: Dict[int, torch.Tensor] = {}
        self._handle = None

    def _tokens(self, out: torch.Tensor) -> Optional[torch.Tensor]:
        x = out[-1].detach().float()
        if x.ndim == 2:
            return x.cpu()
        if x.ndim == 3:
            config = getattr(self.transformer, "config", None)
            channels = int(getattr(config, "in_channels", x.shape[0]) or x.shape[0])
            patch = int(getattr(config, "patch_size", 1) or 1)
            x = x[:channels]
            c, h, w = x.shape
            x = x.reshape(c, h // patch, patch, w // patch, patch)
            return x.permute(1, 3, 0, 2, 4).reshape((h // patch) * (w // patch), -1).cpu()
        return None

    def __enter__(self):
        def hook(module, args, kwargs, output):
            if int(self.tracer.step) in self.steps and self.tracer.pass_idx == 0:
                out = output[0] if isinstance(output, (tuple, list)) else getattr(
                    output, "sample", output)
                if torch.is_tensor(out):
                    tokens = self._tokens(out)
                    if tokens is not None:
                        self.outputs[int(self.tracer.step)] = tokens
            return None
        self._handle = self.transformer.register_forward_hook(hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False


# ================================================================== locality
def _token_mask(positions: Iterable[int], grid: Tuple[int, int], dilate: int) -> np.ndarray:
    gh, gw = int(grid[0]), int(grid[1])
    mask = np.zeros((gh, gw), dtype=bool)
    for t in positions:
        t = int(t)
        if 0 <= t < gh * gw:
            mask[t // gw, t % gw] = True
    if dilate > 0 and mask.any():
        from scipy.ndimage import binary_dilation
        mask = binary_dilation(mask, iterations=int(dilate))
    return mask


def localized_change(reference_image, image, positions: Iterable[int],
                     grid: Tuple[int, int], *, dilate: int = 1) -> Dict[str, float]:
    """How much of the pixel change falls on the register's own patches.

    ``change_share`` is the share of the squared pixel change inside the register patches
    (dilated by ``dilate`` tokens); ``area_share`` is the share of the image they cover.
    An enrichment near one means the change is spread over the image; well above one means
    it is concentrated on the register's own patches.
    """
    a = np.asarray(reference_image.convert("RGB"), dtype=np.float64) / 255.0
    b = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    diff = np.abs(a - b).mean(axis=-1)
    h, w = diff.shape
    mask_tokens = _token_mask(positions, grid, dilate)
    ph, pw = max(h // int(grid[0]), 1), max(w // int(grid[1]), 1)
    mask = np.kron(mask_tokens, np.ones((ph, pw), dtype=bool))[:h, :w]
    if mask.shape != diff.shape:
        padded = np.zeros_like(diff, dtype=bool)
        padded[:mask.shape[0], :mask.shape[1]] = mask
        mask = padded
    energy = diff ** 2
    total = float(energy.sum())
    area = float(mask.mean())
    share = float(energy[mask].sum() / total) if total > 0 else float("nan")
    return dict(change_share_register_patches=share, area_share_register_patches=area,
                change_enrichment_register_patches=(share / area if area > 0 else float("nan")),
                mean_abs_change_inside=float(diff[mask].mean()) if mask.any() else float("nan"),
                mean_abs_change_outside=float(diff[~mask].mean()) if (~mask).any() else float("nan"))


def prediction_change(reference: torch.Tensor, prediction: torch.Tensor,
                      positions: Iterable[int], grid: Tuple[int, int], *,
                      dilate: int = 1) -> Dict[str, float]:
    """Relative change of the model's prediction, and the share on the register's tokens."""
    ref = reference.float()
    delta = (prediction.float() - ref)
    per_token = delta.pow(2).sum(-1)
    total = float(per_token.sum())
    mask = torch.as_tensor(_token_mask(positions, grid, dilate).reshape(-1))
    if int(mask.numel()) != int(per_token.numel()):
        mask = torch.zeros(int(per_token.numel()), dtype=torch.bool)
        for t in positions:
            if 0 <= int(t) < mask.numel():
                mask[int(t)] = True
    area = float(mask.float().mean())
    share = float(per_token[mask].sum() / total) if total > 0 else float("nan")
    return dict(prediction_change=float(delta.norm() / ref.norm().clamp_min(1e-12)),
                prediction_change_share_register=share, prediction_area_share_register=area,
                prediction_enrichment_register=share / area if area > 0 else float("nan"))


# ================================================================== running
def make_tracer(ctx, *, steps: Iterable[int], attention_steps: Iterable[int] = (),
                keep_tokens: Sequence[int] = (), full_state_layers: Sequence[int] = (),
                layers: Optional[Sequence[int]] = None) -> CausalTracer:
    """A tracer on every block (so a hook can fire anywhere) with cheap defaults."""
    driver = ctx.driver
    tracer = CausalTracer(driver.adapter, driver.transformer, direction=ctx.vstar,
                          layers=list(range(driver.n_layers)) if layers is None else list(layers),
                          steps=sorted({int(s) for s in steps}), channels=ctx.channels,
                          keep_tokens=list(keep_tokens),
                          full_state_layers=list(full_state_layers),
                          n_img_hint=getattr(driver, "n_img", None), grid=driver.grid,
                          cfg=ctx.cfg)
    tracer.attention_steps = {int(s) for s in attention_steps}
    tracer.diagnostic_steps = set()
    return tracer


def _targets(prompt_id: int, seed: int, settings: FunctionSettings) -> FrozenTargets:
    return FrozenTargets(prompt_id=int(prompt_id), seed=int(seed),
                         step=int(settings.edit_steps[0]), layer=int(settings.selection_block),
                         selection_rule="register test at the selection block, per step")


def traced(ctx, tracer: CausalTracer, *, prompt: str, seed: int, prompt_id: int = 0,
           condition: str = "clean", plans: Sequence[EditPlan] = (),
           targets: Optional[FrozenTargets] = None, hook: Optional[KernelHook] = None,
           extra: Sequence[Any] = (), last_step: Optional[int] = None,
           save_image: bool = False):
    """One generation with hooks; ``last_step`` ends it once that step has run."""
    contexts = list(extra)
    n_steps = int(getattr(ctx.cfg, "num_inference_steps", 0) or 0)
    if last_step is not None and (not n_steps or int(last_step) < n_steps - 1):
        contexts.append(StopAfterStep(ctx.driver.transformer, tracer, int(last_step)))
    if plans and targets is None:
        targets = FrozenTargets(prompt_id=int(prompt_id), seed=int(seed), step=0, layer=0)
    try:
        trace, _ = run_traced_generation(
            ctx.driver, tracer, prompt_id=int(prompt_id), prompt=prompt, seed=int(seed),
            condition=condition, plans=list(plans), targets=targets,
            key_patch=None if hook is None else hook.key_transform,
            value_patch=None if hook is None else hook.value_transform,
            extra_contexts=contexts, save_image=save_image)
    except _EarlyStop:
        tracer.key_transform = None
        tracer.value_transform = None
        trace = tracer.trace
    return trace, getattr(trace, "image", None)


class NoRegister(RuntimeError):
    """The unmodified generation forms no register at any edited step."""


def unit_directory(root, prompt_id: int, seed: int) -> Path:
    return Path(root) / f"prompt{int(prompt_id):03d}_seed{int(seed)}"


def unit_is_complete(root, prompt_id: int, seed: int, fingerprint: str) -> bool:
    path = unit_directory(root, prompt_id, seed) / "unit.json"
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
    except Exception:
        return False
    return bool(data.get("complete")) and data.get("fingerprint") == fingerprint


def _finish_unit(directory: Path, tables: Mapping[str, List[Dict[str, Any]]],
                 summary: Dict[str, Any]) -> None:
    import pandas as pd

    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(directory / f"{name}.csv", index=False)
    (directory / "unit.json").write_text(json.dumps(summary, indent=2, default=_jsonable))


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    if torch.is_tensor(value):
        return value.tolist()
    return str(value)


def _union(positions: Mapping[int, Sequence[int]]) -> List[int]:
    return sorted({int(t) for ids in positions.values() for t in ids})


def _highnorm_others(trace, positions: Mapping[int, Sequence[int]], ratio: float):
    """Image tokens that are high-norm in the unmodified run but not the frozen register."""
    def groups(step: int, layer: int) -> Dict[str, List[int]]:
        registers = list(positions.get(int(step), ()))
        obs = trace.at(int(step), int(layer) - 1) if int(layer) > 0 else None
        others: List[int] = []
        if obs is not None and obs.norm is not None:
            norm = obs.norm.float()
            bar = ratio * float(norm.median())
            reg = set(registers)
            others = [int(t) for t in torch.nonzero(norm >= bar).flatten().tolist()
                      if int(t) not in reg]
        return {"register": registers, "other_highnorm": others}
    return groups


def _clip_text_similarity(clip, image, texts: Sequence[str]) -> List[float]:
    if clip is None or image is None:
        return [float("nan")] * len(texts)
    model, processor = clip
    try:
        with torch.no_grad():
            batch = processor(text=list(texts), images=[image], return_tensors="pt",
                              padding=True, truncation=True)
            out = model(**batch)
            img = torch.nn.functional.normalize(out.image_embeds, dim=-1)
            txt = torch.nn.functional.normalize(out.text_embeds, dim=-1)
        return [float(x) for x in (img @ txt.T)[0]]
    except Exception:
        return [float("nan")] * len(texts)


# ============================================================ routing / content
@dataclass(frozen=True)
class RoutingCondition:
    """One condition of the routing/content unit, as data.

    ``residual``: ``"remove_vstar"`` edits the register's state; ``key_op``/``value_op``
    name what the attention kernel is shown at the target positions: ``removed`` (what the
    ``v*``-removed run showed), ``clean`` (what the unmodified run showed), ``mean`` (the
    mean image token), ``zero``, ``other_prompt``/``other_seed`` (another generation's
    register), ``permuted`` (another register token of the same run).
    """

    key: str
    label: str
    question: str
    residual: Optional[str] = None
    key_op: Optional[str] = None
    value_op: Optional[str] = None
    target: str = "register"
    min_registers: int = 1


ROUTING_CONDITIONS: Tuple[RoutingCondition, ...] = (
    RoutingCondition("remove_vstar", "v* removed from the register", "Q1",
                     residual="remove_vstar"),
    RoutingCondition("keys_from_removed", "only the keys the v*-removed register shows",
                     "Q1", key_op="removed"),
    RoutingCondition("values_from_removed", "only the values the v*-removed register shows",
                     "Q1", value_op="removed"),
    RoutingCondition("keys_values_from_removed",
                     "keys and values the v*-removed register shows", "Q1",
                     key_op="removed", value_op="removed"),
    RoutingCondition("own_patch", "v* removed, heads shown the unmodified keys and values",
                     "Q1", residual="remove_vstar", key_op="clean", value_op="clean"),
    RoutingCondition("keys_mean", "register keys replaced by the mean image key (sink removed)",
                     "Q1", key_op="mean"),
    RoutingCondition("values_mean", "register values replaced by the mean image value", "Q3",
                     value_op="mean"),
    RoutingCondition("values_zero", "register values set to zero", "Q3", value_op="zero"),
    RoutingCondition("values_other_prompt", "register values from another prompt", "Q3",
                     value_op="other_prompt"),
    RoutingCondition("values_other_seed", "register values from another seed", "Q3",
                     value_op="other_seed"),
    RoutingCondition("values_permuted", "register values permuted among register tokens",
                     "Q3", value_op="permuted", min_registers=2),
    RoutingCondition("ordinary_keys_mean", "control: ordinary keys replaced by the mean key",
                     "Q1", key_op="mean", target="ordinary"),
    RoutingCondition("ordinary_values_mean",
                     "control: ordinary values replaced by the mean value", "Q3",
                     value_op="mean", target="ordinary"),
    RoutingCondition("ordinary_values_other_prompt",
                     "control: ordinary values from another prompt", "Q3",
                     value_op="other_prompt", target="ordinary"),
)

# The exactness check: transplant the unmodified run's own keys and values. Must reproduce it.
HOOKS_ONLY = RoutingCondition("hooks_only", "check: unmodified keys and values transplanted",
                              "check", key_op="clean", value_op="clean")


def _op(name: Optional[str], stores: Mapping[str, KVStore]):
    if name is None:
        return None
    if name == "mean":
        return MeanOther()
    if name == "zero":
        return Zero()
    if name == "permuted":
        return Permute()
    if name not in stores:
        raise KeyError(f"no store for {name!r}")
    return Stored(stores[name], label=name)


def run_routing_unit(ctx, settings: FunctionSettings, *, prompt_id: int, prompt: str,
                     seed: int, root, donor_prompt: Optional[str] = None,
                     donor_prompt_id: Optional[int] = None, donor_seed: Optional[int] = None,
                     conditions: Optional[Sequence[RoutingCondition]] = None,
                     check: bool = False, lpips_net=None, clip=None,
                     log: Callable = print) -> Dict[str, Any]:
    """Questions 1 and 3 (keys and values) for one ``(prompt, seed)``. Resumable."""
    from .control_surface import image_metrics

    conditions = list(ROUTING_CONDITIONS if conditions is None else conditions)
    if check:
        conditions = [HOOKS_ONLY] + conditions
    fingerprint = settings.fingerprint() + "|" + ",".join(c.key for c in conditions)
    if unit_is_complete(root, prompt_id, seed, fingerprint):
        return dict(status="skipped", prompt_id=int(prompt_id), seed=int(seed))
    started = time.time()
    directory = unit_directory(root, prompt_id, seed)
    (directory / "images").mkdir(parents=True, exist_ok=True)
    keys = dict(checkpoint=settings.checkpoint, prompt_id=int(prompt_id), seed=int(seed))
    zone = settings.zone_layers
    edit_steps = list(settings.edit_steps)
    probe_steps = list(settings.probe_steps)
    last = max(edit_steps + probe_steps)
    record_steps = sorted(set(edit_steps) | set(probe_steps))
    rows = settings.edit_branches
    timings: Dict[str, float] = {}

    # ----------------------------------------------- the unmodified generation
    tick = time.time()
    tracer = make_tracer(ctx, steps=record_steps)
    with PredictionProbe(ctx.driver.transformer, tracer, probe_steps) as ref_pred:
        reference, ref_image = traced(ctx, tracer, prompt=prompt, seed=seed,
                                      prompt_id=prompt_id, condition="reference",
                                      save_image=True)
    timings["reference"] = round(time.time() - tick, 1)
    positions = register_positions(reference, steps=edit_steps, layer=settings.selection_block,
                                   highnorm_ratio=settings.highnorm_ratio,
                                   alignment_quantile=settings.alignment_quantile,
                                   max_count=settings.max_registers)
    if not positions:
        summary = dict(keys, complete=True, status="no_register", prompt=prompt,
                       fingerprint=fingerprint, total_seconds=round(time.time() - started, 1))
        (directory / "unit.json").write_text(json.dumps(summary, indent=2))
        log("    excluded: no register at any edited step")
        return dict(status="no_register", **keys)
    ordinary = ordinary_positions(reference, positions, layer=settings.selection_block,
                                  seed=settings.ordinary_seed, salt=(prompt_id, seed))
    groups = _highnorm_others(reference, positions, settings.highnorm_ratio)
    union = _union(positions)
    if ref_image is not None:
        ref_image.save(directory / "images" / "reference.png")

    def observer():
        return GroupObserver(settings.probe_points, groups)

    # ----------------------------------------------- what the unmodified kernel saw
    tick = time.time()
    stores: Dict[str, KVStore] = {"clean": KVStore("clean"), "clean_ordinary": KVStore()}
    ref_observer = observer()
    tracer = make_tracer(ctx, steps=record_steps)
    hook = KernelHook(tracer, layers=zone, steps=edit_steps, rows=rows,
                      records=[(stores["clean"], positions), (stores["clean_ordinary"], ordinary)],
                      observer=ref_observer)
    with PredictionProbe(ctx.driver.transformer, tracer, probe_steps) as rec_pred:
        traced(ctx, tracer, prompt=prompt, seed=seed, prompt_id=prompt_id,
               condition="record", hook=hook, last_step=last)
    exactness = max((float((rec_pred.outputs[s] - ref_pred.outputs[s]).abs().max())
                     for s in rec_pred.outputs if s in ref_pred.outputs), default=float("nan"))
    timings["record"] = round(time.time() - tick, 1)

    def plans_for(condition: RoutingCondition, target_positions) -> List[EditPlan]:
        if condition.residual == "remove_vstar":
            return [EditPlan(edit=remove_direction_edit(target_positions, ctx.vstar),
                             point=InterventionPoint.BLOCK_INPUT, layers=zone, steps=edit_steps,
                             label="remove v*", all_batch_rows=rows == "both")]
        return []

    # ----------------------------------------------- donors
    def donor_store(donor_text: str, donor_id: int, donor_seed_value: int, name: str) -> None:
        tick_d = time.time()
        tr = make_tracer(ctx, steps=edit_steps)
        donor, _ = traced(ctx, tr, prompt=donor_text, seed=donor_seed_value,
                          prompt_id=donor_id, condition=f"donor_{name}", last_step=max(edit_steps))
        donor_positions = register_positions(donor, steps=edit_steps,
                                             layer=settings.selection_block,
                                             highnorm_ratio=settings.highnorm_ratio,
                                             alignment_quantile=settings.alignment_quantile,
                                             max_count=settings.max_registers)
        stores[name] = KVStore(name)
        stores[f"{name}_ordinary"] = KVStore(f"{name}_ordinary")
        tr = make_tracer(ctx, steps=edit_steps)
        h = KernelHook(tr, layers=zone, steps=edit_steps, rows=rows,
                       records=[(stores[name], donor_positions),
                                (stores[f"{name}_ordinary"], ordinary)])
        traced(ctx, tr, prompt=donor_text, seed=donor_seed_value, prompt_id=donor_id,
               condition=f"donor_{name}_record", hook=h, last_step=max(edit_steps))
        timings[f"donor_{name}"] = round(time.time() - tick_d, 1)

    wanted_ops = {c.key_op for c in conditions} | {c.value_op for c in conditions}
    if "other_prompt" in wanted_ops and donor_prompt is not None:
        donor_store(donor_prompt, int(donor_prompt_id if donor_prompt_id is not None else -1),
                    int(seed), "other_prompt")
    if "other_seed" in wanted_ops and donor_seed is not None:
        donor_store(prompt, int(prompt_id), int(donor_seed), "other_seed")

    # ----------------------------------------------- conditions
    tables: Dict[str, List[Dict[str, Any]]] = {"images": [], "attention": [], "content": [],
                                               "prediction": []}
    for row in ref_observer.rows:
        tables["attention"].append(dict(keys, condition="reference", **row))
    observers: Dict[str, GroupObserver] = {}
    ordered = sorted(conditions, key=lambda c: 0 if c.key == "remove_vstar" else 1)
    for condition in ordered:
        if condition.min_registers > min(len(v) for v in positions.values()):
            log(f"    {condition.key:<30} skipped: needs {condition.min_registers} register tokens")
            continue
        names = {condition.key_op, condition.value_op} - {None, "mean", "zero", "permuted"}
        store_names = {n: (f"{n}_ordinary" if condition.target == "ordinary"
                           and n in ("other_prompt", "other_seed", "clean") else n)
                       for n in names}
        if any(s not in stores for s in store_names.values()):
            log(f"    {condition.key:<30} skipped: missing {sorted(store_names.values())}")
            continue
        target_positions = positions if condition.target == "register" else ordinary
        mapped = {n: stores[s] for n, s in store_names.items()}
        tick = time.time()
        records = []
        if condition.key == "remove_vstar":
            stores["removed"] = KVStore("removed")
            records = [(stores["removed"], positions)]
        obs = observer()
        tracer = make_tracer(ctx, steps=record_steps)
        hook = KernelHook(tracer, layers=zone, steps=edit_steps, positions=target_positions,
                          rows=rows, key_op=_op(condition.key_op, mapped),
                          value_op=_op(condition.value_op, mapped), records=records,
                          observer=obs)
        with PredictionProbe(ctx.driver.transformer, tracer, probe_steps) as pred:
            trace, image = traced(ctx, tracer, prompt=prompt, seed=seed, prompt_id=prompt_id,
                                  condition=condition.key,
                                  plans=plans_for(condition, target_positions),
                                  targets=_targets(prompt_id, seed, settings), hook=hook,
                                  save_image=True)
        observers[condition.key] = obs
        ckeys = dict(keys, condition=condition.key, label=condition.label,
                     question=condition.question, target=condition.target)
        metrics: Dict[str, Any] = dict(ckeys, kernel_edits=int(hook.edits))
        if image is not None and ref_image is not None:
            metrics.update(image_metrics(ref_image, image, prompt=prompt, lpips_net=lpips_net,
                                         clip=clip))
            metrics.update(localized_change(ref_image, image, union, ctx.driver.grid))
            if donor_prompt is not None and condition.value_op == "other_prompt":
                ref_sims = _clip_text_similarity(clip, ref_image, [donor_prompt, prompt])
                new_sims = _clip_text_similarity(clip, image, [donor_prompt, prompt])
                metrics["toward_donor_prompt"] = ((new_sims[0] - new_sims[1])
                                                  - (ref_sims[0] - ref_sims[1]))
            image.save(directory / "images" / f"{condition.key}.png")
        for step, out in pred.outputs.items():
            if step in ref_pred.outputs:
                tables["prediction"].append(dict(ckeys, step=int(step), **prediction_change(
                    ref_pred.outputs[step], out, positions.get(step, union), ctx.driver.grid)))
        tables["images"].append(metrics)
        for r in obs.rows:
            tables["attention"].append(dict(ckeys, **r))
        for r in content_comparison(ref_observer, obs):
            tables["content"].append(dict(ckeys, **r))
        timings[condition.key] = round(time.time() - tick, 1)
        log(f"    {condition.key:<30} {timings[condition.key]:>6.1f}s  "
            f"{int(hook.edits)} kernel edits")
        del trace

    summary = dict(keys, complete=True, status="done", prompt=prompt,
                   donor_prompt=donor_prompt, donor_seed=donor_seed, fingerprint=fingerprint,
                   settings=settings.row(), conditions=[c.key for c in conditions],
                   registers_per_step={int(s): len(v) for s, v in positions.items()},
                   register_positions={int(s): v for s, v in positions.items()},
                   record_pass_max_prediction_difference=exactness,
                   kv_store_megabytes=round(sum(s.nbytes() for s in stores.values()) / 2**20, 1),
                   timings_seconds=timings, total_seconds=round(time.time() - started, 1))
    _finish_unit(directory, tables, summary)
    return dict(status="done", total_seconds=summary["total_seconds"], **keys)


# ================================================================ persistence
@dataclass(frozen=True)
class PersistenceCondition:
    """One one-shot edit at the persistence block and step: a norm scale and a rotation."""

    key: str
    label: str
    factor: float = 1.0
    theta: float = 0.0

    def edit(self, positions: Positions, direction: torch.Tensor, seed: int = 0) -> Callable:
        if self.theta:
            return rotate_edit(positions, direction, self.theta, factor=self.factor, seed=seed)
        return scale_edit(positions, self.factor)


PERSISTENCE_CONDITIONS: Tuple[PersistenceCondition, ...] = (
    PersistenceCondition("norm_x0.25", "norm x0.25, direction kept", factor=0.25),
    PersistenceCondition("norm_x0.5", "norm x0.5, direction kept", factor=0.5),
    PersistenceCondition("norm_x2", "norm x2, direction kept", factor=2.0),
    PersistenceCondition("rotate20_norm_x0.5", "rotated 20 deg off v*, norm x0.5",
                         factor=0.5, theta=20.0),
    PersistenceCondition("rotate20", "rotated 20 deg off v*, norm kept", factor=1.0, theta=20.0),
    PersistenceCondition("rotate20_norm_x2", "rotated 20 deg off v*, norm x2", factor=2.0,
                         theta=20.0),
)


def _sink_readout(obs, ids: Sequence[int]) -> Dict[str, float]:
    if obs is None or obs.incoming is None or not ids:
        return dict(sink_share_vs_uniform=float("nan"), sink_top1_fraction=float("nan"))
    incoming = obs.incoming.float()
    n = int(incoming.shape[-1])
    index = torch.as_tensor([int(t) for t in ids if int(t) < n], dtype=torch.long)
    if index.numel() == 0:
        return dict(sink_share_vs_uniform=float("nan"), sink_top1_fraction=float("nan"))
    share = incoming[:, index].sum(-1) / index.numel() * n
    top1 = torch.isin(incoming.argmax(-1), index).float()
    return dict(sink_share_vs_uniform=float(share.mean()), sink_top1_fraction=float(top1.mean()))


def persistence_rows(reference, treated, *, condition: PersistenceCondition, step: int,
                     layer: int, n_registers: int, positions: Sequence[int],
                     direction: torch.Tensor, ref_pre: Optional[KVStore] = None,
                     treated_pre: Optional[KVStore] = None,
                     seed: int = 0) -> List[Dict[str, Any]]:
    """Per-layer readouts of a one-shot edit against the unmodified (sham) run.

    ``perturbation_retained`` is ``|x_edit - x_ref|`` over its size where it was written.
    Passive dynamics (later updates independent of the register's state) keep it at one;
    active repair drives it toward zero. ``restoring_gain_vstar`` is the share of the
    ``v*`` projection gap at a block's input that the block itself closes.
    """
    v = _unit(direction)
    p = int(n_registers)
    before = reference.at(int(step), int(layer) - 1)
    if before is None or before.token_states is None or p == 0:
        return []
    edit = condition.edit({int(step): list(range(p))}, v, seed)
    ref_in = before.token_states[:p].float()
    ctx = EditContext(layer=int(layer), step=int(step), point=InterventionPoint.BLOCK_INPUT,
                      targets=None)
    edited = edit(ref_in.clone(), ctx)
    cond_in = ref_in if edited is None else edited.float()
    e_in = cond_in - ref_in
    e_in_v = e_in @ v
    e_in_orth = (e_in - e_in_v[:, None] * v[None, :]).norm(dim=-1)
    out: List[Dict[str, Any]] = []
    prev_ref, prev_cond = ref_in, cond_in
    last = max(l for (s, l) in reference.rows if s == int(step))
    for current in range(int(layer), int(last) + 1):
        r_obs, c_obs = reference.at(int(step), current), treated.at(int(step), current)
        if (r_obs is None or c_obs is None or r_obs.token_states is None
                or c_obs.token_states is None):
            break
        x_ref = r_obs.token_states[:p].float()
        x_c = c_obs.token_states[:p].float()
        e = x_c - x_ref
        e_v = e @ v
        e_orth = (e - e_v[:, None] * v[None, :]).norm(dim=-1)
        d_ref, d_c = x_ref - prev_ref, x_c - prev_cond
        gap_v = (prev_cond - prev_ref) @ v
        row = dict(condition=condition.key, label=condition.label, factor=condition.factor,
                   theta=condition.theta, step=int(step), layer=int(current),
                   depth_after_edit=int(current) - int(layer))
        safe = lambda a, b: (a / b) if abs(b) > 1e-9 else float("nan")  # noqa: E731
        row["perturbation_retained"] = float((e.norm(dim=-1) /
                                              e_in.norm(dim=-1).clamp_min(1e-9)).mean()) \
            if float(e_in.norm()) > 1e-6 else float("nan")
        row["perturbation_retained_vstar"] = float(np.nanmean([
            safe(float(a), float(b)) if abs(float(b)) > 1e-6 * max(float(n), 1e-9) else np.nan
            for a, b, n in zip(e_v, e_in_v, e_in.norm(dim=-1))])) if p else float("nan")
        row["perturbation_retained_orthogonal"] = float(np.nanmean([
            safe(float(a), float(b)) if float(b) > 1e-6 else np.nan
            for a, b in zip(e_orth, e_in_orth)]))
        row["norm_ratio"] = float((x_c.norm(dim=-1) / x_ref.norm(dim=-1).clamp_min(1e-9)).mean())
        cos_ref = (x_ref @ v) / x_ref.norm(dim=-1).clamp_min(1e-9)
        cos_c = (x_c @ v) / x_c.norm(dim=-1).clamp_min(1e-9)
        row["cos_vstar_reference"] = float(cos_ref.mean())
        row["cos_vstar_edited"] = float(cos_c.mean())
        row["angle_gap_degrees"] = float((torch.rad2deg(torch.acos(cos_c.clamp(-1, 1)))
                                          - torch.rad2deg(torch.acos(cos_ref.clamp(-1, 1)))).mean())
        row["update_ratio"] = float((d_c.norm(dim=-1) / d_ref.norm(dim=-1).clamp_min(1e-9)).mean())
        row["update_cosine"] = float(torch.nn.functional.cosine_similarity(d_c, d_ref, dim=-1).mean())
        row["restoring_gain_vstar"] = float(np.nanmean([
            safe(-float(a), float(b)) if abs(float(b)) > 1e-6 else np.nan
            for a, b in zip((d_c - d_ref) @ v, gap_v)]))
        if ref_pre is not None and treated_pre is not None:
            pr = ref_pre.get(int(step), current, "x:conditional")
            pc = treated_pre.get(int(step), current, "x:conditional")
            if pr is not None and pc is not None and pr.shape[0] >= p and pc.shape[0] >= p:
                pr, pc = pr[:p].float(), pc[:p].float()
                attn_ref, attn_c = pr - prev_ref, pc - prev_cond
                mlp_ref, mlp_c = x_ref - pr, x_c - pc
                row["restoring_gain_vstar_attention"] = float(np.nanmean([
                    safe(-float(a), float(b)) if abs(float(b)) > 1e-6 else np.nan
                    for a, b in zip((attn_c - attn_ref) @ v, gap_v)]))
                row["restoring_gain_vstar_mlp"] = float(np.nanmean([
                    safe(-float(a), float(b)) if abs(float(b)) > 1e-6 else np.nan
                    for a, b in zip((mlp_c - mlp_ref) @ v, gap_v)]))
        ref_sink = _sink_readout(r_obs, positions)
        cond_sink = _sink_readout(c_obs, positions)
        row.update({f"{k}_reference": val for k, val in ref_sink.items()})
        row.update({f"{k}_edited": val for k, val in cond_sink.items()})
        out.append(row)
        prev_ref, prev_cond = x_ref, x_c
    nxt_r = reference.at(int(step) + 1, int(layer))
    nxt_c = treated.at(int(step) + 1, int(layer))
    if out and nxt_r is not None and nxt_c is not None and nxt_r.token_states is not None \
            and nxt_c.token_states is not None:
        ratio = (nxt_c.token_states[:p].float().norm(dim=-1)
                 / nxt_r.token_states[:p].float().norm(dim=-1).clamp_min(1e-9)).mean()
        for row in out:
            row["next_step_norm_ratio"] = float(ratio)
    return out


def run_persistence_unit(ctx, settings: FunctionSettings, *, prompt_id: int, prompt: str,
                         seed: int, root,
                         conditions: Sequence[PersistenceCondition] = PERSISTENCE_CONDITIONS,
                         n_ordinary: int = 8, log: Callable = print) -> Dict[str, Any]:
    """Question 4 for one ``(prompt, seed)``: one-shot norm and direction edits. Resumable."""
    import pandas as pd

    step = int(settings.persistence_step if settings.persistence_step is not None
               else settings.edit_steps[-1])
    layer = int(settings.persistence_layer if settings.persistence_layer is not None
                else settings.selection_block)
    conditions = list(conditions)
    fingerprint = (settings.fingerprint() + f"|persistence {step} {layer}|"
                   + ",".join(c.key for c in conditions))
    if unit_is_complete(root, prompt_id, seed, fingerprint):
        return dict(status="skipped", prompt_id=int(prompt_id), seed=int(seed))
    started = time.time()
    directory = unit_directory(root, prompt_id, seed)
    directory.mkdir(parents=True, exist_ok=True)
    keys = dict(checkpoint=settings.checkpoint, prompt_id=int(prompt_id), seed=int(seed))
    n_layers = int(ctx.driver.n_layers)
    steps = sorted({step, min(step + 1, int(settings.n_steps) - 1)})
    last = steps[-1]

    tracer = make_tracer(ctx, steps=[step])
    first, _ = traced(ctx, tracer, prompt=prompt, seed=seed, prompt_id=prompt_id,
                      condition="positions", last_step=step)
    positions = register_positions(first, steps=[step], layer=settings.selection_block,
                                   highnorm_ratio=settings.highnorm_ratio,
                                   alignment_quantile=settings.alignment_quantile,
                                   max_count=settings.max_registers).get(step, [])
    if not positions:
        (directory / "unit.json").write_text(json.dumps(dict(
            keys, complete=True, status="no_register", fingerprint=fingerprint), indent=2))
        return dict(status="no_register", **keys)
    ordinary = ordinary_positions(first, {step: positions}, layer=settings.selection_block,
                                  seed=settings.ordinary_seed, salt=(prompt_id, seed),
                                  count=n_ordinary).get(step, [])
    keep = list(positions) + list(ordinary)
    pre_layers = [l for l in range(layer, n_layers)
                  if ctx.driver.adapter.intervention_capability(
                      ctx.driver.refs[l], InterventionPoint.PRE_MLP_RESIDUAL).supported]

    def run(condition: PersistenceCondition):
        pre = KVStore(f"pre_mlp_{condition.key}")
        plans = [EditPlan(edit=condition.edit({step: positions}, ctx.vstar,
                                              seed=settings.ordinary_seed),
                          point=InterventionPoint.BLOCK_INPUT, layers=[layer], steps=[step],
                          label=condition.key,
                          all_batch_rows=settings.edit_branches == "both")]
        if pre_layers:
            plans.append(EditPlan(edit=RowRecorder({step: positions}, pre),
                                  point=InterventionPoint.PRE_MLP_RESIDUAL, layers=pre_layers,
                                  steps=[step], label="read pre-MLP rows"))
        tr = make_tracer(ctx, steps=steps, attention_steps=[step], keep_tokens=keep)
        trace, _ = traced(ctx, tr, prompt=prompt, seed=seed, prompt_id=prompt_id,
                          condition=condition.key, plans=plans,
                          targets=_targets(prompt_id, seed, settings), last_step=last)
        return trace, pre

    sham = PersistenceCondition("sham", "sham: hook installed, nothing changed", factor=1.0)
    tick = time.time()
    reference, ref_pre = run(sham)
    timings = {"sham": round(time.time() - tick, 1)}
    rows: List[Dict[str, Any]] = []
    for condition in conditions:
        tick = time.time()
        trace, pre = run(condition)
        for r in persistence_rows(reference, trace, condition=condition, step=step, layer=layer,
                                  n_registers=len(positions), positions=positions,
                                  direction=ctx.vstar, ref_pre=ref_pre, treated_pre=pre,
                                  seed=settings.ordinary_seed):
            rows.append(dict(keys, **r))
        # Spillover onto ordinary tokens the edit never touched.
        obs_r, obs_c = reference.at(step, min(layer + 4, n_layers - 1)), trace.at(
            step, min(layer + 4, n_layers - 1))
        if obs_r is not None and obs_c is not None and obs_r.token_states is not None \
                and obs_c.token_states is not None and ordinary:
            p = len(positions)
            spill = ((obs_c.token_states[p:].float() - obs_r.token_states[p:].float()).norm(dim=-1)
                     / obs_r.token_states[p:].float().norm(dim=-1).clamp_min(1e-9)).mean()
            for r in rows:
                if r["condition"] == condition.key:
                    r["ordinary_change_4_blocks_later"] = float(spill)
        timings[condition.key] = round(time.time() - tick, 1)
        log(f"    {condition.key:<22} {timings[condition.key]:>6.1f}s")
        del trace
    summary = dict(keys, complete=True, status="done", prompt=prompt, fingerprint=fingerprint,
                   step=step, layer=layer, registers=len(positions), positions=positions,
                   ordinary=ordinary, pre_mlp_layers=pre_layers, timings_seconds=timings,
                   total_seconds=round(time.time() - started, 1))
    pd.DataFrame(rows).to_csv(directory / "persistence.csv", index=False)
    (directory / "unit.json").write_text(json.dumps(summary, indent=2, default=_jsonable))
    return dict(status="done", total_seconds=summary["total_seconds"], **keys)


# ================================================================== direction
DIRECTION_ROLES = ("highnorm", "sink", "sink_not_highnorm", "channel_matched", "ordinary")


def collect_direction_rows(ctx, settings: FunctionSettings, *, prompt_id: int, prompt: str,
                           seed: int, layers: Sequence[int], step: Optional[int] = None,
                           n_ordinary: int = 64, n_channel: int = 16,
                           max_rows: int = 64) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Token states of five populations, from one unmodified generation.

    At block ``l``'s output: high-norm tokens (at least ``highnorm_ratio`` times the median),
    attention sinks chosen by attention alone (each head's most attended image key in block
    ``l + 1``, which reads exactly these states), sinks that are not high-norm, tokens that
    carry the most dominant-channel activation without being high-norm or a sink, and a
    random sample of ordinary tokens.
    """
    step = int(step if step is not None else (settings.direction_step
                                              or settings.edit_steps[-1]))
    layers = [int(l) for l in layers]
    n_layers = int(ctx.driver.n_layers)
    tracer = make_tracer(ctx, steps=[step], attention_steps=[step], full_state_layers=layers)
    trace, _ = traced(ctx, tracer, prompt=prompt, seed=seed, prompt_id=prompt_id,
                      condition="direction", last_step=step)
    channel = int(settings.dominant_channel if settings.dominant_channel is not None
                  else ctx.dominant_channel)
    v = _unit(ctx.vstar)
    rows: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []
    rng = np.random.default_rng([int(settings.ordinary_seed), int(prompt_id), int(seed), step])
    for layer in layers:
        obs = trace.at(step, layer)
        nxt = trace.at(step, layer + 1) if layer + 1 < n_layers else None
        if obs is None or obs.states is None:
            continue
        states = obs.states.float()
        n = int(states.shape[0])
        norm = states.norm(dim=-1)
        median = float(norm.median())
        cos = (states @ v.to(states.device)) / norm.clamp_min(1e-9)
        order = torch.argsort(norm, descending=True)
        highnorm = [int(t) for t in order.tolist() if float(norm[t]) >= settings.highnorm_ratio
                    * median][:max_rows]
        share = torch.zeros(n)
        sinks: List[int] = []
        if nxt is not None and nxt.incoming is not None:
            incoming = nxt.incoming.float()
            share = incoming.max(0).values * n
            tops = sorted({int(t) for t in incoming.argmax(-1).tolist()},
                          key=lambda t: -float(share[t]))
            sinks = tops[:max_rows]
        hn, sk = set(highnorm), set(sinks)
        sink_only = [t for t in sinks if t not in hn]
        excluded = hn | sk
        candidates = [t for t in range(n) if t not in excluded]
        by_channel = sorted(candidates, key=lambda t: -abs(float(states[t, channel])))
        channel_matched = by_channel[:n_channel]
        taken = set(channel_matched)
        pool = [t for t in candidates if t not in taken and float(norm[t]) < 2.0 * median]
        ordinary = [int(t) for t in rng.choice(pool, size=min(n_ordinary, len(pool)),
                                               replace=False)] if pool else []
        for role, ids in (("highnorm", highnorm), ("sink", sinks), ("sink_not_highnorm", sink_only),
                          ("channel_matched", channel_matched), ("ordinary", ordinary)):
            for t in ids:
                rows.append(states[t].cpu().numpy().astype(np.float16))
                meta.append(dict(prompt_id=int(prompt_id), seed=int(seed), step=step,
                                 layer=int(layer), role=role, token=int(t),
                                 norm_vs_median=float(norm[t]) / max(median, 1e-9),
                                 max_incoming_vs_uniform=float(share[t]),
                                 cos_vstar=float(cos[t]),
                                 channel_value=float(states[t, channel])))
    data = np.stack(rows) if rows else np.zeros((0, int(v.numel())), dtype=np.float16)
    return data, meta


def _top_direction(rows: torch.Tensor) -> Optional[torch.Tensor]:
    if rows.shape[0] < 2:
        return None
    _, _, vh = torch.linalg.svd(rows, full_matrices=False)
    u = vh[0]
    if float((rows @ u).mean()) < 0:
        u = -u
    return u


def direction_report(rows: np.ndarray, meta, vstar: torch.Tensor, *, dominant_channel: int,
                     exclusions: Sequence[str] = ("none", "dominant", "top2", "top5"),
                     roles: Sequence[str] = DIRECTION_ROLES):
    """How tightly each population shares one direction, and whether that direction is v*.

    For each block and each channel exclusion (``dominant`` zeroes the dominant channel,
    ``topK`` zeroes the K channels with the largest mean absolute value over the ordinary
    tokens, the dominant one always among them), every row is unit-normalised and a
    population's direction is its top right-singular vector (uncentred, as v* is fitted).
    ``concentration`` is the mean squared cosine of held-out rows with a direction fitted on
    the other prompts (prompt-parity split, both ways). ``split_half_cosine`` compares the
    two halves' directions. Returns the population table and the pairwise |cosine| table.
    """
    import pandas as pd

    meta = pd.DataFrame(meta)
    if meta.empty:
        return pd.DataFrame(), pd.DataFrame()
    x_all = torch.from_numpy(np.array(rows, dtype=np.float32, copy=True))
    v_full = _unit(vstar)
    pop_rows, pair_rows = [], []
    for layer in sorted(meta["layer"].unique()):
        in_layer = torch.from_numpy((meta["layer"] == layer).to_numpy().copy())
        x_layer = x_all[in_layer]
        m_layer = meta[in_layer.numpy()].reset_index(drop=True)
        ordinary = x_layer[torch.from_numpy((m_layer["role"] == "ordinary").to_numpy().copy())]
        ranking = (torch.argsort(ordinary.abs().mean(0), descending=True).tolist()
                   if ordinary.shape[0] else [])
        for exclusion in exclusions:
            if exclusion == "none":
                drop: List[int] = []
            elif exclusion == "dominant":
                drop = [int(dominant_channel)]
            elif exclusion.startswith("top"):
                # The dominant channel plus the next k-1 loudest channels of ordinary tokens.
                k = int(exclusion[3:])
                others = [c for c in ranking if c != int(dominant_channel)]
                drop = sorted({int(dominant_channel), *others[:max(k - 1, 0)]})
            else:
                raise ValueError(f"unknown exclusion {exclusion!r}")
            keep = torch.ones(x_layer.shape[1], dtype=torch.bool)
            if drop:
                keep[drop] = False
            xs = torch.nn.functional.normalize(x_layer * keep, dim=-1)
            vs = torch.nn.functional.normalize(v_full * keep, dim=0)
            directions: Dict[str, torch.Tensor] = {"vstar": vs}
            for role in roles:
                mask = (m_layer["role"] == role).to_numpy().copy()
                xr = xs[torch.from_numpy(mask)]
                prompts = m_layer.loc[mask, "prompt_id"].to_numpy()
                if xr.shape[0] < 4:
                    continue
                u_all = _top_direction(xr)
                if u_all is None:
                    continue
                directions[role] = u_all
                halves = [prompts % 2 == 0, prompts % 2 == 1]
                conc, split = [], float("nan")
                fitted = []
                for a, b in ((0, 1), (1, 0)):
                    if halves[a].sum() >= 2 and halves[b].sum() >= 1:
                        u = _top_direction(xr[torch.from_numpy(halves[a])])
                        if u is not None:
                            fitted.append(u)
                            conc.append(float(((xr[torch.from_numpy(halves[b])] @ u) ** 2).mean()))
                if len(fitted) == 2:
                    split = float(abs(fitted[0] @ fitted[1]))
                pop_rows.append(dict(
                    layer=int(layer), exclusion=exclusion, channels_dropped=len(drop),
                    population=role, n_rows=int(xr.shape[0]),
                    n_prompts=int(len(np.unique(prompts))),
                    concentration=float(np.mean(conc)) if conc else float("nan"),
                    concentration_in_sample=float(((xr @ u_all) ** 2).mean()),
                    concentration_on_vstar=float(((xr @ vs) ** 2).mean()),
                    split_half_cosine=split, cos_with_vstar=float(abs(u_all @ vs))))
            names = list(directions)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    pair_rows.append(dict(layer=int(layer), exclusion=exclusion, a=a, b=b,
                                          abs_cosine=float(abs(directions[a] @ directions[b]))))
    return pd.DataFrame(pop_rows), pd.DataFrame(pair_rows)


TRANSFER_DIRECTIONS = ("vstar", "dominant_channel", "vstar_without_channel", "ordinary_mean",
                       "random")


def transfer_directions(vstar: torch.Tensor, channel: int, ordinary_mean: Optional[torch.Tensor],
                        seed: int = 0) -> Dict[str, torch.Tensor]:
    """Unit directions written by the transfer arm, all oriented like v*."""
    v = _unit(vstar)
    e = torch.zeros_like(v)
    e[int(channel)] = 1.0 if float(v[int(channel)]) >= 0 else -1.0
    remainder = v.clone()
    remainder[int(channel)] = 0.0
    out = {"vstar": v, "dominant_channel": e, "vstar_without_channel": _unit(remainder),
           "random": orthogonal_direction(v, seed + 101)}
    if ordinary_mean is not None:
        out["ordinary_mean"] = _unit(ordinary_mean)
    return out


def run_transfer_unit(ctx, settings: FunctionSettings, *, prompt_id: int, prompt: str, seed: int,
                      root, layer: Optional[int] = None, readout_step: Optional[int] = None,
                      directions: Sequence[str] = TRANSFER_DIRECTIONS, read_layers: int = 8,
                      n_targets: Optional[int] = None, log: Callable = print) -> Dict[str, Any]:
    """Question 5, causal arm: which direction makes an ordinary token a sink. Resumable.

    At ``layer``'s input, at every edited step up to ``readout_step``, count-matched
    ordinary tokens get their component along a direction set to the natural register's
    median norm at that step. The attention they then receive is read at ``readout_step``.
    """
    import pandas as pd

    layer = int(layer if layer is not None else settings.selection_block)
    step = int(readout_step if readout_step is not None else settings.edit_steps[-1])
    edit_steps = [s for s in settings.edit_steps if s <= step] or [step]
    fingerprint = (settings.fingerprint() + f"|transfer {layer} {step} {read_layers}|"
                   + ",".join(directions))
    if unit_is_complete(root, prompt_id, seed, fingerprint):
        return dict(status="skipped", prompt_id=int(prompt_id), seed=int(seed))
    started = time.time()
    directory = unit_directory(root, prompt_id, seed)
    directory.mkdir(parents=True, exist_ok=True)
    keys = dict(checkpoint=settings.checkpoint, prompt_id=int(prompt_id), seed=int(seed))
    n_layers = int(ctx.driver.n_layers)
    read = list(range(layer, min(layer + int(read_layers), n_layers - 1) + 1))
    record = sorted(set(edit_steps) | {step})

    tracer = make_tracer(ctx, steps=record, attention_steps=[step],
                         full_state_layers=[layer - 1])
    reference, _ = traced(ctx, tracer, prompt=prompt, seed=seed, prompt_id=prompt_id,
                          condition="reference", last_step=step)
    positions = register_positions(reference, steps=record, layer=settings.selection_block,
                                   highnorm_ratio=settings.highnorm_ratio,
                                   alignment_quantile=settings.alignment_quantile,
                                   max_count=settings.max_registers)
    if step not in positions:
        (directory / "unit.json").write_text(json.dumps(dict(
            keys, complete=True, status="no_register", fingerprint=fingerprint), indent=2))
        return dict(status="no_register", **keys)
    count = int(n_targets or min(8, len(positions[step])))
    # The same tokens at every step, never a register at any of them.
    ever = _union(positions)
    chosen = ordinary_positions(reference, {step: ever}, layer=settings.selection_block,
                                seed=settings.ordinary_seed, salt=(prompt_id, seed, 7),
                                count=count).get(step, [])
    targets = {s: list(chosen) for s in record}
    magnitude = {}
    for s in edit_steps:
        obs = reference.at(s, layer - 1)
        ids = positions.get(s, [])
        if obs is not None and ids:
            magnitude[s] = float(obs.norm.float()[ids].median())
    states = reference.at(step, layer - 1).states if reference.at(step, layer - 1) else None
    ordinary_mean = None
    if states is not None:
        ids = [t for t in range(int(states.shape[0])) if t not in set(positions[step])]
        ordinary_mean = torch.nn.functional.normalize(states[ids].float(), dim=-1).mean(0)
    channel = int(settings.dominant_channel if settings.dominant_channel is not None
                  else ctx.dominant_channel)
    table = transfer_directions(ctx.vstar, channel, ordinary_mean, settings.ordinary_seed)

    def readout(trace, name: str, d: Optional[torch.Tensor]) -> List[Dict[str, Any]]:
        out = []
        tgt = targets.get(step, [])
        for l in read:
            obs = trace.at(step, l)
            if obs is None:
                continue
            row = dict(keys, direction=name, step=step, layer=l, depth_after_write=l - layer,
                       n_targets=len(tgt))
            row.update({f"target_{k}": v for k, v in _sink_readout(obs, tgt).items()})
            row.update({f"register_{k}": v
                        for k, v in _sink_readout(obs, positions[step]).items()})
            if obs.token_states is not None and d is not None and len(tgt):
                xs = obs.token_states[:len(tgt)].float()
                row["target_cos_with_direction"] = float(
                    ((xs @ d) / xs.norm(dim=-1).clamp_min(1e-9)).mean())
                row["target_norm_vs_median"] = float(xs.norm(dim=-1).mean() / obs.norm.median())
            out.append(row)
        return out

    rows: List[Dict[str, Any]] = []
    tick = time.time()
    tr = make_tracer(ctx, steps=[step], attention_steps=[step], keep_tokens=targets.get(step, []))
    baseline, _ = traced(ctx, tr, prompt=prompt, seed=seed, prompt_id=prompt_id,
                         condition="none", last_step=step)
    rows += readout(baseline, "none", None)
    timings = {"none": round(time.time() - tick, 1)}
    for name in directions:
        if name not in table:
            continue
        tick = time.time()
        d = table[name]
        plan = EditPlan(edit=write_direction_edit(targets, d, magnitude),
                        point=InterventionPoint.BLOCK_INPUT, layers=[layer], steps=edit_steps,
                        label=f"write {name}", all_batch_rows=settings.edit_branches == "both")
        tr = make_tracer(ctx, steps=[step], attention_steps=[step],
                         keep_tokens=targets.get(step, []))
        trace, _ = traced(ctx, tr, prompt=prompt, seed=seed, prompt_id=prompt_id,
                          condition=name, plans=[plan],
                          targets=_targets(prompt_id, seed, settings), last_step=step)
        rows += readout(trace, name, d)
        timings[name] = round(time.time() - tick, 1)
        log(f"    write {name:<24} {timings[name]:>6.1f}s")
    pd.DataFrame(rows).to_csv(directory / "transfer.csv", index=False)
    (directory / "unit.json").write_text(json.dumps(dict(
        keys, complete=True, status="done", prompt=prompt, fingerprint=fingerprint, layer=layer,
        step=step, targets=targets.get(step, []), magnitude=magnitude, timings_seconds=timings,
        total_seconds=round(time.time() - started, 1)), indent=2, default=_jsonable))
    return dict(status="done", **keys)


# ===================================================================== probes
PROBE_OBJECTS = ("dog", "cat", "car", "bird")
PROBE_COLORS = ("red", "blue", "green", "yellow")
PROBE_STYLES = (("photo", "a photo of"), ("painting", "an oil painting of"))
PROBE_SIDES = ("left", "right")


def probe_prompt_grid(objects: Sequence[str] = PROBE_OBJECTS,
                      colors: Sequence[str] = PROBE_COLORS,
                      styles: Sequence[Tuple[str, str]] = PROBE_STYLES,
                      sides: Sequence[str] = PROBE_SIDES) -> List[Dict[str, str]]:
    """A full factorial grid of prompts with known attributes, for the probes."""
    grid = []
    for style, opening in styles:
        for colour in colors:
            for obj in objects:
                for side in sides:
                    grid.append(dict(prompt=f"{opening} a {colour} {obj} on the {side} side of "
                                            f"the image, plain background",
                                     object=obj, color=colour, style=style, side=side))
    return grid


def collect_probe_features(ctx, settings: FunctionSettings, *, prompt_id: int, prompt: str,
                           seed: int, layers: Optional[Sequence[int]] = None,
                           steps: Optional[Sequence[int]] = None, n_ordinary: int = 8,
                           candidate_seed: int = 1234) -> Dict[str, np.ndarray]:
    """Register and ordinary features from one generation, ended at the last probe step.

    Per ``(step, layer)``: the register's mean and top state (block output), the mean key and
    value the register shows the next attention (from the block input), and the same for
    count-matched ordinary tokens from a fixed candidate list. Probe layers must come after
    the selection block, which is where the register is found during the run.
    """
    sel = int(settings.selection_block)
    if layers is None:
        # The block right after the selection block, plus every later probe block.
        layers = sorted({sel + 1, *[int(l) for l in settings.probe_layers if l > sel]})
    layers = [int(l) for l in layers]
    if any(l <= sel for l in layers):
        raise ValueError(f"probe layers {layers} must come after the selection block {sel}")
    steps = [int(s) for s in (steps if steps is not None else settings.probe_steps)]
    tracer = make_tracer(ctx, steps=steps, full_state_layers=layers)
    live = LivePositions(tracer, layer=sel, highnorm_ratio=settings.highnorm_ratio,
                         alignment_quantile=settings.alignment_quantile,
                         max_count=settings.max_registers)
    n_img = int(getattr(ctx.driver, "n_img", 0) or 0)
    candidates = list(np.random.default_rng(candidate_seed).permutation(max(n_img, 1)))

    def live_ordinary(step: int) -> List[int]:
        # A fixed candidate order, skipping the register and any token above twice the
        # median norm at the selection block, so the control is never a near-register.
        reg = set(live(step))
        obs = tracer.trace.at(int(step), sel)
        bar = 2.0 * float(obs.norm.float().median()) if obs is not None else float("inf")
        pick = [int(t) for t in candidates if int(t) not in reg
                and (obs is None or float(obs.norm[int(t)]) < bar)]
        return pick[:max(n_ordinary, 1)]

    reg_store, ord_store = KVStore("register"), KVStore("ordinary")
    hook = KernelHook(tracer, layers=layers, steps=steps, rows="conditional",
                      records=[(reg_store, live), (ord_store, live_ordinary)])
    trace, _ = traced(ctx, tracer, prompt=prompt, seed=seed, prompt_id=prompt_id,
                      condition="probe", hook=hook, last_step=max(steps))
    out: Dict[str, np.ndarray] = {}
    for s in steps:
        reg = live(s)
        ordinary = live_ordinary(s)
        for l in layers:
            obs = trace.at(s, l)
            tag = f"s{s}_l{l}"
            if obs is None or obs.states is None or not reg:
                continue
            states = obs.states.float()
            out[f"register_state_mean@{tag}"] = states[reg].mean(0).numpy()
            out[f"register_state_top@{tag}"] = states[reg[0]].numpy()
            out[f"ordinary_state_mean@{tag}"] = states[ordinary[:len(reg)] or ordinary].mean(0).numpy()
            out[f"ordinary_state_single@{tag}"] = states[ordinary[0]].numpy()
            out[f"all_tokens_state_mean@{tag}"] = states.mean(0).numpy()
            for name, store in (("register", reg_store), ("ordinary", ord_store)):
                for which in ("k", "v"):
                    t = store.get(s, l, which)
                    if t is not None:
                        size = len(reg) if name == "ordinary" else int(t.shape[2])
                        mean = t[-1][:, :max(size, 1), :].float().mean(1)
                        out[f"{name}_{'key' if which == 'k' else 'value'}_mean@{tag}"] = \
                            mean.flatten().numpy()
            out[f"n_registers@{tag}"] = np.array([len(reg)], dtype=np.float32)
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def probe_scores(features: Mapping[Tuple[int, int], Mapping[str, np.ndarray]], labels,
                 targets: Sequence[str] = ("object", "color", "style", "side"),
                 n_splits: int = 5, seed: int = 0, C: float = 0.1):
    """Cross-validated linear-probe accuracy for every feature and target.

    ``features`` maps ``(prompt_id, seed)`` to that unit's feature vectors; ``labels`` is a
    table with ``prompt_id`` and the target columns. Folds are grouped by prompt, so a
    probe is never tested on a seed of a prompt it was trained on. ``shuffled_accuracy`` is
    the same probe trained on permuted labels: the level a feature reaches by chance.
    """
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = pd.DataFrame(labels).set_index("prompt_id")
    units = sorted(features)
    names = sorted({k for u in units for k in features[u] if not k.startswith("n_registers")})
    rows = []
    rng = np.random.default_rng(seed)
    for name in names:
        have = [u for u in units if name in features[u] and u[0] in labels.index]
        if len(have) < 2 * n_splits:
            continue
        X = np.stack([features[u][name] for u in have])
        groups = np.array([u[0] for u in have])
        splits = min(n_splits, len(np.unique(groups)))
        if splits < 2:
            continue
        cv = GroupKFold(n_splits=splits)
        feature, _, where = name.partition("@")
        for target in targets:
            if target not in labels.columns:
                continue
            y = labels.loc[groups, target].to_numpy()
            if len(np.unique(y)) < 2:
                continue
            scores, nulls = [], []
            y_null = rng.permutation(y)
            for train, test in cv.split(X, y, groups):
                for labels_used, sink in ((y, scores), (y_null, nulls)):
                    if len(np.unique(labels_used[train])) < 2:
                        continue
                    model = make_pipeline(StandardScaler(),
                                          LogisticRegression(C=C, max_iter=3000))
                    model.fit(X[train], labels_used[train])
                    sink.append(float((model.predict(X[test]) == labels_used[test]).mean()))
            values, counts = np.unique(y, return_counts=True)
            rows.append(dict(feature=feature, where=where, target=target, n_units=len(have),
                             accuracy=float(np.mean(scores)) if scores else float("nan"),
                             accuracy_sd=float(np.std(scores)) if scores else float("nan"),
                             shuffled_accuracy=float(np.mean(nulls)) if nulls else float("nan"),
                             chance=float(counts.max() / counts.sum())))
    return pd.DataFrame(rows)


# ===================================================================== tables
def collect_tables(root, name: str):
    """Every unit's ``<name>.csv`` under ``root``, concatenated (empty frame if none)."""
    import pandas as pd

    frames = []
    for path in sorted(Path(root).glob(f"*/{name}.csv")):
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        if not frame.empty:
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def effect_summary(frame, value: str, *, by: str = "condition", reference: Optional[str] = None,
                   iterations: int = 2000):
    """Mean of ``value`` per condition with a prompt-clustered 95% interval.

    With ``reference`` (for example ``remove_vstar``) each condition's mean is also given as
    a share of the reference condition's mean.
    """
    import pandas as pd
    from .causal_stats import bootstrap_mean

    if frame is None or frame.empty or value not in frame.columns:
        return pd.DataFrame()
    out = []
    for name, part in frame.groupby(by):
        est = bootstrap_mean(part, value, iterations=iterations, label=str(name))
        out.append(dict({by: name}, mean=est.value, ci_low=est.ci_low, ci_high=est.ci_high,
                        n_units=est.n_units, n_prompts=est.n_clusters))
    table = pd.DataFrame(out)
    if reference is not None and reference in set(table[by]):
        base = float(table.loc[table[by] == reference, "mean"].iloc[0])
        table[f"share_of_{reference}"] = table["mean"] / base if base else float("nan")
    return table
