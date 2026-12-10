# Figures for the T13 and T28 experiments

This folder redraws the figures of two register experiments from the saved result tables in
`results/t13/` and `results/t28/`. T13 is the short label of the coordinate versus direction experiment
and T28 that of the experiment on the units that write and erase the register state. The scripts need
no GPU and no model weights. Every figure shows one model, so each experiment gives one FLUX.1-dev
version and one PixArt-Sigma version of every figure.

```bash
python scripts/t13_t28_figures/make_figures.py                  # all 38 figures into figures/
python scripts/t13_t28_figures/make_figures.py --only t28       # one experiment
python scripts/t13_t28_figures/make_figures.py --data results --out figures
```

Each figure is written as a PDF with embedded TrueType fonts and as a 300 dpi PNG, named
`<experiment>_<model>_<number>_<name>`. The files carry no creator or date fields, so a rerun produces
the same bytes. The scripts need `matplotlib` and `numpy` only.

## Files

| File | Contents |
|---|---|
| `make_figures.py` | Entry point. Draws every figure of both experiments for both models. |
| `figs_t13.py` | One function per T13 figure. Each function takes the model name. |
| `figs_t28.py` | One function per T28 figure. Each function takes the model name. |
| `figlib.py` | The shared figure style and the axis helpers. |
| `fonts/` | TeX Gyre Termes with TrueType outlines, renamed Termes TT. |
| `otf2ttf.py` | The script that made `fonts/` from the OpenType release of TeX Gyre Termes. |

## Figures

T13 asks which part of the register token the attention sink reads, and how the pre-attention
normalization changes the effect of removing the dominant channel. Its tables come from
`register_interventions/coordinate_vs_direction_*.ipynb`.

| Name | What it shows |
|---|---|
| `removal` | Attention to the edited register at the first block that reads it, after each part of the token is removed. |
| `composition` | What the normalized register is made of after each removal, and the factor by which normalization scales up what is left. |
| `normalization` | Attention against the fraction of the dominant channel that is kept, and each removal with the normalization recomputed or frozen. |
| `surface` | All 64 combinations of how much of the channel and how much of the rest of the token are kept. |
| `attribution` | The register key's logit advantage over ordinary keys at the mean query, split into four terms. |
| `downstream` | Attention to the edited register in the blocks after the edit. |
| `destination` | The token that each head attends to most, one block after the first read. |
| `reach` | Change of the step prediction at the register's own patch and at all other patches. |

T28 finds the units that write and erase the register state. Its tables come from
`register_interventions/register_write_select_erase_*.ipynb`. The first four figures are per-model
versions of the figures in the paper on the units that write and erase the register state.

| Name | What it shows |
|---|---|
| `lifecycle` | Projection on `v*` at every block, and what each block's MLP and attention add along `v*`. |
| `units` | How few neurons (or heads) carry the write and the erasure. The marked point is the 90% set fixed on the discovery prompts. |
| `necessity` | Register state left when the writers or erasers are silenced, and the state across blocks. |
| `controls` | Every silencing arm and every control. |
| `reads` | Writer response to the eight mixtures of register parts and ordinary parts. |
| `dose` | Writer response when the dominant channel of an ordinary token is raised. |
| `transplants` | Parts of the state put into ordinary tokens or taken out of future registers. |
| `predictability` | How early the future registers can be told apart from other tokens. |
| `exchange` | Where the register appears after image patches are swapped. |
| `feedback` | MLP write as a function of how much `v*` the token already carries. |
| `sinks` | The sink of each attention head while the register exists and after it is erased. |

Validation results are kept as tables only. The T13 replay check is in
`results/t13/*/full__B_primary_replay_check.csv` and the T28 check of predicted against measured effects
is in `results/t28/checks_t28.json`.

## Fonts

The figures use TeX Gyre Termes, the Times face of the paper body, with STIX for mathematics. TeX Gyre
Termes is distributed under the GUST Font License. The copies in `fonts/` are converted to TrueType
outlines and renamed Termes TT, as the license asks of modified versions. To make them again from the
OpenType release:

```bash
python otf2ttf.py texgyretermes-regular.otf fonts/termes-tt-regular.ttf "Termes TT"
```

Converting the fonts needs `fonttools`.
