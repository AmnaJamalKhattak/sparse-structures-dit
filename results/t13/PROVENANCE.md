# Result tables for the coordinate versus direction experiment (T13)

All tables come from the two T13 notebooks in `register_interventions/`
(`coordinate_vs_direction_flux.ipynb` and `coordinate_vs_direction_pixart_sigma.ipynb`) run with
`SCOPE = "full"`. Each model contributes 100 generations at 1024 x 1024 (20 prompts with five seeds
each). The edit acts on the register token at the output of block 22 of FLUX.1-dev (denoising step 21
of 28) or block 14 of PixArt-Sigma (step 15 of 20). The first read is the attention of the next block.
Values are rounded to six significant digits.

The runs behind these tables had two optional inputs in place in each model folder on Drive. The prompt
list `meta/prompts.json` came from the channel recurrence notebook, and the direction file
`meta/vstar_q8.npz` came from the restoration notebook. The seeds were the default `SEEDS` of the first
code cell, `(0, 1, 2, 3, 4)`. Software: diffusers 0.42.1 with torch 2.14.1 and transformers 5.22.1, on
an A100.

The tables are the inputs of the T13 half of `scripts/t13_t28_figures/make_figures.py`.

| File | Run output it was taken from | What it is | Read by |
|---|---|---|---|
| `flux/full__A_primary_reconciliation.csv`, `pixart_sigma/full__A_primary_reconciliation.csv` | `<model folder>/t13_v1/analysis/full__A_primary_reconciliation.csv` | First read after each edit, one row per intervention. `retained` is the attention that the edited register receives relative to the same register unmodified. `dlog10` with `ci_lo` and `ci_hi` gives the same effect as a paired log10 difference with a prompt-clustered 95% interval. | `removal` |
| `flux/full__A_primary_normalization.csv`, `pixart_sigma/full__A_primary_normalization.csv` | `<model folder>/t13_v1/analysis/full__A_primary_normalization.csv` | Every removal with the pre-attention normalization recomputed or frozen, as paired log10 differences with verdicts. FLUX.1-dev also has the key normalization recomputed or frozen. The row labels name the removed parts (see below). | `normalization` |
| `flux/full__A_primary_attribution.csv`, `pixart_sigma/full__A_primary_attribution.csv` | `<model folder>/t13_v1/analysis/full__A_primary_attribution.csv` | Logit advantage of the register key over 256 ordinary keys at the mean image query, split exactly into a constant term and one term for each part of the token. | none (`both_models/F5` holds the plotted values) |
| `flux/full__B_primary_replay_check.csv`, `pixart_sigma/full__B_primary_replay_check.csv` | `<model folder>/t13_v1/analysis/full__B_primary_replay_check.csv` | Validation of the method: the key-path replay against the forward pass for every arm, in log10 units. | none (a check, not a result) |
| `both_models/F<n>_<name>__both.csv` (F1 to F7 and F9) | `<model folder>/t13_v1/figures/full/F<n>_<name>__both.csv` | The plotted numbers of the two-model figures, with a `model` column. A T13 notebook writes them when the other model's notebook has already stored its panel, so the second of the two runs produces them. | `composition`, `normalization`, `surface`, `attribution`, `downstream`, `destination`, `reach` |

Row labels of the normalization table:

- `C`: the dominant coordinate (channel 154 in FLUX.1-dev and channel 293 in PixArt-Sigma).
- `R`: the remainder of `v*`, the part of `v*` outside the dominant coordinate.
- `P`: the off-axis content, the part of the token orthogonal to `v*`.
- Combinations such as `CR` remove several parts at once.

## Numbers quoted in the paper

The follow-up test in the appendix on the sensitivity of attention to register components reports
these values. A ratio is 10 to the power of a `dlog10` entry.

| Statement | Table and entry | FLUX.1-dev | PixArt-Sigma |
|---|---|---|---|
| Dominant channel removed, normalization recomputed | `full__A_primary_reconciliation.csv`, arm `del_C`, column `retained` | 0.99x | 21x |
| Dominant channel removed, all normalization frozen | `full__A_primary_normalization.csv`, row `C`, last `dlog10` column | 0.56x | 0.19x |
| Part of `v*` outside the channel removed, normalization recomputed | `full__A_primary_normalization.csv`, row `R`, first `dlog10` column | 0.17x | 0.0096x |
| Part of `v*` outside the channel removed, all normalization frozen | `full__A_primary_normalization.csv`, row `R`, last `dlog10` column | 0.077x | 0.0089x |
