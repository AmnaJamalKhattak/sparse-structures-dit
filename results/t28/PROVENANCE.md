# Result tables for the units that write and erase the register state (T28)

All tables come from the two T28 notebooks in `register_interventions/`
(`register_write_select_erase_flux.ipynb` and `register_write_select_erase_pixart_sigma.ipynb`) run with
`RUN_MODE = "full"`. The prompts are set F of the paper with the seeds `(0, 42, 777, 1234, 3407)`. Every
choice of the experiment is fixed on 40 discovery generations (prompts F0 to F7): the direction `v*` and
the layer windows as well as the neuron and head sets. Every value in these tables comes from the other
60 generations (prompts F8 to F19), which play no part in any of those choices. Measurements are taken at
denoising step 21 of 28 in FLUX.1-dev and step 15 of 20 in PixArt-Sigma. Values are rounded to six
significant digits.

Software: diffusers 0.42.1 with torch 2.14.1 and transformers 5.22.1. FLUX.1-dev ran on an 80 GB A100
and PixArt-Sigma on a 40 GB A100.

The tables are the inputs of the T28 half of `scripts/t13_t28_figures/make_figures.py`. In the file
names below `<model>` stands for `flux` or `pixart`. Every file exists once in `flux/` and once in
`pixart_sigma/`. Files named `<model>_F<n>_<name>.csv` are the plotted numbers that the notebook writes
next to its own figures in `<model folder>/t28_v1/full/figures/`. The two files without a model prefix
come from `<model folder>/t28_v1/full/analysis/`.

| File | What it is | Read by |
|---|---|---|
| `<model>_F1_lifecycle.csv` | Projection on `v*` of the registers and of ordinary tokens at the output of every block, and what each block's MLP and self-attention add along `v*` (PixArt-Sigma also has cross-attention). | `lifecycle`, `necessity` |
| `<model>_F2_neuron_curves.csv` | Cumulative share of the register-specific MLP write along `v*` carried by the first k neurons when they are added strongest first or in random order. Rows `W` are the primary writer and rows `E` the primary erasing MLP. | `units` |
| `neuron_sets.csv` | One row per writing (`W`) or erasing (`E`) MLP. The columns `k50` and `k90` give the size of the neuron sets that carry 50% and 90% of the write on the discovery generations. The other columns give their coverage on the held-out generations and the coverage of random and matched control sets. | `units` |
| `<model>_F11_heads.csv` | Register-specific write along `v*` of every attention head at the primary writer and the primary eraser. | `units` |
| `<model>_F3_arm_dots.csv` | Register state left after each silencing arm and each control, relative to the unmodified pass of the same generation (median with a prompt-clustered 95% interval). | `necessity`, `controls` |
| `<model>_F9_persistence.csv` | Projection of the registers on `v*` from the peak block on. The columns hold the unmodified run and the runs with the eraser units or random units silenced. | `necessity` |
| `writer_reads_hybrids.csv` | Write of the primary writer MLP on tokens assembled from register parts and ordinary parts (all eight mixtures of the three parts of the token). | `reads` |
| `<model>_F7_dose.csv` | Writer response when the dominant channel of an ordinary token is set to multiples of a register's value. | `dose` |
| `<model>_F4_selection_dots.csv` | Transplants one block before the writer: parts of a register state put into ordinary tokens or taken out of future registers. | `transplants` |
| `<model>_F6_predictability.csv` | How well three token properties, read before the writer, predict which tokens become registers (AUC at each depth before the writer). | `predictability` |
| `<model>_F10_swap.csv` | Where the register appears after the image patches under a register and under an ordinary token are exchanged. | `exchange` |
| `<model>_F8a_transfer.csv` | MLP write as a function of the projection on `v*` that the token already carries, at three blocks. | `feedback` |
| `<model>_F8b_level.csv` | The projection level that each block maintains. Most blocks have no value, so this table is not drawn. | none |
| `<model>_F5_sinks.csv` | The sink of each attention head grouped by the kind of token it is, while the register exists and after it is erased. | `sinks` |
| `checks_t28.json` (one file for both models) | Validation gate 4: predicted against measured direct effect of the neuron arms. | none (a check, not a result) |

In the PixArt-Sigma table `pixart_F2_neuron_curves.csv`, the rows `E` (the MLP of block 18) are shares of
a net erasure that is close to zero, so they exceed 100%. PixArt-Sigma erases the state with the
attention heads of block 21, and the `units` figure shows those heads instead of this curve.

## Numbers quoted in the paper

The appendix on the units that write and erase the register state reports these values. The arms are rows
of `<model>_F3_arm_dots.csv` (column `ratio`), and the set sizes are rows of `neuron_sets.csv`.

| Statement | Source | FLUX.1-dev | PixArt-Sigma |
|---|---|---|---|
| Writer neurons silenced (90% set) | arm `W_top90` | 0.13x | 0.063x |
| Writer neurons silenced (50% set) | arm `W_top50` | 0.51x | 0.16x |
| Entire MLP write along `v*` removed | arm `W_mlp_v` | 0.034x | 0.010x |
| Entire attention write along `v*` removed | arm `W_attn_v` | 0.61x | 0.99x |
| Eraser units silenced (90% set) | arm `E_units90` | 5.1x | 14x |
| Eraser neurons only | arm `E_top90` | 5.0x | 0.98x |
| Eraser heads only | arm `E_heads90` | 1.1x | 14x |
| Neurons that carry 90% of the write in the primary writer | `neuron_sets.csv`, row `W`, column `k90` | 205 of 12,288 (block 18) | 97 of 4,608 (block 16) |
| Neurons that carry 90% of the erasure in each erasing MLP | `neuron_sets.csv`, rows `E`, column `k90` | 609 to 1,899 | not applicable |
