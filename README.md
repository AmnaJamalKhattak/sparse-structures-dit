# Sparse structures in diffusion transformers

This repository holds the code for measuring and intervening on sparse structures in the image stream of
diffusion transformers. It studies three structures.

- **High-norm tokens.** An image token whose residual-stream norm is much larger than the typical norm of
  its layer.
- **Massive-activation channels.** A single hidden coordinate whose absolute value is unusually large
  across tokens.
- **Attention sinks.** An image token that receives far more incoming attention than a uniform share
  would predict.

The experiments use two FLUX.1 checkpoints (dev and schnell) and PixArt-Sigma. The notebooks measure where
the three structures coincide and fit the shared direction `v*` that the high-norm tokens carry. They then
change the norm and the direction of these tokens separately to find which of the two does the causal
work. Further experiments move the register state to other depths and identify the units that write and
erase it.

## Repository layout

The repository has three parts that run independently. Each has its own dependencies.

| Path | Contents | Own README |
|---|---|---|
| `ditsinks/` | The Python package that the notebooks in `notebooks/` share (see below). | no |
| `notebooks/` | Colab notebooks of the main study, one per experiment. | no |
| `register_interventions/` | Ten standalone Colab notebooks for five register experiments. They do not import `ditsinks`. | yes |
| `channel_studies/` | A separate part with its own install and tests. It holds further studies of the channels and the text stream, and it reproduces a channel-mask localization baseline. | yes |
| `scripts/` | Figures and analyses that run from saved results without a GPU, plus one standalone capture script. | no |
| `results/` | The result tables that the scripts read. Each folder has a `PROVENANCE.md`. | no |
| `docs/` | Design notes for the retiming experiment and the direction versus magnitude experiment. | no |
| `tests/` | CPU tests of the `ditsinks` package. They need no model weights. | no |

## Models

| Model | Checkpoint | License (from the model card) |
|---|---|---|
| FLUX.1-dev | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | FLUX.1 [dev] Non-Commercial License |
| FLUX.1-schnell | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | Apache 2.0 |
| PixArt-Sigma | [PixArt-alpha/PixArt-Sigma-XL-2-1024-MS](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS) | CreativeML Open RAIL++-M |

FLUX.1-dev is a gated model, so its notebooks need a Hugging Face read token. The notebooks in
`register_interventions/` read it from the Colab secret `HF_TOKEN`. The notebooks in `notebooks/` that
start with a repository setup cell read it from the Colab secret `hf-token`.

## Install and tests

```bash
pip install -r requirements.txt
pytest
```

`pytest` from the repository root runs only `tests/`, as set in `pytest.ini`. The suite needs no GPU and
no downloaded weights. It runs against synthetic data and takes a few minutes on a CPU. The channel
studies have their own install and test commands, which run from `channel_studies/`.

Running a notebook needs a GPU. A Colab A100 handles every notebook in this repository. An L4 or T4 is
enough for FLUX.1-schnell or PixArt-Sigma at 512 px. It is also enough for the `tiny-flux1` synthetic
checkpoint used in dry runs. The first cells of each notebook install the package versions it needs,
which can differ from `requirements.txt`. The diffusers version matters most.

| Notebook | diffusers |
|---|---|
| `causal_mechanism`<br>`direction_vs_magnitude`<br>`register_retiming`<br>`paper_figures`<br>`register_measurements`<br>`register_lifecycle_across_steps` | `>=0.36` |
| `highnorm_sinks_massive_channels` | `==0.40.0` |
| `highnorm_tokens_vs_attention_sinks_flux`<br>`sparse_structures_repro` | `==0.35.1` |
| `coordinate_vs_direction` and `register_write_select_erase` in `register_interventions/` | `>=0.39` (the paper's runs used 0.42.1) |

## The `ditsinks` package

Every notebook in `notebooks/` uses the `ditsinks` package for its hooks and analyses. Each notebook is
meant to run in Colab on a GPU. Copy this repository to `/content/ditsinks-code` for the notebooks that
set `CLONE_DIR`, or open the notebook from the repository root. The setup cell then installs the
dependencies of that notebook. Results are written to Google Drive, so a later session can pick up where
an earlier one left off.

The package is organized around stages that most notebooks share.

- **Capture.** Forward hooks record the residual norm of every token and the peak activation of every
  channel at chosen blocks and denoising steps. They can also record image-to-image attention.
- **Discovery.** From a capture, this stage finds the register tokens and fits the shared direction `v*`
  that they carry. It also picks the dominant channel and the range of layers that holds the register
  state. The result is saved as a frozen artifact, so later causal experiments compare against the same
  reference.
- **Interventions.** Edits are applied at a hook at every denoising step. Examples are rescaling a token
  to the median norm and rotating it in the plane of `v*`. Every intervention runs alongside matched
  controls (a random token and the next-highest-norm token), so an effect can be attributed to the
  register tokens specifically.
- **Metrics and statistics.** These turn captured or intervened runs into tidy tables with
  prompt-clustered confidence intervals.
- **Figures.** These draw the plots from those tables.

## Notebooks of the main study

| Notebook | What it runs | Models | GPU | Writes |
|---|---|---|---|---|
| `highnorm_tokens_vs_attention_sinks_flux.ipynb` | Captures attention and residual norms per block and head, and measures whether the highest-norm image tokens are also the attention sinks. Two interventions on the register tokens follow (a seed clamp and a direction ablation). A channel-identity pass then fits `v*` from the captured register vectors. | FLUX.1-schnell<br>FLUX.1-dev | yes | head-level and token-level CSV tables<br>stage and transition CSV tables<br>spatial and attention figures<br>`vstar.pt` |
| `highnorm_sinks_massive_channels.ipynb` | The same analysis carried across model families through adapters. It covers the sink layers and the shape of the sink as well as the shared direction. Overlap and robustness checks come next. A causal ablation suite then clamps the magnitude of the register tokens or replaces their direction, and a transfer test copies a register direction onto an ordinary token. | FLUX.1-dev<br>FLUX.1-schnell<br>FLUX.2-dev<br>FLUX.2-klein<br>PixArt-Sigma at 512 and 1024 px | yes | head-level and token-level CSV tables<br>stage CSV tables<br>`vstar.pt`<br>figures per model |
| `sparse_structures_repro.ipynb` | A reproduction from scratch. It starts with a register census and the core ablation of direction against magnitude. It then tests an angular-drift prediction and the analytic query-key alignment. An MLP neuron search looks for the writer circuit. A census of the text stream with masking of padding sinks follows. Channel ablations and a control law for the register close the notebook. | FLUX.1-schnell<br>FLUX.1-dev<br>PixArt-Sigma-XL-2-1024-MS | yes | an output folder per model with tables and figures |
| `causal_mechanism.ipynb` | Six causal experiments on the register mechanism. Natural registers are removed and the dominant channel is suppressed live. The direction is regenerated and the writer is localized. A sufficiency ladder and a test of what ends the register state complete the set. The notebook needs a frozen discovery artifact and fits one first if none is saved. | FLUX.1<br>PixArt-Sigma | yes | discovery artifacts<br>result tables and figures per experiment |
| `direction_vs_magnitude.ipynb` | Separates norm from alignment with `v*` by construction. One arm scales the alignment at fixed norm and another scales the magnitude at fixed direction. A rescue arm restores one or the other. A true rotation in the plane of `v*` completes the design. The frozen `v*` and layer ranges come from the discovery artifact rather than from a new fit. | FLUX.1-schnell | yes | depth-response and rotation-retention CSV tables<br>figures |
| `register_retiming.ipynb` | Moves the natural register state to other depths of the network, with matched controls. The state is written before its natural formation or after its natural end, and rewritten in place as a reference. It is also removed, or held past the point where it would normally decline. The notebook measures the effect on the generated image and on downstream computation. | FLUX.1-dev<br>FLUX.1-schnell<br>PixArt-Sigma | yes | a protocol file<br>result folders per unit |
| `register_measurements.ipynb` | Five measurements on the register tokens, R1 to R5. R1 edits the register tokens at the input of one block and reads the attention of that same block. Its arms change the raw magnitude of the dominant channel without changing the direction, and the direction without changing that magnitude. R2 reads the three structures at eight denoising steps and at every block. R3 scales the norm of the register once at fixed direction and follows its angle to `v*` through the next blocks. R4 draws a heatmap of tokens against channels at three blocks. R5 removes one structure at a time over four blocks and measures all three on the same register tokens. | FLUX.1-dev<br>PixArt-Sigma at 1024 px | yes | result tables<br>the saved heatmap data<br>one figure per measurement and model |
| `register_lifecycle_across_steps.ipynb` | One unmodified generation per prompt and seed (50 per model), read at every block at nine denoising steps. It measures the query-key geometry of the register keys and the lifecycle of the register state over depth, both with their sample counts. | FLUX.1-dev<br>PixArt-Sigma at 1024 px | yes | a table per step<br>a table per block<br>two figures per model |
| `paper_figures.ipynb` | Part A redraws the retiming grid from the saved outputs of a register-retiming run. Part B builds a teaser figure for one generation: the image and its token maps, with an arrow per token against `v*`. | Part A reads the outputs of the other notebooks.<br>Part B needs FLUX.1-dev or PixArt-Sigma. | Part A: no<br>Part B: yes, once per model | figures and LaTeX caption macros |

Each notebook is self-contained. It names the run outputs it needs, such as a protocol file or a
discovery artifact, rather than assuming that another notebook ran in the same session.

`register_measurements.ipynb` and `register_lifecycle_across_steps.ipynb` run on the held-out prompts of
set H and follow the conventions of `register_retiming.ipynb`.

- They read the frozen discovery artifact of their model from the Drive folder. It holds `v*` and the
  dominant channel. `register_retiming.ipynb` fits and saves one when its `RUN_DISCOVERY` flag is set.
- When the outputs of a retiming run are on Drive they reuse its prompt list and its layer protocol.
  Otherwise they draw set H with the same seeded rule and use the default layers of the model.
- Every GPU loop is off by default. Each one is switched on by its `RUN_...` flag in the settings cell,
  and every loop resumes after a disconnect.
- Outputs go to `register_measurements/<model>/` and `register_measurements/figures/` in the Drive
  folder. Neither notebook keeps an image.

On an A100 with FLUX.1-dev, each measurement of `register_measurements.ipynb` takes between one and three
minutes per prompt and seed. A full run of `register_lifecycle_across_steps.ipynb` takes about 75 minutes
per model.

## Register intervention notebooks

`register_interventions/` holds five experiments, each as a FLUX.1-dev notebook and a PixArt-Sigma
notebook. Its README gives the order of the runs and their cost.

| Experiment | Notebook stem (add `_flux.ipynb` or `_pixart_sigma.ipynb`) | Question | Saved results |
|---|---|---|---|
| Channel recurrence | `channel_recurrence` | Do the same top channels recur across prompts and seeds? | not included |
| Register dissolution | `register_dissolution` | What ends the high-norm register state at the end of its band? | not included |
| Restoration and mediation | `restoration_mediation` | Which candidate mediator restores the attention sink after a lesion of the register token? | not included |
| Coordinate versus direction | `coordinate_vs_direction` | Which part of the register token does the attention sink read? How does the pre-attention normalization change the effect of removing the dominant channel? | `results/t13/` |
| Register writers and erasers | `register_write_select_erase` | Which MLP neurons and attention heads write and erase the register state? How are the register tokens selected? | `results/t28/` |

## Scripts

All scripts write to `figures/` at the repository root unless `--out` says otherwise.

`scripts/make_fig4_direction_at_fixed_norm.py` redraws the figure on alignment with `v*` at fixed norm
from saved results, without a GPU.

```bash
python scripts/make_fig4_direction_at_fixed_norm.py [--data results/q13] [--out figures]
```

It reads the two tables in `results/q13/` and writes `fig_direction_at_fixed_norm.pdf` and `.png`. The
tables are a depth sweep and a rotation run, both from `direction_vs_magnitude.ipynb` on FLUX.1-schnell.

`scripts/t13_t28_figures/make_figures.py` redraws the figures of the coordinate versus direction
experiment and of the writer and eraser experiment from `results/t13/` and `results/t28/`. It draws one
model per figure and needs no GPU. Its README lists the 38 figures.

```bash
python scripts/t13_t28_figures/make_figures.py [--data results] [--out figures] [--only t13|t28]
```

`scripts/highnorm_sink_analysis.py` is a standalone script version of the capture and analysis of
high-norm tokens against attention sinks. It instruments the FLUX transformer blocks and captures residual
norms and image-to-image attention. It writes head-level and token-level CSV tables with diagnostic
figures under `outputs/highnorm_sink_analysis`. It needs a GPU and downloaded FLUX weights. Command-line
arguments set the model and the resolution as well as the prompts and the seeds. `--help` lists them all.

## Result tables

| Folder | Experiment | Produced by | Read by |
|---|---|---|---|
| `results/q13/` | Alignment with `v*` at fixed norm | `notebooks/direction_vs_magnitude.ipynb` on FLUX.1-schnell | `scripts/make_fig4_direction_at_fixed_norm.py` |
| `results/t13/` | Coordinate versus direction | `register_interventions/coordinate_vs_direction_*.ipynb` | `scripts/t13_t28_figures/make_figures.py` |
| `results/t28/` | Register writers and erasers | `register_interventions/register_write_select_erase_*.ipynb` | `scripts/t13_t28_figures/make_figures.py` |

Each folder has a `PROVENANCE.md` that names the run output behind every table. The files in
`results/t13/` and `results/t28/` also point to the entries that the paper quotes. The names `t13` and
`t28` are the short labels of these two experiments, and their notebooks use the same labels for their
output folders on Drive (`t13_v1` and `t28_v1`).

In the paper, the coordinate versus direction tables back the follow-up test with frozen normalization
in the appendix on the sensitivity of attention to register components. The writer and eraser tables
back the section on the lifecycle of the sparse state and the appendix on the units that write and erase
the register state.

## Tests

`tests/` covers the `ditsinks` package against synthetic data, so nothing needs a GPU or a downloaded
checkpoint.

| What is tested | Files |
|---|---|
| Capture hooks and attention patching | `test_capture.py`<br>`test_attention_append.py` |
| The causal engine and its operators | `test_causal_engine.py`<br>`test_causal_ops.py` |
| Causal records and statistics | `test_causal_records.py`<br>`test_causal_stats.py` |
| Discovery of `v*` and of the register layer ranges | `test_discovery.py` |
| The control surface for direction against magnitude, and its geometry | `test_control_surface.py`<br>`test_geometry.py` |
| The retiming lifecycle from end to end | `test_lifecycle.py`<br>`test_lifecycle_delivery_e2e.py`<br>`test_q16_main.py`<br>`test_q16_main_e2e.py` |
| Key and value edits on the register tokens plus the persistence and direction analyses | `test_register_function.py` |
| The register measurements on small models built from the real diffusers blocks | `test_register_measurements.py` |
| Quantization and prompt selection | `test_quantization.py`<br>`test_prompt_sets.py` |
| Every figure-drawing function | `test_causal_figures.py`<br>`test_paper_figures_module.py`<br>`test_q16_figures.py` |
| Metrics, the fit of `v*` and the figure conventions | `test_analysis.py` |
| Run diagnostics and the question runners | `test_diagnostics.py`<br>`test_questions.py`<br>`test_q11.py` |

Run the full suite with `pytest` or `pytest tests`. Run a single file with `pytest tests/test_name.py`.
`test_analysis.py` also checks that every figure follows the shared plotting conventions. Axes must carry
labels and colors must come from a fixed palette that is safe for color-vision deficiency. No legend may
cover data.
