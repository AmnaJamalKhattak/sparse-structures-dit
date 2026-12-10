# Channel recurrence and register interventions

This folder holds ten self-contained Colab notebooks: a FLUX.1-dev version and a PixArt-Sigma version of
each of five experiments. None of them imports a package from this repository. Each notebook installs its
own dependencies and writes its results to one Google Drive folder per model. The folder is
`MyDrive/flux_ma_channels` for FLUX.1-dev and `MyDrive/pixart_ma_channels` for PixArt-Sigma.

## Notebooks

| Experiment | Notebooks | What it runs |
|---|---|---|
| Channel recurrence | `channel_recurrence_flux.ipynb`<br>`channel_recurrence_pixart_sigma.ipynb` | Ranks the channels of the image hidden state by magnitude in each of 100 scenarios (20 prompts with 5 seeds each) at one block and denoising step. The block and step are chosen by fixed rules on a five-scenario pilot. The notebook then measures how often the same top channels recur across scenarios. |
| Register dissolution | `register_dissolution_flux.ipynb`<br>`register_dissolution_pixart_sigma.ipynb` | Paired interventions that test what ends the high-norm register state at the end of its band. Some conditions suppress or amplify the channel that catches up with the dominant one. Others project the register back onto its direction `v*`. Matched controls accompany every condition. |
| Restoration and mediation | `restoration_mediation_flux.ipynb`<br>`restoration_mediation_pixart_sigma.ipynb` | Lesion and rescue experiments on the register token at one block and step. After a lesion, one candidate mediator is restored to its clean value and the attention sink is measured. The candidate mediators are the projection on `v*` and the register key. The dominant channel is the third candidate. |
| Coordinate versus direction | `coordinate_vs_direction_flux.ipynb`<br>`coordinate_vs_direction_pixart_sigma.ipynb` | Asks which part of the register token carries the attention sink. The notebook splits the token along `v*` into the dominant coordinate and the remainder of `v*`. The content orthogonal to `v*` forms a third part. Each part is removed or scaled alone. Every removal is repeated with the pre-attention normalization frozen, which separates the direct contribution of the dominant channel from the gain change that normalization adds. |
| Register writers and erasers | `register_write_select_erase_flux.ipynb`<br>`register_write_select_erase_pixart_sigma.ipynb` | Finds the MLP neurons and attention heads that write the register state and those that erase it, and silences them against random and matched controls. Transplants and patch exchanges test which tokens become registers. |

## Order

The first three experiments share their model's Drive folder and build on each other.

1. Run the channel recurrence notebook first. It writes the prompt list and the pilot decision. It also
   writes the prompt-embedding cache and the full tensors used to fit `v*`.
2. The register dissolution notebook reads those files and freezes its own decision and `v*`.
3. The restoration notebook reads the channel recurrence outputs. If the frozen decision and `v*` of the
   dissolution notebook are present it reuses them, and otherwise it refits `v*` with the same definition.

The other two experiments run on their own.

- The coordinate versus direction notebooks read two optional files when they are present in the model
  folder. The prompt list `meta/prompts.json` comes from the channel recurrence notebook, and the
  direction `meta/vstar_q8.npz` comes from the restoration notebook. Without them the notebooks use
  their built-in prompts and fit `v*` from their own clean passes. The runs reported in the paper had
  both files in place.
- The writer and eraser notebooks need no earlier output. Their prompts are set F of the paper, written
  into the notebook.

Every notebook stops with a message if a file it needs is missing. Each opens with a "How to run" cell
that lists its inputs and outputs along with its settings.

## Running the coordinate notebooks and the writer and eraser notebooks

These four notebooks are meant for **Runtime > Run all**. Every stage is resumable, so after a disconnect the
notebook is run again from the top and finished work is skipped. A cell that is run out of order stops
with a message that says so. That message is a check of the run order and not an error of the
experiment.

Each notebook has a mode that runs every cell on a small stand-in model built from the real diffusers
classes. The stand-in carries a planted mechanism that the notebook must recover. This mode needs no
download and no Drive, and a CPU is enough.

| Step | Coordinate versus direction (first code cell) | Register writers and erasers (cell 2) |
|---|---|---|
| 1. Check on a stand-in model | `DRY_RUN = True`. Takes about a minute and must end with `ALL GATES PASSED`. | `RUN_MODE = "selftest"`. Takes a few minutes. |
| 2. Pilot on the real model | `DRY_RUN = False` and `SCOPE = "pilot"` (5 prompts, 1 seed) | `RUN_MODE = "pilot"` (2 discovery and 2 test prompts, 1 seed) |
| 3. Run reported in the paper | `SCOPE = "full"` (20 prompts with 5 seeds each) | `RUN_MODE = "full"` (8 discovery and 12 test prompts with 5 seeds each) |

The coordinate notebooks also have `SCOPE = "confirm"`, which repeats the analysis on held-out prompts
with the direction and the arms frozen from the full run. They write everything to
`<model folder>/t13_v1/`. The writer and eraser notebooks write to `<model folder>/t28_v1/<RUN_MODE>/`.
Their `pilot` and `full` runs stop when Drive is not mounted, so that no result is left on the local
disk of the runtime.

The tables behind the paper's numbers are copied to `results/t13/` and `results/t28/` at the root of
this repository. Their `PROVENANCE.md` files say which run output each table comes from and which
entries the paper quotes. `scripts/t13_t28_figures/` redraws the figures from those tables without a GPU.

## Requirements

- A Colab GPU runtime. An A100 is recommended and is needed for the bf16 FLUX.1-dev path. A writer and
  eraser notebook stops when the GPU has less than 38 GiB for FLUX.1-dev or less than 12 GiB for
  PixArt-Sigma.
- For FLUX.1-dev, access to the gated model on Hugging Face and a read token stored as the Colab secret
  `HF_TOKEN`. PixArt-Sigma is not gated.
- The coordinate notebooks and the writer and eraser notebooks keep an installed diffusers from version
  0.39 on and install 0.39.0 otherwise. They were tested with versions 0.39 to 0.43. The runs in the
  paper used diffusers 0.42.1 with torch 2.14.1 and transformers 5.22.1.

Approximate cost of a full run on an A100:

| Experiment | FLUX.1-dev | PixArt-Sigma |
|---|---|---|
| Channel recurrence (pilot and main run) | about 1.5 to 2 hours, 4.5 GiB | under 1 hour, 1.5 GiB |
| Register dissolution (8 conditions, 100 scenarios) | about 5 hours, 10 to 25 GiB | about 1 hour |
| Restoration (12 conditions, 100 scenarios) | about 3 hours, 9 to 20 GiB | about 1 hour, 5 GiB |
| Coordinate versus direction (100 scenarios) | about 1 hour | about 15 minutes |
| Register writers and erasers (100 generations) | about 1.5 hours | about 30 minutes |

All runs can be resumed. After a disconnect, run the notebook again from the top and finished work is
skipped.
