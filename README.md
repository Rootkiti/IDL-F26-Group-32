# IDL-F26-Group-32

Testing whether deep learning models can still identify bacteria from Raman spectra when instrument quality degrades. We compare the published Bacteria-ID ResNet (Ho et al., 2019) with our RamanConformer, each trained on clean data or with degradation-aware augmentation, under four simulated acquisition degradations (noise, broadening, calibration shift, coarse sampling), finer severity grids, signal-dependent noise and five real-life acquisition scenarios.

## Repository layout

| Path | What it is |
|---|---|
| `notebooks/00_paper_reproduction.ipynb` | Reproduces Ho et al. (2019) with the paper's evaluation protocol (5 fine-tuning splits, 5-fold clinical cross-validation). |
| `notebooks/01_baseline_resnet.ipynb` | Baseline ResNet: the released checkpoint (Experiments 1–2) and the **matched** baseline trained from scratch with seeds 0–2 (Experiments 8–9), extended tests, single-family and leave-one-family-out training. |
| `notebooks/02_first_proposed_model.ipynb` | Our first proposed model (Experiments 3–5). Negative result; re-running is optional. |
| `notebooks/03_ramanconformer.ipynb` | RamanConformer (Experiments 6–7), extended tests, family training, attention-pooling maps. |
| `notebooks/05_ramanconformer_ablations.ipynb` | RamanConformer ablations A1′ (no attention), A2′ (single-scale stem), A3′ (flattened head). |
| `notebooks/04_analysis.ipynb` | Every analysis for the report, from `results/` (CPU, runs inside the repo). |
| `degradations.py` | The four degradations and the 17 standard test conditions (unchanged since Experiment 1). |
| `scenarios.py` | Extended test suite (frozen, version `v1-2026-11-25`): severity grids, whole-point shifts, Poisson noise, real-life scenarios. |
| `raman_models.py` | All architectures: `build('baseline' / 'first_proposed' / 'ramanconformer' / 'rc_no_attention' / 'rc_single_scale' / 'rc_flatten_head')`. |
| `raman_common.py` | Shared pipeline of the training notebooks: data, fixed splits, training recipes, evaluation, export. |
| `raman_analysis.py` | Statistics and analyses used by notebook 04 (paired bootstrap, curves, scenarios, voting, error analysis, attention). |
| `tools/build_notebooks.py` | Regenerates notebooks 01–05. **Run it after any change to the four code files above**: the training notebooks carry an embedded copy of them. |
| `tools/run_analysis.py` | Runs notebook 04 without Jupyter. |
| `results/<model>_<recipe>/` | Results of each training run. `results/analysis/`: tables and figures of notebook 04. |
| `results/legacy/` | Results from before the correction (October–November 2026). |
| `docs/` | Proposal and RamanConformer architecture description. |
| `archive/` | The notebooks that produced the legacy results. Not maintained. |

### Design

| | Clean training | Degradation-aware training |
|---|---|---|
| Baseline ResNet, released checkpoint (reference) | Experiment 1 | Experiment 2 |
| **Baseline ResNet, matched (3 seeds)** | **Experiment 8** | **Experiment 9** |
| First proposed model (3 seeds) | Experiment 4 (trained in 3) | Experiment 5 |
| **RamanConformer (3 seeds)** | **Experiment 6** | **Experiment 7** |

Every model uses the same fixed splits (seed 42), seeds 0–2, budget (20 pre-training + at most 30 fine-tuning epochs, batch 64), degradation-aware recipe and test conditions. Two training recipes exist: `adam` (the proposal's shared recipe) and `adamw` (RamanConformer's recipe). Each architecture is trained with both; the analysis picks each architecture's recipe by validation accuracy, so both get the same tuning effort.

## How to run

The training notebooks are **self-contained**: each carries its own copy of the project code, downloads the data and trains everything itself. No GitHub access, token or other notebook's output is needed.

### On Kaggle (recommended)

1. Kaggle → **Create → New Notebook** → **File → Import Notebook** → upload the `.ipynb` from `notebooks/`.
2. Right-hand panel → **Session options**: Accelerator **GPU T4 ×2** (not P100), **Internet on**. (A phone-verified Kaggle account is needed for both.)
3. In the **Settings** cell, set `RECIPE` if the run list says so. Leave everything else.
4. **Save Version → Save & Run All (Commit)**. You can close the browser.
5. When the version has finished: open it → **Output** → download the `…_results.zip`.

### On Colab

1. **File → Upload notebook**; **Runtime → Change runtime type → T4 GPU**.
2. **Runtime → Run all**; allow Google Drive access. If the session disconnects, run all again: finished stages are skipped.
3. Download the `…_results.zip` from `MyDrive/IDL32/<run name>/`.

### Runs

The runs are independent and can run at the same time.

| # | Notebook | `RECIPE` | Zip | Time on a T4 (estimate) |
|---|---|---|---|---|
| 1 | `01_baseline_resnet` | `adam` (default) | `baseline_adam_results.zip` | 2–4 h |
| 2 | `03_ramanconformer` | `adamw` (default) | `ramanconformer_adamw_results.zip` | 2.5–3.5 h |
| 3 | `01_baseline_resnet` | change to `adamw` | `baseline_adamw_results.zip` | 2–4 h |
| 4 | `03_ramanconformer` | change to `adam` | `ramanconformer_adam_results.zip` | 2.5–3.5 h |
| 5 | `05_ramanconformer_ablations` | – | `ablations_results.zip` | 5–6 h |
| 6 | `00_paper_reproduction` | – | `paper_reproduction_results.zip` | 2–3 h |
| optional | `02_first_proposed_model` | – | `first_proposed_adam_results.zip` | 2.5 h |

### After the runs

Put each zip in the repo folder. Unzipped at the root of the repo, it creates `results/<run name>/`. Then run the analysis inside the repo:

```
python tools/run_analysis.py
```

or open `notebooks/04_analysis.ipynb` in VS Code / Jupyter. Tables and figures go to `results/analysis/`.
