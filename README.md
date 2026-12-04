# Robust Bacterial Identification from Raman Spectra on Cheaper Instruments

**Training matters more than architecture.**

Deep networks can identify bacteria from a single Raman spectrum in seconds, but published models are trained and tested on spectra from one high-quality instrument. Cheaper, faster or portable instruments add noise, blur the peaks, shift the spectrum sideways and record fewer points. This repository tests how much accuracy survives these problems, and where robustness comes from.

We compare two networks of the same size (about 1.35 M parameters):

- **Baseline ResNet**: the published Bacteria-ID network (Ho et al., 2019).
- **RamanConformer**: our network. It combines multi-scale convolutions with self-attention and attention pooling.

Each network is trained two ways: on clean spectra only, and with **degradation-aware training** (spectra randomly degraded during fine-tuning). Every model gets the same data, training budget, tuning effort and test conditions, and runs with three seeds.

## Results

Accuracy (%) on 3,000 test spectra, 30 isolates, mean of 3 seeds:

| Model | Training | Clean | Seen levels (12) | Unseen levels (4) |
|---|---|---|---|---|
| Baseline ResNet | clean | 84.8 | 61.0 | 36.0 |
| Baseline ResNet | degradation-aware | 82.4 | **78.7** | 60.8 |
| RamanConformer | clean | 82.7 | 53.7 | 32.2 |
| RamanConformer | degradation-aware | 81.2 | 77.0 | **65.0** |

- **Training matters more than architecture.** Degradation-aware training adds 18–33 percentage points on degraded spectra for both networks. It costs 1.4–2.4 points on clean spectra.
- **The architecture buys a trade-off, not a free gain.** After equal training, RamanConformer is 1.6 points worse at seen levels and 4.2 points better at unseen levels. The whole gain comes from calibration shift; under noise, blur and coarse sampling it is 2–10 points worse.
- **One component explains both effects.** Ablations show that attention pooling gives shift tolerance and also causes the weakness on the other three problems.
- **Fair tuning changes the conclusion.** With the baseline's original optimizer recipe, RamanConformer looked better. With both networks tuned the same way, it did not.
- **Reproduction:** we reproduce Ho et al. (2019) within its reported spread: 83.0% vs 82.2% on 30 isolates.

## Data

The [Bacteria-ID dataset](https://github.com/csho33/bacteria-ID) (Ho et al., 2019) has 30 bacterial and yeast isolates. Each spectrum has 1,000 points over 382–1792 cm⁻¹.

| Set | Spectra | Exposure | Use |
|---|---|---|---|
| Reference | 60,000 | 1 s | Pre-training |
| Fine-tune | 3,000 | 2 s | Fine-tuning (90% train, 10% validation) |
| Test | 3,000 | 2 s | Final evaluation only |

The notebooks download the data automatically.

## Degradations and test conditions

Four simulated acquisition problems, defined in `degradations.py`:

| Problem | What it models | Seen levels (inside training range) | Unseen level (test only) |
|---|---|---|---|
| Noise | shorter exposure | 0.5, 1, 2 × native noise | 3 |
| Broadening | lower spectral resolution | 4, 8, 12 cm⁻¹ | 18 |
| Shift | calibration drift | 2, 5, 10 cm⁻¹ | 15 |
| Coarse sampling | fewer detector pixels | 2.8, 5.6, 11.3 cm⁻¹ spacing | 16.9 |

- **Degradation-aware training:** each fine-tuning spectrum stays clean with probability 0.5. Otherwise it gets one random problem at a random strength inside the training range, newly drawn every epoch.
- **Seen levels** lie inside the training range. **Unseen levels** are stronger than anything used in training. All test spectra are new in every condition.
- **Standard test suite:** clean, 12 seen and 4 unseen conditions, all with a fixed random seed so every model sees identical degraded spectra.
- **Extended test suite (`scenarios.py`):** 142 conditions, made of finer severity grids, whole-point shifts, signal-dependent (Poisson) noise and five device scenarios (fast acquisition, calibrated and uncalibrated handheld, low-cost device, beyond specification).
- **Statistics:** differences are reported with paired bootstrap 95% confidence intervals.

## Training

| Step | Data | Settings |
|---|---|---|
| 1. Pre-train | Reference set | 20 epochs, best validation epoch kept |
| 2. Clean fine-tune | Fine-tune set | up to 30 epochs, early stopping (patience 5) → **clean-trained model** |
| 3. Degradation-aware fine-tune | Fine-tune set, randomly degraded | 10 epochs, Adam, learning rate 1e-4, batch 64 → **degradation-aware model** |

Steps 1–2 are run with two optimizer recipes for every architecture:
- `adam`: Adam with betas (0.5, 0.999), as in the Bacteria-ID code.
- `adamw`: AdamW with weight decay 0.05, warm-up plus cosine decay, and label smoothing 0.1.

Each architecture keeps the recipe with the higher clean validation accuracy (never test accuracy). AdamW was selected for both.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/00_paper_reproduction.ipynb` | Reproduction of Ho et al. (2019) with the paper's evaluation protocol. |
| `notebooks/01_baseline_resnet.ipynb` | Baseline ResNet: the released checkpoint, plus the baseline trained from scratch (seeds 0–2), extended tests, single-problem and leave-one-problem-out training. |
| `notebooks/02_first_proposed_model.ipynb` | An earlier proposed model (negative result; optional). |
| `notebooks/03_ramanconformer.ipynb` | RamanConformer: training, extended tests, single-problem training, attention-pooling maps. |
| `notebooks/04_analysis.ipynb` | All statistics, tables and figures, computed from `results/` (CPU only). |
| `notebooks/05_ramanconformer_ablations.ipynb` | Ablations: no self-attention, single-scale stem, position-specific head instead of attention pooling. |
| `degradations.py` | The four degradations, the 17 standard test conditions and the degradation-aware training dataset. |
| `scenarios.py` | Extended test suite (frozen, version `v1-2026-11-25`). |
| `raman_models.py` | All architectures: `build('baseline' / 'first_proposed' / 'ramanconformer' / 'rc_no_attention' / 'rc_single_scale' / 'rc_flatten_head')`. |
| `raman_common.py` | Shared pipeline: data, fixed splits, training recipes, evaluation, export. |
| `raman_analysis.py` | Paired bootstrap, severity curves, scenarios, voting, error analysis, attention analysis. |
| `tools/build_notebooks.py` | Regenerates notebooks 01–05. **Run it after changing any of the code files above**: each training notebook carries an embedded copy of them. |
| `tools/run_analysis.py` | Runs notebook 04 without Jupyter. |
| `results/<model>_<recipe>/` | Per-run results: accuracy per condition and seed, training histories, predictions for every test spectrum. |
| `results/analysis/` | Final tables and figures from notebook 04. |
| `results/legacy/` | Results of an earlier version of the pipeline, kept for reference. |
| `archive/` | Notebooks that produced the legacy results (not maintained). |
| `presentation/` | Slide deck summarising the project. |

The previous state of the repository is kept on the `old-main` branch.

## How to reproduce

The training notebooks are **self-contained**: each embeds the project code, downloads the data and trains everything itself.

### On Kaggle (recommended)

1. **Create → New Notebook → File → Import Notebook**, then upload a notebook from `notebooks/`.
2. **Session options**: accelerator **GPU T4 ×2** (not P100), **Internet on**. Both need a phone-verified account.
3. In the **Settings** cell, set `RECIPE` as listed in the runs table below. Leave everything else.
4. **Save Version → Save & Run All (Commit)**. You can close the browser while it runs.
5. When it finishes, open the version, go to **Output** and download the `…_results.zip`.

### On Colab

1. **File → Upload notebook**, then **Runtime → Change runtime type → T4 GPU**.
2. **Runtime → Run all** and allow Google Drive access. If the session disconnects, run all again: finished stages are skipped.
3. Download the `…_results.zip` from `MyDrive/IDL32/<run name>/`.

### Runs

The runs are independent and can run in parallel.

| # | Notebook | `RECIPE` | Output | Time on a T4 (estimate) |
|---|---|---|---|---|
| 1 | `01_baseline_resnet` | `adam` (default) | `baseline_adam_results.zip` | 2–4 h |
| 2 | `03_ramanconformer` | `adamw` (default) | `ramanconformer_adamw_results.zip` | 2.5–3.5 h |
| 3 | `01_baseline_resnet` | `adamw` | `baseline_adamw_results.zip` | 2–4 h |
| 4 | `03_ramanconformer` | `adam` | `ramanconformer_adam_results.zip` | 2.5–3.5 h |
| 5 | `05_ramanconformer_ablations` | – | `ablations_results.zip` | 5–6 h |
| 6 | `00_paper_reproduction` | – | `paper_reproduction_results.zip` | 2–3 h |
| optional | `02_first_proposed_model` | – | `first_proposed_adam_results.zip` | 2.5 h |

### Analysis

The results of all runs are already committed in `results/`, so the analysis can be run without retraining. They were produced with embedded code id `e80a08951d17` (the "Final project version" commit). Later commits changed only comments and notebook text, so the id printed by today's notebooks is different. To use new runs, unzip each results zip at the root of the repository: it creates `results/<run name>/`.

Then:

```
pip install numpy pandas scipy scikit-learn matplotlib torch
python tools/run_analysis.py
```

Or open `notebooks/04_analysis.ipynb` in Jupyter or VS Code. Tables and figures are written to `results/analysis/`.

## Reference

Ho, C.-S., Jean, N., Hogan, C. A., et al. *Rapid identification of pathogenic bacteria using Raman spectroscopy and deep learning.* Nature Communications 10, 4927 (2019).

## Authors

Simeon Hatangimana., Ishimwe Karekezi Guy Gael, Robert Uwitonze, Jean Gabriel Mpuhwezimana
