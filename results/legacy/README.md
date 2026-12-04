> **Legacy results (October–November 2026).** These files were produced before the project's correction, by the
> notebooks now in `archive/` (this folder was called `experiments/`). Experiments 1 and 2:
> `archive/experiment1_2_released_baseline.ipynb`; Experiments 3–5: `archive/experiment3_first_proposed_clean.ipynb` and
> `archive/experiment3_4_5_first_proposed.ipynb`. The RamanConformer results (Experiments 6 and 7) were never exported
> to this folder; they are only in the outputs of `archive/experiment6_7_ramanconformer.ipynb`.
> `experiment1_baseline_robustness.csv` is still used: `notebooks/01_baseline_resnet.ipynb` checks that the released
> checkpoint reproduces it exactly. New results go to `results/<model>_<recipe>/`.

# Experiment results

This folder contains the baseline robustness experiments for the IDL project.

## Experiment 1: clean-trained baseline under degradation

The published Bacteria-ID baseline ResNet was loaded from the fine-tuned checkpoint
and evaluated without further training. Test spectra were degraded using four
simulated acquisition changes: noise, broadening, calibration shift, and coarse
sampling.

Clean accuracy: 82.50%.

Main finding: the clean-trained baseline is most sensitive to noise and spectral
shift. Held-out noise drops to 29.33% accuracy and held-out shift drops to
22.03% accuracy.

## Experiment 2: degradation-aware baseline fine-tuning

The same baseline ResNet was fine-tuned on the fine-tuning split with random
degradation augmentation. Each training example was clean with probability 0.5;
otherwise, one degradation family was sampled uniformly at a training-range
severity.

Clean accuracy after degradation-aware fine-tuning: 83.17%.

Main finding: degradation-aware fine-tuning improves robustness across all
families, with the largest gains under spectral shift.

Largest accuracy gains:

- shift_10: +15.70 percentage points
- shift_5: +8.67 percentage points
- shift_15 held-out: +7.13 percentage points
- noise_2.0: +5.33 percentage points
- noise_3.0 held-out: +4.43 percentage points

These results support the project motivation: clean accuracy alone is not enough
to evaluate Raman classifiers under resource-constrained acquisition.

## Experiment 3: proposed architecture trained on clean data

`experiment3_proposed_clean_training.csv` records the three clean-only runs of
the proposed multi-scale residual network with squeeze-and-excitation attention.
The model was pretrained on clean reference spectra and fine-tuned on clean
fine-tuning spectra. Its clean test accuracy was 78.53% +/- 0.87% and its clean
test macro-F1 was 78.33% +/- 0.81% across seeds 0--2.

`experiment1_vs_experiment3_clean_comparison.csv` compares this clean result
with the Experiment 1 baseline checkpoint. The proposed architecture was 3.97
percentage points lower in clean accuracy (78.53% vs. 82.50%). This comparison
is descriptive because Experiment 1 reports one released checkpoint whereas
Experiment 3 reports three independently trained seeds.


## Experiments 4 and 5: proposed architecture under degradation (2×2 completed)

Notebook: `experiment4_proposed_robustness.ipynb` (runs both experiments). Degradations come from `degradations.py`,
which is the Experiment 1 code moved into a shared file unchanged. Run on Kaggle (GPU T4), seeds 0–2.

**Sanity check.** Re-evaluating the released baseline through `degradations.py` reproduces every Experiment 1 number
exactly (largest difference 0.000 points; `experiment4_sanity_experiment1_reproduction.csv`).

**Clean training (Experiment 3 protocol, retrained).** Clean test accuracy is 77.90% ± 0.67% (Experiment 3: 78.53% ± 0.87%).
Parameters: baseline 1,340,878; proposed 1,508,138 (1.12×).

### Experiment 4: clean-trained proposed model on the 17 test conditions

- **Much more robust to calibration shift than the baseline.** Shift 10 cm⁻¹ gives 75.3% (baseline 37.4%), and held-out
  shift 15 cm⁻¹ gives 63.3% (baseline 22.0%). This is consistent with global average pooling, compared with the baseline's
  position-sensitive flattened head.
- **Very fragile to smoothing and noise.** Broadening FWHM 4 gives 48.1% (baseline 81.4%), sampling 2.8 cm⁻¹ gives 55.9%
  (baseline 82.2%), and noise r = 1 gives 50.7% (baseline 74.2%). Results also vary strongly across seeds (std up to 10 points).
- **The shift curve is not monotonic** (2 → 67.3%, 5 → 63.7%, 10 → 75.3%, 15 → 63.3%). Our hypothesis is that shifts are applied by
  linear interpolation, which smooths the spectrum unless the shift is a whole number of points (1 point ≈ 1.41 cm⁻¹). A 10 cm⁻¹
  shift is 7.08 points, which is almost whole and barely smoothed, and it gives the best accuracy. A 5 cm⁻¹ shift is 3.54 points,
  which is the most smoothed, and it gives the lowest. So the clean-trained model seems to rely on fine point-to-point detail
  that any smoothing removes. *To confirm: evaluate on whole-point shifts (no interpolation).*

### Experiment 5: degradation-aware fine-tuning of the proposed model

The recipe is identical to Experiment 2: start from each clean fine-tuned checkpoint, train 10 epochs with Adam (lr 1e-4) at batch size 64,
keep each spectrum clean with probability 0.5, use training-range severities only, keep the final epoch, and use augmentation seed 123 + seed.

| Model, training | Clean | Training-range mean (12) | Held-out mean (4) | Worst condition |
|---|---|---|---|---|
| Baseline, clean (Exp 1) | 82.50 | 72.03 | 50.33 | 22.03 (shift 15) |
| Baseline, degradation-aware (Exp 2) | 83.17 | 75.31 | 53.95 | 29.17 (shift 15) |
| Proposed, clean (Exp 4) | 77.90 ± 0.67 | 48.30 ± 2.94 | 29.63 ± 5.06 | 6.32 (noise 3) |
| Proposed, degradation-aware (Exp 5) | 78.27 ± 0.52 | 71.05 ± 0.66 | 54.85 ± 0.14 | 14.83 (noise 3) |

Accuracy in %. Proposed values are mean ± std over 3 seeds; baseline values come from one released checkpoint.

- **Augmentation matters far more for the proposed model.** Training-range mean goes from 48.3 to 71.1 (+22.8 points) and held-out mean
  from 29.6 to 54.9 (+25.2 points), compared with +3.3 and +3.6 for the baseline. Seed-to-seed variation also collapses (std 2.9 → 0.7).
- **With augmentation, the architectures trade strengths.** The proposed model is far better under shift (shift 15: 72.9% vs 29.2%) and
  slightly better on the held-out mean (54.9 vs 54.0). The baseline is better under noise (noise 2: 53.4% vs 33.8%) and about 5 points
  better under broadening and sampling, which roughly matches its clean-accuracy lead.
- **Against the proposal's success criterion** (smaller loss under degradation without a substantial clean penalty), the result is mixed.
  The drop from clean to held-out is smaller for the proposed model (23.4 vs 29.2 points), but it starts 4.9 points lower on clean data.

**Caveats.** The baseline numbers come from the authors' single checkpoint trained with their own protocol, so the architecture comparison
is not yet matched (training settings and number of seeds differ). Retraining the baseline under the same protocol with 3 seeds is the
next step. Experiment 2's validation split was seen by the released checkpoint, which does not affect it here because the final epoch is used.

Files: `experiment4_*.csv`, `experiment5_*.csv`, `two_by_two_comparison.csv`, `two_by_two_robustness_summary.csv`,
`parameter_counts.csv`, and `figures/two_by_two_severity_curves.png`.
