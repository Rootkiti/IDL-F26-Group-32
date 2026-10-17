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
