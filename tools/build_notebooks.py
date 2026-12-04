"""Generate notebooks/01, 02, 03 and 05 from one template, with the project code embedded.

Run this after any change to degradations.py, scenarios.py, raman_models.py or raman_common.py:

    python tools/build_notebooks.py

Each generated notebook carries a compressed copy of those files (and the one legacy CSV the sanity
check needs), so it runs on Kaggle or Colab without GitHub access. The copy's SHA-256 is printed by the
notebook and saved with its results, so every result can be traced to the exact code that produced it.
"""
import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'notebooks'
EMBEDDED = ['degradations.py', 'scenarios.py', 'raman_models.py', 'raman_common.py',
            'results/legacy/experiment1_baseline_robustness.csv']

GPU_META = {'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'}}


def src(text):
    lines = text.strip('\n').split('\n')
    return [line + '\n' for line in lines[:-1]] + [lines[-1]]


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': src(text)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': src(text)}


def write(name, cells):
    nb = {'nbformat': 4, 'nbformat_minor': 0, 'metadata': GPU_META, 'cells': cells}
    (OUT / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8', newline='\n')
    print('wrote', (OUT / name).relative_to(ROOT), f'({len(cells)} cells)')


# ------------------------------------------------------------------------------------------------
# Embedded project code
# ------------------------------------------------------------------------------------------------
def code_bundle():
    files, digest = {}, hashlib.sha256()
    for name in EMBEDDED:
        data = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
        digest.update(name.encode() + b'\0' + data)
        files[name] = base64.b64encode(zlib.compress(data, 9)).decode()
    return files, digest.hexdigest()[:12]


FILES, CODE_ID = code_bundle()
FILE_LINES = '\n'.join(f"    {name!r}: '{blob}'," for name, blob in FILES.items())

SETUP_CODE = f'''
# The project code: a compressed copy of degradations.py, scenarios.py, raman_models.py and raman_common.py
# from the repo (plus the legacy Experiment 1 results used by a sanity check). It is written to a local
# folder and imported, so this notebook needs no GitHub access. To read the code, open the files in the repo.
import base64
import hashlib
import os
import sys
import zlib
from pathlib import Path

CODE_ID = '{CODE_ID}'
FILES = {{
{FILE_LINES}
}}

CODE_DIR = Path('/tmp' if os.path.isdir('/kaggle/working') else '/content' if os.path.isdir('/content') else '.') / f'idl32_code_{{CODE_ID}}'
digest = hashlib.sha256()
for name, blob in FILES.items():
    data = zlib.decompress(base64.b64decode(blob))
    digest.update(name.encode() + b'\\0' + data)
    path = CODE_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
assert digest.hexdigest()[:12] == CODE_ID, 'The embedded code is damaged; rebuild the notebook.'
sys.path.insert(0, str(CODE_DIR))

import numpy as np
import pandas as pd
import torch

import degradations as D
import raman_common as C
import raman_models as M
import scenarios as S
print('Project code', CODE_ID, 'written to', CODE_DIR)
'''

HOW_TO_RUN = r"""
## How to run

This notebook is self-contained: it carries its own copy of the project code, downloads the data and trains everything itself. It needs no GitHub access and no other notebook's output.

**Kaggle (recommended)**
1. Kaggle → **Create → New Notebook**, then **File → Import Notebook** and upload this `.ipynb` file.
2. Right-hand panel → **Session options**: Accelerator **GPU T4 ×2** (not P100), **Internet on** (for the data download).
3. Check the settings cell below{recipe_hint}.
4. **Save Version → Save & Run All (Commit)**. It keeps running when you close the browser.
5. When the version has finished: open it → **Output** → download **`{zip_name}`**.

**Google Colab**
1. **File → Upload notebook**. **Runtime → Change runtime type → T4 GPU**.
2. **Runtime → Run all**, and allow Google Drive access when asked. Outputs go to `MyDrive/IDL32/`; if the session disconnects, run all again and finished stages are skipped.
3. Download **`{zip_name}`** from `MyDrive/IDL32/{folder}/`.

**Then** put the zip in the repo folder (do not unzip or commit anything yourself; it is checked first).

Before a long run you can set `QUICK_TEST = True` to check the whole pipeline in a few minutes (1 seed, 1 epoch per stage, a fraction of the extended suite). Quick-test results go to a separate `_quicktest` folder and must not be used.
"""

PIPELINE_DOC = r"""
Everything shared with the other notebooks is in the embedded project code, so every model is trained and tested in exactly the same way:

* **Clean training** (`C.train_clean`): pre-train on the reference training split (at most 20 epochs), then fine-tune on the fine-tuning training split (at most 30 epochs, early stopping after 5 without improvement). Both stages keep the epoch with the best clean validation accuracy. Batch 64; fixed stratified 90/10 splits with seed 42.
* **Degradation-aware fine-tuning** (`C.train_degaware`): from each clean model, 10 epochs of Adam (lr 1e-4, betas 0.5/0.999), batch 64; each spectrum is clean with probability 0.5, otherwise one degradation family at a random training-range severity; the last epoch is kept.
* **Standard test** (`C.evaluate_checkpoints`): the clean test set plus 4 families × 4 severities (the 4th held out: never used in training), as in all earlier experiments.
* **Extended test** (`C.evaluate_extended`, suite `scenarios.py`, frozen before any model was tested on it): finer severity grids, whole-point shifts, signal-dependent noise and five real-life acquisition scenarios, with three random draws for random degradations.

All predictions are saved, so confidence intervals and the error analysis can be computed later without the GPU.
"""


def settings_cell(model, recipe, family_training, seeds='[0, 1, 2]'):
    return code(f"""
MODEL = '{model}'                # fixed for this notebook
RECIPE = '{recipe}'                  # training recipe: 'adam' or 'adamw' (see above)
RUN_SEEDS = {seeds}
FAMILY_TRAINING = {family_training}         # also run single-family and leave-one-family-out training (8 short fine-tunes per seed)
QUICK_TEST = False              # True: 1 seed, 1 epoch per stage; checks the pipeline in minutes
""")


SETUP_RUN = r"""
assert RECIPE in C.RECIPES, f'RECIPE must be one of {list(C.RECIPES)}'
if QUICK_TEST:
    RUN_SEEDS = RUN_SEEDS[:1]
run = C.setup_run(f'{MODEL}_{RECIPE}', QUICK_TEST)
C.save_config(run, model=MODEL, recipe=RECIPE, recipe_settings=C.RECIPES[RECIPE], clean_training=C.CLEAN_TRAINING,
              degaware_training=C.DEGAWARE_TRAINING, seeds=RUN_SEEDS, family_training=FAMILY_TRAINING,
              extended_suite=S.SUITE_VERSION, quick_test=QUICK_TEST, parameters=M.EXPECTED_PARAMETERS[MODEL],
              code_id=CODE_ID, environment=run.env)
print('Recipe:', C.RECIPES[RECIPE]['description'])

data = C.load_data(run)
splits = C.fixed_splits(data, QUICK_TEST)
conditions = D.test_conditions(data['X_test'])
C.show(pd.DataFrame([{k: v for k, v in c.items() if k != 'X'} for c in conditions]))
"""

CLEAN_TRAINING = r"""
training_rows = []
for seed in RUN_SEEDS:
    print('\n' + '=' * 20 + f' CLEAN TRAINING: {MODEL}, recipe {RECIPE}, seed {seed} ' + '=' * 20)
    training_rows.append(C.train_clean(run, MODEL, RECIPE, seed, data, splits))
training = pd.DataFrame(training_rows)
training.to_csv(run.results_dir() / 'training_per_seed.csv', index=False)
C.show(training.round(4))
for column in ['clean_test_accuracy', 'pretrain_only_test_accuracy']:
    print(f'{column}: {100 * training[column].mean():.2f}% ± {100 * training[column].std(ddof=1):.2f}% (mean ± std over seeds)')
"""

CLEAN_EVAL = r"""
clean_ckpts = {seed: run.ckpt_dir / f'clean_seed{seed}_finetune_best.pt' for seed in RUN_SEEDS}
clean_eval = C.evaluate_checkpoints(run, MODEL, RECIPE, 'clean', clean_ckpts, conditions, data)
# The clean condition is the clean test set, so it must equal the accuracy in the training table
for seed in RUN_SEEDS:
    here = clean_eval.query('seed == @seed and condition == "clean"')['accuracy'].iloc[0]
    assert abs(here - training.query('seed == @seed')['clean_test_accuracy'].iloc[0]) < 1e-9
C.show(C.summarize_over_seeds(clean_eval).round(2))
"""

DEGAWARE = r"""
degaware_ckpts = {}
for seed in RUN_SEEDS:
    print('\n' + '=' * 20 + f' DEGRADATION-AWARE: {MODEL}, seed {seed} ' + '=' * 20)
    degaware_ckpts[seed] = C.train_degaware(run, MODEL, seed, data, splits, clean_ckpts[seed])
degaware_eval = C.evaluate_checkpoints(run, MODEL, RECIPE, 'degradation_aware', degaware_ckpts, conditions, data)
C.show(C.summarize_over_seeds(degaware_eval).round(2))

per_seed = pd.concat([clean_eval, degaware_eval], ignore_index=True)
out = run.results_dir()
per_seed.to_csv(out / 'robustness_per_seed.csv', index=False)
C.summarize_over_seeds(per_seed).to_csv(out / 'robustness_by_condition.csv', index=False)
overview = C.robustness_summary(per_seed)
overview.to_csv(out / 'robustness_overview.csv', index=False)
C.show(overview.round(2))
"""

EXTENDED = r"""
checkpoints = {**{('clean', s): p for s, p in clean_ckpts.items()},
               **{('degradation_aware', s): p for s, p in degaware_ckpts.items()}}
extended = C.evaluate_extended(run, MODEL, RECIPE, checkpoints, data)
C.show(extended.groupby(['training', 'group'])['accuracy_percent'].mean().unstack().round(1))
"""

FAMILY = r"""
if FAMILY_TRAINING:
    family_standard, family_scenarios = C.train_family_variants(run, MODEL, RECIPE, RUN_SEEDS, data, splits,
                                                                clean_ckpts, conditions)
    table = C.summarize_over_seeds(family_standard)
    C.show(table.pivot_table(index='training', columns='family', values='accuracy_mean_percent').round(1))
else:
    print('FAMILY_TRAINING is off: skipped.')
"""

EXPORT_DOC = """
## {n}. Export

Creates `{zip_name}`. Checkpoints are not included (too large); on Kaggle they stay in the version's output, on Colab in your Drive.
"""

MODELS = {
    'baseline': dict(
        file='01_baseline_resnet.ipynb', recipe='adam', family=True,
        title='01 · Baseline ResNet (Bacteria-ID)',
        intro=r"""
The baseline is the 1D ResNet of Ho et al. (2019), with the authors' own code (`raman_models.BaselineResNet`, copied from their `resnet.py`; 1,340,878 parameters).

| Part | What | Experiment |
|---|---|---|
| A | The **released** Bacteria-ID checkpoint on the 17 test conditions; checks that it reproduces the committed Experiment 1 results exactly | 1 |
| B | Degradation-aware fine-tuning of the released checkpoint | 2 |
| C | The **matched baseline**: the same ResNet trained from scratch with seeds 0–2, with exactly the splits, budget and tests of the other models | 8 |
| D | Degradation-aware fine-tuning of each matched model | 9 |
| E | Extended test suite, then single-family and leave-one-family-out training | new |

Parts C–E are what the comparison uses. Parts A and B are a reference to the published model.""",
        time='Parts A and B: a few minutes. Parts C–E: the time per epoch is printed; expect roughly 2–4 hours on a T4.',
        recipes=r"""
`RECIPE = 'adam'` is the proposal's shared recipe (**run 1**). `RECIPE = 'adamw'` is RamanConformer's recipe (**run 3**). Running both gives the two architectures the same tuning effort; the analysis picks each architecture's recipe by validation accuracy."""),
    'first_proposed': dict(
        file='02_first_proposed_model.ipynb', recipe='adam', family=False,
        title='02 · First proposed model (multi-scale ResNet + SE)',
        intro=r"""
Our first proposed architecture (`raman_models.FirstProposedNet`, 1,508,138 parameters): multi-scale stem, residual stages with max pooling, squeeze-and-excitation, global-average-pooling head. It was replaced by RamanConformer because it lost clean accuracy and was fragile to noise and smoothing; it is kept as a documented negative result (Experiments 3–5).

**Optional run.** Its October results are in `results/legacy/`. Re-run it only if the report needs it in the same pipeline as the other models.""",
        time='About 40 minutes per seed for clean training on a T4, plus about 30 minutes for the rest.',
        recipes=r"""
`RECIPE = 'adam'` is the recipe it was originally trained with."""),
    'ramanconformer': dict(
        file='03_ramanconformer.ipynb', recipe='adamw', family=True,
        title='03 · RamanConformer',
        intro=r"""
RamanConformer (`docs/ramanconformer_architecture.pdf`, `raman_models.RamanConformer`, 1,372,670 parameters): multi-scale convolutional stem, 125 spectral segments, six simplified Conformer blocks with multi-head self-attention, attention-pooling head.

| Part | What | Experiment |
|---|---|---|
| C | Clean training from scratch, seeds 0–2, then the 17 standard test conditions | 6 |
| D | Degradation-aware fine-tuning (the same recipe as every other model), then the 17 conditions | 7 |
| E | Extended test suite, single-family and leave-one-family-out training | new |
| F | Attention-pooling maps: which spectral regions the model weighs, and whether they follow a calibration shift | new |""",
        time='About 30 minutes per seed for clean training on a T4; about 2.5–3.5 hours in total.',
        recipes=r"""
`RECIPE = 'adamw'` is RamanConformer's own recipe (**run 2**). `RECIPE = 'adam'` is the proposal's shared recipe (**run 4**). Running both gives the two architectures the same tuning effort; the analysis picks each architecture's recipe by validation accuracy."""),
}


def training_notebook(model, cfg):
    run_name = f"{model}_{cfg['recipe']}"
    hint = ' and set `RECIPE` as the run list says' if model != 'first_proposed' else ''
    cells = [md(f"# {cfg['title']}\n{cfg['intro']}\n{PIPELINE_DOC}\n**Time:** {cfg['time']}\n"
                + HOW_TO_RUN.format(recipe_hint=hint, zip_name=f'{run_name}_results.zip', folder=run_name)
                + "\nThe zip is named after the run: with `RECIPE = 'adamw'` it is `" + f"{model}_adamw_results.zip`.")]
    cells.append(md('## 1. Settings' + cfg['recipes']))
    cells.append(settings_cell(model, cfg['recipe'], cfg['family']))
    cells.append(md('## 2. Project code'))
    cells.append(code(SETUP_CODE))
    cells.append(md('## 3. Output folders, data, splits and test conditions'))
    cells.append(code(SETUP_RUN))
    n = 4
    if model == 'baseline':
        cells.append(md(r"""
## 4. Parts A and B: the released checkpoint (Experiments 1 and 2)

**A.** The released `finetuned_model.ckpt` from the Bacteria-ID repo is tested on the 17 conditions; its results must match the committed Experiment 1 results exactly, which proves the data, degradations and evaluation are unchanged. **B.** It is fine-tuned with degradation-aware augmentation (augmentation seed 123, as in the original Experiment 2). The released model was already trained by its authors on the fine-tuning spectra, so its validation accuracy is not meaningful; Part B keeps the last epoch. Both are also tested on the extended suite. Results go to `results/baseline_released/` in the same zip."""))
        cells.append(code(r"""
released_ckpt = C.get_released_checkpoint(run)
released = M.build('baseline').to(C.DEVICE)
released.load_state_dict(torch.load(released_ckpt, map_location=C.DEVICE, weights_only=True))
released_as_ours = run.ckpt_dir / 'released_clean.pt'     # same weights, in this project's checkpoint format
C.save_checkpoint(released_as_ours, released, 0, 0, {'accuracy': float('nan'), 'macro_f1': float('nan')},
                  'released', {'source': 'Bacteria-ID finetuned_model.ckpt'})
del released

experiment1 = C.evaluate_checkpoints(run, 'baseline', 'released', 'clean', {0: released_as_ours}, conditions, data,
                                     results_name='baseline_released')
if data['same_as_experiment1']:
    C.show(C.check_released_reproduces_experiment1(experiment1).round(3))
experiment2_ckpt = C.train_degaware(run, 'baseline', 0, data, splits, released_ckpt, out_name='released_degaware',
                                    results_name='baseline_released')
experiment2 = C.evaluate_checkpoints(run, 'baseline', 'released', 'degradation_aware', {0: experiment2_ckpt},
                                     conditions, data, results_name='baseline_released')

released_per_seed = pd.concat([experiment1, experiment2], ignore_index=True)
released_dir = run.results_dir('baseline_released')
released_per_seed.to_csv(released_dir / 'robustness_per_seed.csv', index=False)
C.summarize_over_seeds(released_per_seed).to_csv(released_dir / 'robustness_by_condition.csv', index=False)
C.robustness_summary(released_per_seed).to_csv(released_dir / 'robustness_overview.csv', index=False)
C.show(C.robustness_summary(released_per_seed).round(2))
C.evaluate_extended(run, 'baseline', 'released', {('clean', 0): released_as_ours, ('degradation_aware', 0): experiment2_ckpt},
                    data, results_name='baseline_released')
"""))
        n = 5
    exp = {'baseline': ('8', '9'), 'first_proposed': ('3 and 4', '5'), 'ramanconformer': ('6', '7')}[model]
    cells.append(md(f"""
## {n}. Clean training from scratch, then the 17 standard conditions (Experiment {exp[0]})

For each seed: pre-training, then fine-tuning; finished stages are skipped when the notebook is run again. `pretrain_only_test_accuracy` is the test accuracy **before** fine-tuning: it measures how each architecture copes with the real change in acquisition between the reference data (1 s) and the test data (2 s)."""))
    cells.append(code(CLEAN_TRAINING))
    cells.append(code(CLEAN_EVAL))
    cells.append(md(f"""
## {n + 1}. Degradation-aware fine-tuning, then the 17 standard conditions (Experiment {exp[1]})

`training_range_mean`: mean over the 12 conditions at severities used in training; `heldout_mean`: the 4 harsher severities never trained on. Mean ± std over seeds is descriptive; confidence intervals and comparisons between models come from the analysis notebook."""))
    cells.append(code(DEGAWARE))
    cells.append(md(f"""
## {n + 2}. Extended test suite

The clean-trained and degradation-aware models of every seed on the 142 conditions of `scenarios.py` (suite `{'v1-2026-11-25'}`): finer severity grids for the four families, whole-point shifts, signal-dependent (Poisson) noise and five real-life scenarios. Each condition is built once and all six models are tested on it."""))
    cells.append(code(EXTENDED))
    cells.append(md(f"""
## {n + 3}. Single-family and leave-one-family-out training

What each degradation family contributes: from each clean model, degradation-aware fine-tuning with **one** family only (4 variants) and with **all but one** family (4 variants), same recipe otherwise. Tested on the 17 standard conditions (giving a train-family × test-family table) and on the real-life scenarios. About 8 × 1–2 minutes per seed."""))
    cells.append(code(FAMILY))
    n += 4
    if model == 'ramanconformer':
        cells.append(md(f"""
## {n}. Attention-pooling maps

For every model: the mean attention-pooling weight of each of the 125 segments, per isolate, on the clean test spectra and on the same spectra moved by 16 points (22.6 cm⁻¹, exactly two segments, beyond the training range; used only to see whether attention follows the peaks). The analysis plots them against the wavenumber axis to check whether the model weighs known Raman bands and whether its attention follows the shift."""))
        cells.append(code(r"""
C.pooling_weight_maps(run, MODEL, checkpoints, data)
"""))
        n += 1
    cells.append(md(EXPORT_DOC.format(n=n, zip_name=f'{run_name}_results.zip')))
    cells.append(code('C.export_results(run)'))
    write(cfg['file'], cells)


# ------------------------------------------------------------------------------------------------
# 05: RamanConformer ablations
# ------------------------------------------------------------------------------------------------
def ablation_notebook():
    cells = [md(r"""
# 05 · RamanConformer ablations (A1′, A2′, A3′)

Which parts of RamanConformer cause its behaviour? Each variant changes one component and is trained exactly like RamanConformer (same recipe `adamw`, seeds 0–2, clean and degradation-aware training, standard and extended tests):

| Variant | Change | Question | Parameters |
|---|---|---|---|
| A1′ `rc_no_attention` | No multi-head self-attention in the six blocks | Does long-range attention matter? | 974,846 |
| A2′ `rc_single_scale` | Stem kernels 11/11/11 instead of 5/11/21 | Does the multi-scale view matter? | 1,372,542 |
| A3′ `rc_flatten_head` | Position-specific flattened head instead of attention pooling | Is the pooled head the source of the shift robustness? | 1,399,373 |

RamanConformer itself has 1,372,670 parameters. A1′ is smaller because the attention layers are removed, not just switched off; the report must mention this. The proposal ablated only clean-trained models; RamanConformer's advantage only appears with degradation-aware training, so both regimes are run.

The three variants run one after another in this notebook and their results go into one zip.
""" + PIPELINE_DOC + "\n**Time:** about 30 minutes per seed per variant for clean training on a T4: roughly 5–6 hours in total. If that is too long for one session, set `VARIANTS` to one or two variants per run.\n"
        + HOW_TO_RUN.format(recipe_hint='', zip_name='ablations_results.zip', folder='ablations'))]
    cells.append(md('## 1. Settings'))
    cells.append(code("""
VARIANTS = ['rc_no_attention', 'rc_single_scale', 'rc_flatten_head']
RECIPE = 'adamw'                 # RamanConformer's own recipe, so the variants are compared with RamanConformer (adamw)
RUN_SEEDS = [0, 1, 2]
QUICK_TEST = False              # True: 1 seed, 1 epoch per stage; checks the pipeline in minutes
"""))
    cells.append(md('## 2. Project code'))
    cells.append(code(SETUP_CODE))
    cells.append(md('## 3. Train and test every variant'))
    cells.append(code(r"""
if QUICK_TEST:
    RUN_SEEDS = RUN_SEEDS[:1]
runs = []
for MODEL in VARIANTS:
    print('\n' + '#' * 30 + f' {MODEL}: {M.ABLATIONS[MODEL][0]} {M.ABLATIONS[MODEL][1]} ' + '#' * 30)
    run = C.setup_run(f'{MODEL}_{RECIPE}', QUICK_TEST)
    runs.append(run)
    C.save_config(run, model=MODEL, ablation=M.ABLATIONS[MODEL][:2], recipe=RECIPE, recipe_settings=C.RECIPES[RECIPE],
                  clean_training=C.CLEAN_TRAINING, degaware_training=C.DEGAWARE_TRAINING, seeds=RUN_SEEDS,
                  extended_suite=S.SUITE_VERSION, quick_test=QUICK_TEST, parameters=M.EXPECTED_PARAMETERS[MODEL],
                  code_id=CODE_ID, environment=run.env)
    data = C.load_data(run)
    splits = C.fixed_splits(data, QUICK_TEST)
    conditions = D.test_conditions(data['X_test'])

    training = pd.DataFrame([C.train_clean(run, MODEL, RECIPE, seed, data, splits) for seed in RUN_SEEDS])
    training.to_csv(run.results_dir() / 'training_per_seed.csv', index=False)
    clean_ckpts = {seed: run.ckpt_dir / f'clean_seed{seed}_finetune_best.pt' for seed in RUN_SEEDS}
    clean_eval = C.evaluate_checkpoints(run, MODEL, RECIPE, 'clean', clean_ckpts, conditions, data)
    degaware_ckpts = {seed: C.train_degaware(run, MODEL, seed, data, splits, clean_ckpts[seed]) for seed in RUN_SEEDS}
    degaware_eval = C.evaluate_checkpoints(run, MODEL, RECIPE, 'degradation_aware', degaware_ckpts, conditions, data)

    per_seed = pd.concat([clean_eval, degaware_eval], ignore_index=True)
    per_seed.to_csv(run.results_dir() / 'robustness_per_seed.csv', index=False)
    C.summarize_over_seeds(per_seed).to_csv(run.results_dir() / 'robustness_by_condition.csv', index=False)
    overview = C.robustness_summary(per_seed)
    overview.to_csv(run.results_dir() / 'robustness_overview.csv', index=False)
    C.show(overview.round(2))
    checkpoints = {**{('clean', s): p for s, p in clean_ckpts.items()},
                   **{('degradation_aware', s): p for s, p in degaware_ckpts.items()}}
    C.evaluate_extended(run, MODEL, RECIPE, checkpoints, data)
"""))
    cells.append(md('## 4. Export\n\nOne zip with the results of all variants: `ablations_results.zip`.'))
    cells.append(code("C.export_results(runs, 'ablations')"))
    write('05_ramanconformer_ablations.ipynb', cells)


# ------------------------------------------------------------------------------------------------
# 04: analysis (CPU, inside the repo)
# ------------------------------------------------------------------------------------------------
def analysis_notebook():
    cells = [md(r"""
# 04 · Analysis

All the analyses for the report, computed from the committed results in `results/` (no GPU, no training). Run it **inside the repo** (VS Code / Jupyter, or `python tools/run_analysis.py`); it does not need Kaggle or Colab. Every table and figure is saved to `results/analysis/`.

| Section | Plan item |
|---|---|
| 1. Runs and recipe selection | 2 (equal tuning effort) |
| 2. The 2×2 with 95% confidence intervals; hypotheses H1–H3 | 3 |
| 3. Architecture gain per degradation family | 10 |
| 4. Severity curves, area under the curve, tolerance in physical units | 7, 11, 13 |
| 5. Pure vs interpolated shift | 6 |
| 6. Real-life scenarios | 12 |
| 7. Single-family and leave-one-family-out training | 8, 9 |
| 8. Real acquisition change (1 s → 2 s) | 14 |
| 9. Voting over several spectra under a fixed time budget | 15 |
| 10. Error analysis: isolates, genus, antibiotic group | 17 |
| 11. Attention-pooling maps | 18 |
| 12. Ablations | 16 |
| 13. Cost on a CPU | 21 |
| 14. Paper reproduction | 4 |

Confidence intervals: paired bootstrap over seeds and test spectra (2,000 replicates unless stated). Random test degradations are averaged over their three draws.
""")]
    cells.append(code(r"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = next(p for p in [Path.cwd(), Path.cwd().parent] if (p / 'raman_analysis.py').exists())
sys.path.insert(0, str(ROOT))
import raman_analysis as A
import scenarios as S
OUT = ROOT / 'results' / 'analysis'
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 200, 'display.max_columns', 30)


def save(table, name):
    table.to_csv(OUT / f'{name}.csv', index=False)
    return table


runs = A.load_results(ROOT / 'results')
print('Runs found:', list(runs))
"""))
    cells.append(md('## 1. Runs and recipe selection\n\nEach architecture uses the recipe with the higher mean clean **validation** accuracy (never test accuracy); on an exact tie, the proposal\'s shared recipe `adam`.'))
    cells.append(code(r"""
selection, SELECTED = A.select_recipes(runs)
save(selection, 'recipe_selection')
print('Selected runs:', SELECTED)
missing = {m for m in ('baseline', 'ramanconformer') if m not in SELECTED}
if missing:
    raise SystemExit(f'Missing results for {missing}: run notebooks 01 and 03 first.')
selection
"""))
    cells.append(md(r"""
## 2. The 2×2 with 95% confidence intervals; hypotheses H1–H3

Matched baseline vs RamanConformer (selected recipes), clean vs degradation-aware training, on the 17 standard conditions. *Architecture effect* = RamanConformer − baseline within a training regime; *training effect* = degradation-aware − clean within an architecture; *interaction* = change of the architecture effect when degradation-aware training is added."""))
    cells.append(code(r"""
tests, hypotheses = A.two_by_two_tests(runs, SELECTED)
save(tests, 'two_by_two_tests')
save(hypotheses, 'hypotheses')
main = tests[tests['metric'].isin(['clean', 'training_range_mean', 'heldout_mean'])]
display(main.round(2))
display(hypotheses)
"""))
    cells.append(md('## 3. Architecture gain per degradation family'))
    cells.append(code(r"""
per_family = save(A.per_family_architecture_gain(runs, SELECTED), 'architecture_gain_per_family')
per_family.round(2)
"""))
    cells.append(md(r"""
## 4. Severity curves, area under the curve and tolerance

Extended suite. *AUC* = mean accuracy over the tested severity range (normalized area under the curve). *Tolerance* = the largest severity at which accuracy is still at least 90% of the model's clean accuracy, also expressed in instrument terms (exposure time, line width, calibration error, pixel size). `poisson` is signal-dependent noise at the same average strength as Gaussian noise level r."""))
    cells.append(code(r"""
LABELS = {f'{m} ({runs[r].recipe}), {t}': (r, t) for m, r in SELECTED.items() if m in ('baseline', 'ramanconformer')
          for t in ('clean', 'degradation_aware')}
if 'baseline_released' in runs and runs['baseline_released'].extended is not None:
    LABELS.update({f'baseline (released), {t}': ('baseline_released', t) for t in ('clean', 'degradation_aware')})
profile = save(A.robustness_profile(runs, LABELS), 'robustness_profile')
A.plot_curves(runs, LABELS, OUT / 'severity_curves_extended.png')
profile.round(2)
"""))
    cells.append(md('## 5. Pure vs interpolated shift\n\nIf the clean-trained models only fail on interpolated shifts at fractional distances (and not on whole-point shifts of similar size), the earlier non-monotonic shift curve was caused by the smoothing of linear interpolation, not by the shift itself.'))
    cells.append(code(r"""
shift = save(A.shift_comparison(runs, LABELS), 'shift_pure_vs_interpolated')
shift.pivot_table(index=['model', 'shift_type'], columns='shift_cm', values='accuracy_mean').round(1)
"""))
    cells.append(md('## 6. Real-life scenarios\n\nThe five named acquisition profiles of `scenarios.py`, anchored to handheld-instrument specifications.'))
    cells.append(code(r"""
scen = save(A.scenario_table(runs, LABELS), 'scenarios')
display(scen.pivot_table(index='scenario', columns='model', values='accuracy').round(1))
pairs = {f'RamanConformer - baseline, {t}': ((SELECTED['ramanconformer'], t), (SELECTED['baseline'], t))
         for t in ('clean', 'degradation_aware')}
scen_tests = save(A.scenario_contrasts(runs, pairs), 'scenario_contrasts')
scen_tests.round(2)
"""))
    cells.append(md('## 7. Single-family and leave-one-family-out training\n\nRows: training variant (no augmentation, all four families, one family only, all but one). Columns: test family. The leave-one-out table shows how much of the gain on a family survives when that family was never seen in training.'))
    cells.append(code(r"""
for model in ('baseline', 'ramanconformer'):
    run = runs[SELECTED[model]]
    if run.family is None:
        print(model, ': no family-training results')
        continue
    print('\n', model, f'({run.recipe})')
    transfer = A.family_transfer(run)
    transfer.to_csv(OUT / f'family_transfer_{model}.csv')
    display(transfer)
    display(save(A.leave_one_out_summary(run), f'leave_one_family_out_{model}').round(1))
"""))
    cells.append(md('## 8. Real acquisition change (1 s → 2 s)\n\nTest accuracy of the pre-trained models **before** fine-tuning: the reference spectra (1 s) and the test spectra (2 s, after the optical system degraded) differ by a real, not simulated, change of instrument.'))
    cells.append(code(r"""
rows = []
for name, run in runs.items():
    if run.training is not None and 'pretrain_only_test_accuracy' in run.training:
        t = run.training
        rows.append({'run': name, 'pretrain_only_mean': 100 * t['pretrain_only_test_accuracy'].mean(),
                     'pretrain_only_std': 100 * t['pretrain_only_test_accuracy'].std(),
                     'after_finetuning_mean': 100 * t['clean_test_accuracy'].mean()})
save(pd.DataFrame(rows), 'real_acquisition_change').round(2)
"""))
    cells.append(md(r"""
## 9. Voting over several spectra under a fixed time budget

For a fixed measuring time per sample (the 2 s of one test spectrum): one spectrum of 2 s, or N spectra of 2/N s each, identified by majority vote. With noise variance proportional to 1/exposure, N spectra of 2/N s carry added noise r = √(N−1). Assumes shot-noise-limited spectra and ignores per-spectrum overhead (moving the laser spot, read-out)."""))
    cells.append(code(r"""
votes = pd.concat([A.voting_budget(runs[SELECTED[m]], t) for m in ('baseline', 'ramanconformer')
                   for t in ('clean', 'degradation_aware')], ignore_index=True)
save(votes, 'voting_time_budget')
votes.groupby(['model', 'training', 'spectra_per_sample', 'exposure_each_s'])['accuracy'].agg(['mean', 'std']).round(1)
"""))
    cells.append(md('## 10. Error analysis: isolates, genus and antibiotic group\n\nFor every condition: isolate accuracy, antibiotic-group (treatment) accuracy, and the share of errors that stay within the same genus or the same antibiotic group. Then the isolates that lose the most accuracy under the held-out noise level.'))
    cells.append(code(r"""
errors = []
for model in ('baseline', 'ramanconformer'):
    for t in ('clean', 'degradation_aware'):
        e = A.error_structure(runs[SELECTED[model]], t)
        errors.append(e.assign(model=model, training=t))
errors = save(pd.concat(errors, ignore_index=True), 'error_structure')
display(errors.pivot_table(index='condition', columns=['model', 'training'], values='antibiotic_group_accuracy', sort=False).round(1))
display(errors.pivot_table(index='condition', columns=['model', 'training'], values='errors_within_antibiotic_group', sort=False).round(1))
for model in ('baseline', 'ramanconformer'):
    drop = A.per_class_drop(runs[SELECTED[model]], 'degradation_aware', 'noise_3.0')
    save(drop, f'per_isolate_drop_noise3_{model}')
    print(model); display(drop.head(8).round(1))
"""))
    cells.append(md('## 11. Attention-pooling maps (RamanConformer)\n\nWhere the model puts its attention along the spectrum, and whether the attention moves with the spectrum when it is shifted by two segments. `best_lag_segments` equal to `expected_lag_if_following` means the attention follows the peaks.'))
    cells.append(code(r"""
rc = runs[SELECTED['ramanconformer']]
if (rc.folder / 'pooling_weights.npz').exists():
    display(save(A.attention_analysis(rc, OUT / 'attention_maps.png'), 'attention_follow_shift').round(3))
else:
    print('No pooling_weights.npz in', rc.folder)
"""))
    cells.append(md('## 12. Ablations (A1′, A2′, A3′)\n\nEach variant against RamanConformer trained with the same recipe (`adamw`), on the 17 standard conditions and the extended suite.'))
    cells.append(code(r"""
ablation_runs = [name for name in runs if name.startswith('rc_')]
if 'ramanconformer_adamw' in runs and ablation_runs:
    overview = pd.concat([pd.read_csv(runs[n].folder / 'robustness_overview.csv') for n in ['ramanconformer_adamw'] + ablation_runs])
    display(save(overview, 'ablation_overview').round(2))
    labels = {f'{n}, {t}': (n, t) for n in ['ramanconformer_adamw'] + ablation_runs for t in ('clean', 'degradation_aware')}
    display(save(A.robustness_profile(runs, labels), 'ablation_profile').round(2))
    tests = save(A.ablation_tests(runs), 'ablation_tests')
    display(tests.pivot_table(index='metric', columns=['ablation', 'training'], values='estimate', sort=False).round(2))
    display(tests[tests['result'] != 'not distinguishable from 0'].round(2))
else:
    print('Ablation results not found yet (notebook 05).')
"""))
    cells.append(md('## 13. Cost on a CPU\n\nParameters, latency for one spectrum and throughput for a batch of 256 on this computer\'s CPU.'))
    cells.append(code(r"""
import raman_models as M
save(A.cpu_inference_cost(['baseline', 'ramanconformer', 'first_proposed']), 'cpu_cost').round(2)
"""))
    cells.append(md('## 14. Paper reproduction'))
    cells.append(code(r"""
path = ROOT / 'results' / 'paper_reproduction' / 'summary_vs_paper.csv'
pd.read_csv(path).round(2) if path.exists() else print('Not run yet (notebook 00).')
"""))
    nb = {'nbformat': 4, 'nbformat_minor': 0,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}}, 'cells': cells}
    (OUT / '04_analysis.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8', newline='\n')
    print('wrote notebooks/04_analysis.ipynb', f'({len(cells)} cells)')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    print('Embedded code id:', CODE_ID)
    for model_name, settings in MODELS.items():
        training_notebook(model_name, settings)
    ablation_notebook()
    analysis_notebook()
