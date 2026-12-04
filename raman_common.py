"""Shared pipeline for the IDL Group 32 notebooks.

Every training notebook uses this file, so all models get exactly the same data, splits,
training loops, test conditions and evaluation. It works on Kaggle, Google Colab and a
local machine.

Main steps, in the order a notebook calls them:

    run = setup_run('baseline_adam')            # output folders for this run
    data = load_data(run)                       # downloads the Bacteria-ID arrays if needed
    splits = fixed_splits(data, run.quick_test) # the fixed 90/10 splits (seed 42)
    conditions = D.test_conditions(data['X_test'])   # clean + 16 degraded test sets
    train_clean(...), train_degaware(...)       # Experiments 3-9 recipes
    evaluate_checkpoints(...)                   # accuracy on the 17 conditions, predictions saved
    evaluate_extended(...)                      # the extended suite of scenarios.py
    train_family_variants(...)                  # single-family and leave-one-family-out training
    export_results(run)                         # zip of results/<run name>/ for the repo
"""

import json
import os
import random
import shutil
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

import degradations as D
import raman_models as M
import scenarios as S

PROJECT_DIR = Path(__file__).resolve().parent
DATA_URL = 'https://www.dropbox.com/sh/gmgduvzyl5tken6/AABtSWXWPjoUBkKyC2e7Ag6Da?dl=1'
BACTERIA_ID_URL = 'https://github.com/csho33/bacteria-ID.git'
LEGACY_EXPERIMENT1_CSV = PROJECT_DIR / 'results' / 'legacy' / 'experiment1_baseline_robustness.csv'

NUM_CLASSES = 30
INPUT_LENGTH = 1000
SPLIT_SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Set to True only for local tests on synthetic data: skips the check that the data are the real files
ALLOW_OTHER_DATA = False

# ---------------------------------------------------------------------------------------------
# Training recipes
# ---------------------------------------------------------------------------------------------
RECIPES = {
    # The proposal's shared recipe (section 4), used for the first proposed model in Experiments 3-5
    'adam': dict(description='Adam, betas (0.5, 0.999), no schedule, no label smoothing (proposal section 4)',
                 optimizer='adam', pretrain_lr=1e-3, finetune_lr=1e-4, betas=(0.5, 0.999),
                 weight_decay=0.0, label_smoothing=0.0, warmup_fraction=None),
    # RamanConformer's recipe (docs/ramanconformer_architecture.pdf, Table 5): AdamW with default betas,
    # weight decay, linear warm-up over 10% of the steps then cosine decay, label smoothing 0.1
    'adamw': dict(description="AdamW, weight decay 0.05, warm-up + cosine decay, label smoothing 0.1 (RamanConformer's recipe)",
                  optimizer='adamw', pretrain_lr=5e-4, finetune_lr=1e-4, betas=(0.9, 0.999),
                  weight_decay=0.05, label_smoothing=0.1, warmup_fraction=0.1),
}

# Same budget for every model (proposal section 4)
CLEAN_TRAINING = dict(batch_size=64, pretrain_epochs=20, finetune_epochs=30, patience=5)

# Degradation-aware fine-tuning: identical to Experiments 2, 5 and 7 for every model
DEGAWARE_TRAINING = dict(epochs=10, lr=1e-4, betas=(0.5, 0.999), batch_size=64, p_clean=0.5, seed_base=123)


def show(table):
    """Display a table in a notebook, or print it elsewhere."""
    try:
        from IPython.display import display
        display(table)
    except ImportError:
        print(table)


# ---------------------------------------------------------------------------------------------
# Environment and output folders
# ---------------------------------------------------------------------------------------------
def detect_environment():
    if 'KAGGLE_KERNEL_RUN_TYPE' in os.environ or os.path.isdir('/kaggle/working'):
        return 'kaggle'
    try:
        import google.colab  # noqa: F401
        return 'colab'
    except ImportError:
        return 'local'


@dataclass
class Run:
    name: str          # e.g. 'baseline_adam' (+ '_quicktest')
    env: str           # 'kaggle', 'colab' or 'local'
    root: Path         # everything this run writes
    scratch: Path      # downloads that are not part of the output
    quick_test: bool

    @property
    def ckpt_dir(self):
        return self.root / 'checkpoints'

    def results_dir(self, name=None):
        """results/<name>/ inside the run folder; the zip keeps this layout, so it unzips straight into the repo.

        Default name: the run's name. In a quick test every folder gets the '_quicktest' suffix."""
        if name is None:
            name = self.name
        elif self.quick_test and not name.endswith('_quicktest'):
            name += '_quicktest'
        path = self.root / 'results' / name
        path.mkdir(parents=True, exist_ok=True)
        return path


def setup_run(name, quick_test=False, gpu=True):
    """Create the output folders. Colab: Google Drive (survives disconnects). Kaggle: /kaggle/working."""
    env = detect_environment()
    run_name = name + ('_quicktest' if quick_test else '')
    if env == 'colab':
        from google.colab import drive
        drive.mount('/content/drive')
        base, scratch = Path('/content/drive/MyDrive/IDL32'), Path('/content')
    elif env == 'kaggle':
        base, scratch = Path('/kaggle/working'), Path('/tmp')
    else:
        base, scratch = Path.cwd() / 'outputs', Path.cwd() / 'outputs' / '_scratch'
    run = Run(run_name, env, base / run_name, scratch, quick_test)
    for folder in [run.root, run.ckpt_dir, run.scratch]:
        folder.mkdir(parents=True, exist_ok=True)
    run.results_dir()
    print(f'Environment: {env} | device: {DEVICE}'
          + (f' ({torch.cuda.get_device_name(0)})' if DEVICE.type == 'cuda' else ''))
    print('Outputs:', run.root)
    if gpu and DEVICE.type != 'cuda' and not quick_test:
        print('WARNING: no GPU. Kaggle: Settings -> Accelerator -> GPU T4 x2. Colab: Runtime -> Change runtime type -> T4 GPU.')
    return run


def save_config(run, **settings):
    path = run.results_dir() / 'config.json'
    path.write_text(json.dumps(settings, indent=2, default=str))
    return path


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
REQUIRED_ARRAYS = ['X_reference.npy', 'y_reference.npy', 'X_finetune.npy', 'y_finetune.npy', 'X_test.npy', 'y_test.npy']


def _extract_npy(zip_path, target_dir):
    # The Dropbox folder zip contains a '/' entry that breaks the unzip tool, so copy the .npy members directly
    count = 0
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            name = Path(member.filename).name
            if member.is_dir() or not name.endswith('.npy'):
                continue
            with archive.open(member) as source, open(target_dir / name, 'wb') as target:
                shutil.copyfileobj(source, target, length=16 * 1024 * 1024)
            count += 1
    return count


def download_data(run):
    """Download and extract the Bacteria-ID arrays once per machine; returns the folder."""
    data_dir = run.scratch / 'bacteria_id_data'
    data_dir.mkdir(parents=True, exist_ok=True)
    if all((data_dir / name).exists() for name in REQUIRED_ARRAYS):
        return data_dir
    zip_path = run.scratch / 'bacteria_id_data.zip'
    if not (zip_path.exists() and zipfile.is_zipfile(zip_path)):
        print('Downloading the Bacteria-ID data (about 0.5 GB) ...')
        start = time.time()
        urllib.request.urlretrieve(DATA_URL, zip_path)
        print(f'Downloaded in {time.time() - start:.0f}s')
    print(f'Extracted {_extract_npy(zip_path, data_dir)} arrays to {data_dir}')
    missing = [name for name in REQUIRED_ARRAYS if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f'Missing arrays after download: {missing}. Is Internet switched on?')
    return data_dir


def load_data(run):
    data_dir = download_data(run)
    data = {}
    for part in ['reference', 'finetune', 'test']:
        data[f'X_{part}'] = np.load(data_dir / f'X_{part}.npy').astype(np.float32)
        data[f'y_{part}'] = np.load(data_dir / f'y_{part}.npy').astype(np.int64)
        print(f"{part:9s} X={data[f'X_{part}'].shape}, classes={len(np.unique(data[f'y_{part}']))}")
    assert data['X_reference'].shape[1] == data['X_finetune'].shape[1] == data['X_test'].shape[1] == INPUT_LENGTH

    # The noise unit sigma0 is estimated on the full fine-tuning set, as in Experiment 1
    sigma0, _ = S.init(data['X_finetune'])   # sets degradations.sigma0 and the Poisson noise unit
    data['same_as_experiment1'] = abs(sigma0 - D.EXPECTED_SIGMA0) <= 1e-9
    print(f'Native noise sigma0 = {sigma0:.10f} (Experiment 1: {D.EXPECTED_SIGMA0:.10f})')
    if not data['same_as_experiment1'] and not ALLOW_OTHER_DATA:
        raise RuntimeError('sigma0 differs from Experiment 1, so these are not the same data files. '
                           'Delete the downloaded data folder and run again.')
    return data


def fixed_splits(data, quick_test=False):
    """The fixed stratified 90/10 splits used by every experiment (seed 42)."""
    splits = {}
    splits['reference_train'], splits['reference_val'] = train_test_split(
        np.arange(len(data['y_reference'])), test_size=0.10, random_state=SPLIT_SEED, stratify=data['y_reference'])
    splits['finetune_train'], splits['finetune_val'] = train_test_split(
        np.arange(len(data['y_finetune'])), test_size=0.10, random_state=SPLIT_SEED, stratify=data['y_finetune'])
    assert not set(splits['finetune_train']) & set(splits['finetune_val'])
    if quick_test:
        splits['reference_train'] = splits['reference_train'][::10]
        splits['reference_val'] = splits['reference_val'][::10]
    print('Reference train/val:', len(splits['reference_train']), len(splits['reference_val']),
          '| Fine-tune train/val:', len(splits['finetune_train']), len(splits['finetune_val']))
    return splits


# ---------------------------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class SpectraDataset(Dataset):
    def __init__(self, X, y, indices):
        self.X, self.y, self.indices = X, y, np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        spectrum = torch.from_numpy(np.ascontiguousarray(self.X[index])).float().unsqueeze(0)
        return spectrum, torch.tensor(self.y[index], dtype=torch.long)


def make_loader(X, y, indices, batch_size, shuffle, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(SpectraDataset(X, y, indices), batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      pin_memory=DEVICE.type == 'cuda', generator=generator)


def make_optimizer(model, recipe, lr):
    if recipe['optimizer'] == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr, betas=recipe['betas'])
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=recipe['betas'], weight_decay=recipe['weight_decay'])


def make_scheduler(optimizer, recipe, total_steps):
    """Linear warm-up then cosine decay to zero (RamanConformer's schedule); None for the 'adam' recipe."""
    if recipe['warmup_fraction'] is None:
        return None
    warmup_steps = max(1, int(total_steps * recipe['warmup_fraction']))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(model, loader, criterion, optimizer=None, scheduler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, all_targets, all_predictions = 0.0, [], []
    for spectra, targets in loader:
        spectra = spectra.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(spectra)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        total_loss += loss.item() * targets.size(0)
        all_targets.append(targets.detach().cpu().numpy())
        all_predictions.append(logits.argmax(dim=1).detach().cpu().numpy())
    targets, predictions = np.concatenate(all_targets), np.concatenate(all_predictions)
    return {'loss': total_loss / len(targets),
            'accuracy': float(accuracy_score(targets, predictions)),
            'macro_f1': float(f1_score(targets, predictions, average='macro', zero_division=0))}


def save_checkpoint(path, model, seed, epoch, val_metrics, stage, settings):
    torch.save({'stage': stage, 'seed': seed, 'epoch': epoch, 'model_state_dict': model.state_dict(),
                'validation_accuracy': float(val_metrics['accuracy']),
                'validation_macro_f1': float(val_metrics['macro_f1']), 'settings': settings}, path)


def load_model(model_name, path):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    model = M.build(model_name).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, checkpoint


def plot_history(history, title, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for axis, (metric, label) in zip(axes, [('loss', 'Loss'), ('accuracy', 'Accuracy'), ('macro_f1', 'Macro F1')]):
        axis.plot(history['epoch'], history[f'train_{metric}'], label='train')
        axis.plot(history['epoch'], history[f'val_{metric}'], label='validation (clean)')
        axis.set_title(f'{title}: {label}')
        axis.set_xlabel('Epoch')
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)


def _train_stage(model, seed, stage, train_loader, val_loader, recipe, lr, epochs, patience, ckpt_path,
                 history_path, settings):
    """One clean training stage. Keeps the epoch with the best clean validation accuracy."""
    train_criterion = nn.CrossEntropyLoss(label_smoothing=recipe['label_smoothing'])
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, recipe, lr)
    scheduler = make_scheduler(optimizer, recipe, epochs * len(train_loader))
    history, best, epochs_without_improvement = [], -np.inf, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, train_criterion, optimizer, scheduler)
        val_metrics = run_epoch(model, val_loader, eval_criterion)
        history.append({'seed': seed, 'epoch': epoch, **{f'train_{k}': v for k, v in train_metrics.items()},
                        **{f'val_{k}': v for k, v in val_metrics.items()}})
        if val_metrics['accuracy'] > best:
            best, epochs_without_improvement = val_metrics['accuracy'], 0
            save_checkpoint(ckpt_path, model, seed, epoch, val_metrics, stage, settings)
        else:
            epochs_without_improvement += 1
        print(f"{stage} {epoch:02d}/{epochs}: train acc={train_metrics['accuracy']:.4f}, "
              f"val acc={val_metrics['accuracy']:.4f}, val F1={val_metrics['macro_f1']:.4f} ({time.time() - start:.0f}s)")
        if patience is not None and epochs_without_improvement >= patience:
            print(f'Early stopping after {epoch} epochs.')
            break
    history = pd.DataFrame(history)
    history.to_csv(history_path, index=False)   # written last: marks the stage as finished
    plot_history(history, f'{stage}, seed {seed}', Path(history_path).with_suffix('.png'))
    return (time.time() - start) / 60


def train_clean(run, model_name, recipe_name, seed, data, splits):
    """Clean pre-training then clean fine-tuning for one seed (Experiments 3, 4, 6 and 8).

    Pre-training: reference training split, at most 20 epochs, best reference-validation epoch kept.
    Fine-tuning: fine-tuning training split, at most 30 epochs, early stopping (patience 5),
    best fine-tuning-validation epoch kept. Finished stages are skipped.
    """
    recipe, budget = RECIPES[recipe_name], dict(CLEAN_TRAINING)
    if run.quick_test:
        budget.update(pretrain_epochs=1, finetune_epochs=1)
    settings = {'model': model_name, 'recipe': recipe_name, **recipe, **budget}
    history_dir = run.results_dir() / 'histories'
    history_dir.mkdir(exist_ok=True)
    pre_ckpt = run.ckpt_dir / f'clean_seed{seed}_pretrain_best.pt'
    pre_hist = history_dir / f'clean_seed{seed}_pretrain.csv'
    ft_ckpt = run.ckpt_dir / f'clean_seed{seed}_finetune_best.pt'
    ft_hist = history_dir / f'clean_seed{seed}_finetune.csv'
    minutes = {'pretrain_minutes': np.nan, 'finetune_minutes': np.nan}
    X_ref, y_ref, X_ft, y_ft = data['X_reference'], data['y_reference'], data['X_finetune'], data['y_finetune']
    batch = budget['batch_size']

    if pre_ckpt.exists() and pre_hist.exists():
        print(f'Seed {seed}: pre-training already finished')
    else:
        set_seed(seed)
        model = M.build(model_name).to(DEVICE)
        minutes['pretrain_minutes'] = _train_stage(
            model, seed, 'Pretrain', make_loader(X_ref, y_ref, splits['reference_train'], batch, True, seed),
            make_loader(X_ref, y_ref, splits['reference_val'], batch, False, seed), recipe, recipe['pretrain_lr'],
            budget['pretrain_epochs'], None, pre_ckpt, pre_hist, settings)
        del model

    if ft_ckpt.exists() and ft_hist.exists():
        print(f'Seed {seed}: fine-tuning already finished')
    else:
        set_seed(seed)
        model, _ = load_model(model_name, pre_ckpt)
        minutes['finetune_minutes'] = _train_stage(
            model, seed, 'Finetune', make_loader(X_ft, y_ft, splits['finetune_train'], batch, True, seed),
            make_loader(X_ft, y_ft, splits['finetune_val'], batch, False, seed), recipe, recipe['finetune_lr'],
            budget['finetune_epochs'], budget['patience'], ft_ckpt, ft_hist, settings)
        del model

    # Test accuracy before fine-tuning: the real change from 1 s reference to 2 s test acquisition
    pretrained, pre_state = load_model(model_name, pre_ckpt)
    pretrain_only = accuracy_score(data['y_test'], predict(pretrained, data['X_test']))
    del pretrained
    model, ft_state = load_model(model_name, ft_ckpt)
    y_pred = predict(model, data['X_test'])
    del model
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return {'model': model_name, 'recipe': recipe_name, 'seed': seed,
            'best_pretrain_epoch': pre_state['epoch'], 'best_finetune_epoch': ft_state['epoch'],
            'pretrain_val_accuracy': pre_state['validation_accuracy'],
            'clean_val_accuracy': ft_state['validation_accuracy'], 'clean_val_macro_f1': ft_state['validation_macro_f1'],
            'pretrain_only_test_accuracy': pretrain_only,
            'clean_test_accuracy': accuracy_score(data['y_test'], y_pred),
            'clean_test_macro_f1': f1_score(data['y_test'], y_pred, average='macro'), **minutes}


FAMILIES = ['noise', 'broadening', 'shift', 'sampling']
# Single-family training (one family only) and leave-one-family-out training (the other three)
FAMILY_TRAINING = {**{f'only_{f}': [f] for f in FAMILIES},
                   **{f'without_{f}': [g for g in FAMILIES if g != f] for f in FAMILIES}}


class FamilyDegradationDataset(D.DegradationAwareDataset):
    """degradations.DegradationAwareDataset, but the degradation family is drawn from `families` only.

    The severity ranges and random draws are copied unchanged from degradations.py, so with all four
    families (in the same order) it produces exactly the same samples as the original."""

    def __init__(self, X, y, families, p_clean=0.5, seed=123):
        super().__init__(X, y, p_clean=p_clean, seed=seed)
        self.families = list(families)

    def random_degrade(self, x):
        family = self.rng.choice(self.families)
        x_batch = x[None, :]
        if family == 'noise':
            severity = self.rng.uniform(0.5, 2.0)
            return D.add_noise(x_batch, severity, seed=int(self.rng.integers(1_000_000)))[0]
        if family == 'broadening':
            severity = self.rng.uniform(4, 12)
            return D.broaden(x_batch, severity)[0]
        if family == 'shift':
            severity = self.rng.uniform(2, 10)
            return D.shift_spectra(x_batch, severity, seed=int(self.rng.integers(1_000_000)))[0]
        if family == 'sampling':
            severity = self.rng.uniform(2.8, 11.3)
            return D.resample_coarse(x_batch, severity)[0]
        raise ValueError(family)


def train_degaware(run, model_name, seed, data, splits, start_ckpt, out_name='degaware', results_name=None,
                   families=None):
    """Degradation-aware fine-tuning, identical to Experiments 2, 5 and 7.

    Starts from `start_ckpt`; 10 epochs of Adam (lr 1e-4, betas 0.5/0.999), batch 64; each spectrum is clean
    with probability 0.5, otherwise one degradation family at a random training-range severity.
    `families=None` uses all four families (degradations.DegradationAwareDataset itself); a list restricts
    the families (single-family or leave-one-family-out training).
    The model after the last epoch is kept. Returns the path of the final checkpoint.
    """
    cfg = dict(DEGAWARE_TRAINING)
    if run.quick_test:
        cfg['epochs'] = 1
    history_dir = run.results_dir(results_name) / 'histories'
    history_dir.mkdir(exist_ok=True)
    final_ckpt = run.ckpt_dir / f'{out_name}_seed{seed}_final.pt'
    hist_path = history_dir / f'{out_name}_seed{seed}.csv'
    if final_ckpt.exists() and hist_path.exists():
        print(f'Seed {seed}: degradation-aware fine-tuning already finished')
        return final_ckpt

    set_seed(seed)
    model = M.build(model_name).to(DEVICE)
    state = torch.load(start_ckpt, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state.get('model_state_dict', state))   # our checkpoints, or a plain state dict (released)
    train_idx = splits['finetune_train']
    X_train, y_train = data['X_finetune'][train_idx], data['y_finetune'][train_idx]
    if families is None:
        dataset = D.DegradationAwareDataset(X_train, y_train, p_clean=cfg['p_clean'], seed=cfg['seed_base'] + seed)
    else:
        dataset = FamilyDegradationDataset(X_train, y_train, families, p_clean=cfg['p_clean'],
                                           seed=cfg['seed_base'] + seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    # num_workers must stay 0: the dataset holds one NumPy generator that workers would duplicate
    train_loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=0,
                              pin_memory=DEVICE.type == 'cuda', generator=generator)
    val_loader = make_loader(data['X_finetune'], data['y_finetune'], splits['finetune_val'], cfg['batch_size'], False, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], betas=cfg['betas'])
    criterion = nn.CrossEntropyLoss()
    history, start = [], time.time()
    for epoch in range(1, cfg['epochs'] + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion)
        history.append({'seed': seed, 'epoch': epoch, **{f'train_{k}': v for k, v in train_metrics.items()},
                        **{f'val_{k}': v for k, v in val_metrics.items()}})
        print(f"Degradation-aware {epoch:02d}/{cfg['epochs']}: train acc (mixed)={train_metrics['accuracy']:.4f}, "
              f"val acc (clean)={val_metrics['accuracy']:.4f} ({time.time() - start:.0f}s)")
    save_checkpoint(final_ckpt, model, seed, cfg['epochs'], val_metrics, 'degradation_aware',
                    {'model': model_name, 'families': families or FAMILIES, **cfg})
    history = pd.DataFrame(history)
    history.to_csv(hist_path, index=False)
    plot_history(history, f'Degradation-aware, seed {seed}', hist_path.with_suffix('.png'))
    del model
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return final_ckpt


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, X, batch_size=256):
    model.eval()
    predictions = []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(X[start:start + batch_size]).float().unsqueeze(1).to(DEVICE)
        predictions.append(model(batch).argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


def evaluate_on_conditions(network, conditions, y_test, **columns):
    """Accuracy and macro-F1 on every test condition; also returns predictions (n_conditions, n_test).

    `columns` are labels added to every row (for example model='baseline', recipe='adam', seed=0)."""
    rows, predictions = [], []
    for c in conditions:
        y_pred = predict(network, c['X'])
        predictions.append(y_pred)
        rows.append({**columns, 'condition': c['condition'], 'family': c['family'], 'severity': c['severity'],
                     'heldout': bool(c['heldout']), 'accuracy': accuracy_score(y_test, y_pred),
                     'macro_f1': f1_score(y_test, y_pred, average='macro', zero_division=0)})
    frame = pd.DataFrame(rows)
    frame['accuracy_percent'] = 100 * frame['accuracy']
    frame['macro_f1_percent'] = 100 * frame['macro_f1']
    return frame, np.stack(predictions).astype(np.int16)


def save_predictions(path, predictions, conditions, y_test):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, predictions=predictions, y_test=y_test.astype(np.int16),
                        conditions=np.array([c['condition'] for c in conditions]))


def evaluate_checkpoints(run, model_name, recipe_name, training, checkpoints, conditions, data, results_name=None):
    """Evaluate one checkpoint per seed on all conditions; saves predictions/<training>_seed<seed>.npz."""
    frames = []
    for seed, path in checkpoints.items():
        model, _ = load_model(model_name, path)
        frame, predictions = evaluate_on_conditions(model, conditions, data['y_test'], model=model_name,
                                                    recipe=recipe_name, training=training, seed=seed)
        save_predictions(run.results_dir(results_name) / 'predictions' / f'{training}_seed{seed}.npz',
                         predictions, conditions, data['y_test'])
        frames.append(frame)
        del model
    return pd.concat(frames, ignore_index=True)


def summarize_over_seeds(per_seed):
    keys = [k for k in ['model', 'recipe', 'training'] if k in per_seed] + ['condition', 'family', 'severity', 'heldout']
    return per_seed.groupby(keys, sort=False).agg(
        accuracy_mean_percent=('accuracy_percent', 'mean'), accuracy_std_percent=('accuracy_percent', 'std'),
        macro_f1_mean_percent=('macro_f1_percent', 'mean'), macro_f1_std_percent=('macro_f1_percent', 'std'),
        n_seeds=('seed', 'nunique')).reset_index()


def robustness_summary(per_seed):
    """One row per (model, recipe, training): clean, training-range mean (12), held-out mean (4), worst condition."""
    rows = []
    for keys, group in per_seed.groupby(['model', 'recipe', 'training'], sort=False):
        per_run = []
        for _, frame in group.groupby('seed', sort=False):
            clean = frame.loc[frame['family'] == 'clean', 'accuracy_percent'].iloc[0]
            degraded = frame[frame['family'] != 'clean']
            in_range = degraded.loc[~degraded['heldout'].astype(bool), 'accuracy_percent'].mean()
            heldout = degraded.loc[degraded['heldout'].astype(bool), 'accuracy_percent'].mean()
            per_run.append({'clean': clean, 'training_range_mean': in_range, 'heldout_mean': heldout,
                            'worst_condition': degraded['accuracy_percent'].min()})
        per_run = pd.DataFrame(per_run)
        row = dict(zip(['model', 'recipe', 'training'], keys), n_seeds=len(per_run))
        for column in per_run:
            row[column] = per_run[column].mean()
            row[f'{column}_std'] = per_run[column].std() if len(per_run) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


FAMILY_AXES = [('noise', 'Noise level r (× native noise)', 0.0),
               ('broadening', 'Broadening FWHM (cm$^{-1}$)', 0.0),
               ('shift', 'Calibration shift (cm$^{-1}$)', 0.0),
               ('sampling', 'Sampling interval (cm$^{-1}$)', D.base_delta)]


def plot_severity_curves(per_seed, path, title='Accuracy vs. degradation severity'):
    """One line per (model, recipe, training): mean over seeds, error bars = std over seeds."""
    summary = summarize_over_seeds(per_seed)
    series = summary[['model', 'recipe', 'training']].drop_duplicates().values.tolist()
    palette = plt.rcParams['axes.prop_cycle'].by_key()['color']
    model_keys = list(dict.fromkeys((model, recipe) for model, recipe, _ in series))
    colors = {key: palette[i % len(palette)] for i, key in enumerate(model_keys)}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
    for axis, (family, xlabel, clean_x) in zip(axes.flat, FAMILY_AXES):
        for index, (model, recipe, training) in enumerate(series):
            part = summary[(summary['model'] == model) & (summary['recipe'] == recipe) & (summary['training'] == training)]
            clean = part[part['family'] == 'clean']
            rows = part[part['family'] == family].sort_values('severity')
            x = np.r_[clean_x, rows['severity'].to_numpy()]
            y = np.r_[clean['accuracy_mean_percent'].to_numpy(), rows['accuracy_mean_percent'].to_numpy()]
            err = np.nan_to_num(np.r_[clean['accuracy_std_percent'].to_numpy(), rows['accuracy_std_percent'].to_numpy()])
            style = '-' if training == 'clean' else '--'
            axis.errorbar(x, y, yerr=err, fmt=style, marker='o' if training == 'clean' else 's', capsize=3,
                          color=colors[(model, recipe)], linewidth=2, markersize=5,
                          label=f'{model} ({recipe}), {training}')
            heldout = rows[rows['heldout'].astype(bool)]['severity']
            if index == 0 and len(heldout):
                axis.axvline(heldout.iloc[0], color='0.8', linestyle=':', zorder=0)
        axis.set_title(family.capitalize(), loc='left')
        axis.set_xlabel(xlabel)
        axis.set_ylim(0, 100)
        axis.grid(alpha=0.25)
        axis.spines[['top', 'right']].set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel('Test accuracy (%)')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.suptitle(title + ' (dotted line: held-out severity)', y=1.1, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.show()
    plt.close(fig)


def evaluate_extended(run, model_name, recipe_name, checkpoints, data, groups=('grid', 'pure_shift', 'poisson', 'scenario'),
                      results_name=None, file_prefix='extended'):
    """Evaluate several checkpoints on the extended suite of scenarios.py.

    `checkpoints`: {(training, seed): path}. Each condition is built once and every model is tested on it.
    Saves <prefix>_per_seed.csv, <prefix>_conditions.csv and predictions/<prefix>_<training>_seed<seed>.npz.
    """
    specs = S.condition_specs(groups)
    if run.quick_test:
        specs = specs[::15]
    networks = {key: load_model(model_name, path)[0] for key, path in checkpoints.items()}
    predictions = {key: [] for key in networks}
    rows, start = [], time.time()
    for index, spec in enumerate(specs, 1):
        X = S.make(data['X_test'], spec)
        for (training, seed), network in networks.items():
            y_pred = predict(network, X)
            predictions[(training, seed)].append(y_pred)
            rows.append({'model': model_name, 'recipe': recipe_name, 'training': training, 'seed': seed,
                         **{k: spec[k] for k in ('condition', 'group', 'family', 'severity', 'draw')},
                         'accuracy': accuracy_score(data['y_test'], y_pred),
                         'macro_f1': f1_score(data['y_test'], y_pred, average='macro', zero_division=0)})
        if index % 20 == 0 or index == len(specs):
            print(f'  {index}/{len(specs)} conditions ({time.time() - start:.0f}s)')
    out = run.results_dir(results_name)
    frame = pd.DataFrame(rows)
    frame['accuracy_percent'] = 100 * frame['accuracy']
    frame['macro_f1_percent'] = 100 * frame['macro_f1']
    frame.to_csv(out / f'{file_prefix}_per_seed.csv', index=False)
    pd.DataFrame(specs).assign(suite_version=S.SUITE_VERSION).to_csv(out / f'{file_prefix}_conditions.csv', index=False)
    names = np.array([spec['condition'] for spec in specs])
    for (training, seed), preds in predictions.items():
        path = out / 'predictions' / f'{file_prefix}_{training}_seed{seed}.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, predictions=np.stack(preds).astype(np.int16),
                            y_test=data['y_test'].astype(np.int16), conditions=names)
    del networks
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return frame


def train_family_variants(run, model_name, recipe_name, seeds, data, splits, clean_ckpts, conditions):
    """Single-family and leave-one-family-out degradation-aware training (same recipe, restricted families).

    Each variant starts from the clean checkpoints. Tested on the 17 standard conditions and the scenarios.
    Saves family_training_per_seed.csv and family_scen_per_seed.csv (scenarios).
    """
    standard, extended_ckpts = [], {}
    for name, families in FAMILY_TRAINING.items():
        ckpts = {}
        for seed in seeds:
            print(f'--- {name} ({", ".join(families)}), seed {seed}')
            ckpts[seed] = train_degaware(run, model_name, seed, data, splits, clean_ckpts[seed],
                                         out_name=f'fam_{name}', families=families)
            extended_ckpts[(f'fam_{name}', seed)] = ckpts[seed]
        standard.append(evaluate_checkpoints(run, model_name, recipe_name, f'fam_{name}', ckpts, conditions, data))
    standard = pd.concat(standard, ignore_index=True)
    standard.to_csv(run.results_dir() / 'family_training_per_seed.csv', index=False)
    print('Testing the family-trained models on the real-life scenarios ...')
    scenarios = evaluate_extended(run, model_name, recipe_name, extended_ckpts, data, groups=('scenario',),
                                  file_prefix='family_scen')
    return standard, scenarios


def pooling_weight_maps(run, model_name, checkpoints, data, shift_points=16):
    """RamanConformer only: mean attention-pooling weight of each of the 125 segments, per class.

    Computed on the clean test spectra and on the same spectra moved by +shift_points points
    (16 points = 22.6 cm^-1 = two segments, so a map that follows the peaks moves by two segments; this is
    beyond the training range and only used to read the mechanism). Saves pooling_weights.npz.
    """
    shifted = S.pure_shift(data['X_test'], shift_points, seed=0, sign=1)
    y = data['y_test']
    maps = {'clean': [], 'shifted': []}
    keys = []
    for (training, seed), path in checkpoints.items():
        network, _ = load_model(model_name, path)
        network.eval()
        for name, X in [('clean', data['X_test']), ('shifted', shifted)]:
            weights = []
            with torch.no_grad():
                for start in range(0, len(X), 256):
                    batch = torch.from_numpy(X[start:start + 256]).float().unsqueeze(1).to(DEVICE)
                    weights.append(network(batch, return_pool_weights=True)[1].cpu().numpy())
            weights = np.concatenate(weights)
            maps[name].append(np.stack([weights[y == c].mean(axis=0) for c in range(NUM_CLASSES)]))
        keys.append(f'{training}_seed{seed}')
        del network
    n_segments = maps['clean'][0].shape[1]
    centres = D.nu[np.minimum(np.arange(n_segments) * (len(D.nu) // n_segments), len(D.nu) - 1)]
    path = run.results_dir() / 'pooling_weights.npz'
    np.savez_compressed(path, keys=np.array(keys), clean=np.stack(maps['clean']), shifted=np.stack(maps['shifted']),
                        segment_centre_cm=centres, shift_cm=shift_points * D.base_delta)
    print('Saved', path)
    return path


# ---------------------------------------------------------------------------------------------
# Released Bacteria-ID checkpoint (Experiments 1 and 2)
# ---------------------------------------------------------------------------------------------
def get_released_checkpoint(run):
    """Clone the public Bacteria-ID repo (for its released finetuned_model.ckpt); returns the checkpoint path."""
    import subprocess
    destination = run.scratch / 'bacteria-ID'
    if not (destination / 'finetuned_model.ckpt').exists():
        if destination.exists():
            shutil.rmtree(destination)
        subprocess.run(['git', 'clone', '-q', '--depth', '1', BACTERIA_ID_URL, str(destination)], check=True)
    return destination / 'finetuned_model.ckpt'


def check_released_reproduces_experiment1(released_frame, tolerance_pp=0.5):
    """The released checkpoint on the 17 conditions must match the committed Experiment 1 results."""
    legacy = pd.read_csv(LEGACY_EXPERIMENT1_CSV)
    check = legacy[['condition', 'accuracy_percent']].merge(
        released_frame[['condition', 'accuracy_percent']], on='condition', suffixes=('_experiment1', '_this_run'))
    check['difference_pp'] = check['accuracy_percent_this_run'] - check['accuracy_percent_experiment1']
    largest = check['difference_pp'].abs().max()
    print(f'Largest difference from the committed Experiment 1 results: {largest:.3f} percentage points')
    if len(check) != len(released_frame) or largest > tolerance_pp:
        raise RuntimeError('The released checkpoint does not reproduce Experiment 1: the data or degradations.py differ.')
    return check


# ---------------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------------
def export_results(runs, name=None):
    """Zip the results/ folder of one run (or of several runs, into one zip called <name>_results.zip).

    Unzipped at the root of the repo, the zip creates results/<run name>/ for every run."""
    runs = runs if isinstance(runs, (list, tuple)) else [runs]
    quick = any(r.quick_test for r in runs)
    if len(runs) == 1 and name is None:
        bundle_root, zip_name = runs[0].root, runs[0].name
    else:
        zip_name = (name or 'results') + ('_quicktest' if quick else '')
        bundle_root = runs[0].root.parent / zip_name
        if (bundle_root / 'results').exists():
            shutil.rmtree(bundle_root / 'results')
        for r in runs:
            shutil.copytree(r.root / 'results', bundle_root / 'results', dirs_exist_ok=True)
    archive = shutil.make_archive(str(bundle_root / f'{zip_name}_results'), 'zip', root_dir=bundle_root, base_dir='results')
    print('Files in the zip:')
    for path in sorted((bundle_root / 'results').rglob('*')):
        if path.is_file():
            print('  ', path.relative_to(bundle_root).as_posix())
    where = {'kaggle': "the Output tab of this notebook's saved version",
             'colab': f'your Google Drive: {bundle_root}',
             'local': str(bundle_root)}[runs[0].env]
    print()
    print(f'ZIP READY: {Path(archive).name}')
    print(f'Find it in {where}.')
    if quick:
        print('QUICK_TEST was on: these numbers only show that the pipeline runs. Do not use them.')
    return archive
