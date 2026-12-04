"""Shared acquisition-degradation simulator: noise, broadening, calibration shift and coarse sampling.

The functions below are copied unchanged from ``archive/experiment1_2_released_baseline.ipynb``
(Ishimwe Karekezi Guy Gael): the "Degradation functions" cell and the
"degradation-aware dataset" cell. They are collected here so that every experiment
applies exactly the same degradations and results stay comparable with
Experiments 1 and 2. If you change anything here, Experiments 1 and 2 must be re-run.

Usage::

    import degradations as D

    D.init_noise_level(X_finetune)        # once, before add_noise (sets sigma0)
    for cond in D.test_conditions(X_test):
        # cond = {"condition", "family", "severity", "heldout", "X"}
        ...

    train_ds = D.DegradationAwareDataset(X_train, y_train, p_clean=0.5, seed=123)
    # Use num_workers=0 with this dataset: it keeps one NumPy generator, and
    # DataLoader workers would each receive an identical copy of it.
"""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Wavenumber axis (cm^-1), assumed uniform over the 1000 points
# ---------------------------------------------------------------------------
NU_MIN = 381.98
NU_MAX = 1792.4
N_POINTS = 1000
nu = np.linspace(NU_MIN, NU_MAX, N_POINTS)
base_delta = (NU_MAX - NU_MIN) / (N_POINTS - 1)

# ---------------------------------------------------------------------------
# Evaluation protocol used in Experiments 1 and 2
# ---------------------------------------------------------------------------
TEST_SEED = 123

# (family, training-range severities, held-out severity)
DEGRADATION_PLAN = [
    ("noise", [0.5, 1.0, 2.0], 3.0),
    ("broadening", [4, 8, 12], 18),
    ("shift", [2, 5, 10], 15),
    ("sampling", [2.8, 5.6, 11.3], 16.9),
]

# Native noise level estimated on X_finetune in Experiment 1 (for checking only)
EXPECTED_SIGMA0 = 0.09654345727052473

sigma0 = None


def renorm_per_spectrum(X):
    X = X.astype(np.float32)
    mn = X.min(axis=1, keepdims=True)
    mx = X.max(axis=1, keepdims=True)
    return (X - mn) / (mx - mn + 1e-8)


def estimate_native_noise(X_train):
    diffs = np.diff(X_train, axis=1)
    med = np.median(diffs, axis=1, keepdims=True)
    mad = np.median(np.abs(diffs - med), axis=1)
    sigma = 1.4826 * mad / np.sqrt(2)
    return float(np.median(sigma))


def init_noise_level(X_finetune):
    """Set sigma0 from the fine-tuning spectra, exactly as in Experiment 1."""
    global sigma0
    sigma0 = estimate_native_noise(X_finetune)
    return sigma0


def add_noise(X, r, seed=123):
    if sigma0 is None:
        raise RuntimeError("Call degradations.init_noise_level(X_finetune) before add_noise().")
    rng = np.random.default_rng(seed)
    Y = X + rng.normal(0, r * sigma0, size=X.shape).astype(np.float32)
    return renorm_per_spectrum(Y)


def broaden(X, fwhm_cm):
    sigma_cm = fwhm_cm / 2.3548
    sigma_pts = sigma_cm / base_delta
    Y = gaussian_filter1d(X, sigma=sigma_pts, axis=1, mode="nearest")
    return renorm_per_spectrum(Y)


def shift_spectra(X, shift_cm, seed=123):
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=X.shape[0])
    Y = np.empty_like(X, dtype=np.float32)

    for i, row in enumerate(X):
        delta = signs[i] * shift_cm
        Y[i] = np.interp(nu - delta, nu, row, left=row[0], right=row[-1])

    return renorm_per_spectrum(Y)


def resample_coarse(X, interval_cm):
    block = max(1, int(round(interval_cm / base_delta)))
    usable = (X.shape[1] // block) * block

    X_trim = X[:, :usable]
    coarse = X_trim.reshape(X.shape[0], usable // block, block).mean(axis=2)

    centers = nu[:usable].reshape(usable // block, block).mean(axis=1)
    Y = np.empty_like(X, dtype=np.float32)

    for i, row in enumerate(coarse):
        Y[i] = np.interp(nu, centers, row, left=row[0], right=row[-1])

    return renorm_per_spectrum(Y)


def apply_degradation(X, family, severity, seed=TEST_SEED):
    """Apply one degradation family the same way the Experiment 1 loop does."""
    if family == "noise":
        return add_noise(X, severity, seed=seed)
    if family == "broadening":
        return broaden(X, severity)
    if family == "shift":
        return shift_spectra(X, severity, seed=seed)
    if family == "sampling":
        return resample_coarse(X, severity)
    raise ValueError(f"Unknown degradation family: {family}")


def test_conditions(X_test):
    """Clean + 16 degraded test sets, in the same order and naming as Experiment 1."""
    conditions = [{"condition": "clean", "family": "clean", "severity": 0.0,
                   "heldout": False, "X": X_test}]
    for family, train_range_severities, heldout_severity in DEGRADATION_PLAN:
        for sev in train_range_severities + [heldout_severity]:
            conditions.append({
                "condition": f"{family}_{sev}",
                "family": family,
                "severity": float(sev),
                "heldout": sev == heldout_severity,
                "X": apply_degradation(X_test, family, sev, seed=TEST_SEED),
            })
    return conditions


# ---------------------------------------------------------------------------
# Training-time augmentation used in Experiment 2
# ---------------------------------------------------------------------------
class DegradationAwareDataset(Dataset):
    def __init__(self, X, y, p_clean=0.5, seed=123):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.p_clean = p_clean
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def random_degrade(self, x):
        family = self.rng.choice(["noise", "broadening", "shift", "sampling"])

        x_batch = x[None, :]

        if family == "noise":
            severity = self.rng.uniform(0.5, 2.0)
            return add_noise(x_batch, severity, seed=int(self.rng.integers(1_000_000)))[0]

        if family == "broadening":
            severity = self.rng.uniform(4, 12)
            return broaden(x_batch, severity)[0]

        if family == "shift":
            severity = self.rng.uniform(2, 10)
            return shift_spectra(x_batch, severity, seed=int(self.rng.integers(1_000_000)))[0]

        if family == "sampling":
            severity = self.rng.uniform(2.8, 11.3)
            return resample_coarse(x_batch, severity)[0]

    def __getitem__(self, idx):
        x = self.X[idx].copy()
        y = self.y[idx]

        if self.rng.random() > self.p_clean:
            x = self.random_degrade(x)

        x = torch.from_numpy(x).float().unsqueeze(0)
        y = torch.tensor(y).long()

        return x, y
