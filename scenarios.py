"""Extended test suite for the corrected study (frozen before any model was evaluated on it).

``degradations.py`` defines the original 17 test conditions (Experiments 1-9). This file adds the
conditions needed for the analyses planned in the correction, without changing the original ones:

* ``grid``        Finer severity grids for the four families, including severities beyond the held-out
                  level (accuracy-vs-severity curves, area under the curve, tolerance thresholds).
* ``pure_shift``  Calibration shift by a whole number of points, so the spectrum is moved without the
                  smoothing that linear interpolation adds (separates shift from smoothing).
* ``poisson``     Signal-dependent (Poisson) noise, matched in average strength to the Gaussian levels,
                  closer to how a real detector behaves.
* ``scenario``    Named real-life acquisition profiles combining several degradations, applied in
                  physical order (optics broadening -> calibration shift -> detector sampling -> noise)
                  and renormalized once at the end.

Random degradations (noise, shift, Poisson, scenarios) are drawn with three test seeds, so the test's
own randomness can enter the confidence intervals. Seed 123 is the seed of the original 17 conditions.

Physical anchors used for the scenarios (from manufacturer specifications and the Raman literature):
* Handheld 785 nm Raman analyzers specify 8-15 cm^-1 resolution (FWHM): Thermo TruScan RM/G3 8-10.5,
  Bruker BRAVO 10-12, Metrohm Mira M-3 13-15.
* Handheld laser wavelength tolerance +/-0.5 nm, about 8 cm^-1 of Raman shift at 785 nm; portable devices
  with a built-in reference channel keep about +/-2 cm^-1.
* Single-cell Raman SNR scales with sqrt(power x time) (shot noise), so adding noise of r x the native level
  to the 2 s test spectra is equivalent to an exposure of 2 s / (1 + r^2).

The suite is fixed by SUITE_VERSION. Do not change existing conditions; add new ones under a new version.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

import degradations as D

SUITE_VERSION = 'v1-2026-11-25'
DRAW_SEEDS = (123, 124, 125)          # 123 = seed of the original 17 conditions
TEST_EXPOSURE_S = 2.0                 # exposure of the Bacteria-ID test spectra (Ho et al., Methods)
WINDOW_CM = D.NU_MAX - D.NU_MIN       # 1410.4 cm^-1 spectral window of the data

GRID = {
    'noise': [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],                 # r, x native noise
    'broadening': [2, 4, 6, 8, 10, 12, 15, 18, 24, 30],                            # added FWHM, cm^-1
    'shift': [1, 2, 3, 5, 7.5, 10, 12.5, 15, 20, 25],                              # cm^-1, linear interpolation
    'sampling': [round(b * D.base_delta, 2) for b in (2, 3, 4, 6, 8, 10, 12, 16, 20)],   # whole blocks of points
}
PURE_SHIFT_POINTS = [1, 2, 3, 4, 5, 7, 9, 11, 14, 18]       # whole points (1 point = 1.41 cm^-1)
POISSON_LEVELS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]             # same average strength as Gaussian r

# Named real-life profiles: (broadening FWHM cm^-1, |shift| cm^-1, sampling interval cm^-1, noise r)
SCENARIOS = {
    'fast_acquisition': dict(
        broadening=0, shift=0, sampling=0, noise=2.0,
        description='Benchtop instrument, exposure cut from 2 s to 0.4 s (noise only)'),
    'handheld_calibrated': dict(
        broadening=10, shift=2, sampling=5.65, noise=1.0,
        description='Handheld analyzer (10 cm^-1 resolution) with reference-channel calibration (+/-2 cm^-1), '
                    'coarser pixels, 1 s exposure'),
    'handheld_uncalibrated': dict(
        broadening=10, shift=8, sampling=5.65, noise=1.0,
        description='Same handheld analyzer without recalibration: +/-0.5 nm laser tolerance = 8 cm^-1 shift'),
    'low_cost_device': dict(
        broadening=15, shift=8, sampling=11.29, noise=2.0,
        description='Low-cost device at the worst handheld resolution (15 cm^-1), very coarse pixels, '
                    'uncalibrated, 0.4 s exposure'),
    'beyond_specification': dict(
        broadening=18, shift=15, sampling=16.94, noise=3.0,
        description='All four degradations at the held-out severities (beyond typical handheld specifications)'),
}

_median_intensity = None


def init(X_finetune):
    """Set the noise units from the fine-tuning spectra (same source as Experiment 1)."""
    global _median_intensity
    D.init_noise_level(X_finetune)
    _median_intensity = float(np.median(X_finetune))
    return D.sigma0, _median_intensity


# ---------------------------------------------------------------------------------------------------
# Operators. The *_raw versions do not renormalize (used inside scenarios, renormalized once at the end).
# ---------------------------------------------------------------------------------------------------
def _signs(n, rng):
    return rng.choice([-1, 1], size=n)


def _broaden_raw(X, fwhm_cm):
    if fwhm_cm <= 0:
        return X.astype(np.float32)
    return gaussian_filter1d(X, sigma=fwhm_cm / 2.3548 / D.base_delta, axis=1, mode='nearest').astype(np.float32)


def _shift_raw(X, shift_cm, rng):
    # Same operation as degradations.shift_spectra: x(nu - delta), linear interpolation, random sign
    if shift_cm == 0:
        return X.astype(np.float32)
    signs = _signs(len(X), rng)
    Y = np.empty_like(X, dtype=np.float32)
    for i, row in enumerate(X):
        Y[i] = np.interp(D.nu - signs[i] * shift_cm, D.nu, row, left=row[0], right=row[-1])
    return Y


def _sample_raw(X, interval_cm):
    # Same operation as degradations.resample_coarse, without the renormalization
    block = max(1, int(round(interval_cm / D.base_delta)))
    if block == 1:
        return X.astype(np.float32)
    usable = (X.shape[1] // block) * block
    coarse = X[:, :usable].reshape(len(X), usable // block, block).mean(axis=2)
    centers = D.nu[:usable].reshape(usable // block, block).mean(axis=1)
    Y = np.empty_like(X, dtype=np.float32)
    for i, row in enumerate(coarse):
        Y[i] = np.interp(D.nu, centers, row, left=row[0], right=row[-1])
    return Y


def _noise_raw(X, r, rng):
    if r == 0:
        return X.astype(np.float32)
    if D.sigma0 is None:
        raise RuntimeError('Call scenarios.init(X_finetune) first.')
    return (X + rng.normal(0, r * D.sigma0, size=X.shape)).astype(np.float32)


def pure_shift(X, points, seed, sign=None):
    """Move each spectrum by a whole number of points; edges are filled with the end value.

    The direction is random per spectrum (as in degradations.shift_spectra) unless `sign` is +1 or -1."""
    rng = np.random.default_rng(seed)
    signs = _signs(len(X), rng) if sign is None else np.full(len(X), sign)
    Y = np.empty_like(X, dtype=np.float32)
    for i, row in enumerate(X):
        k = int(signs[i] * points)
        if k > 0:
            Y[i, k:], Y[i, :k] = row[:-k], row[0]
        elif k < 0:
            Y[i, :k], Y[i, k:] = row[-k:], row[-1]
        else:
            Y[i] = row
    return D.renorm_per_spectrum(Y)


def poisson_noise(X, r, seed):
    """Photon-counting noise: variance proportional to intensity, scaled so that at the median intensity
    its standard deviation equals r x the native noise (the same strength as Gaussian level r)."""
    if _median_intensity is None:
        raise RuntimeError('Call scenarios.init(X_finetune) first.')
    rng = np.random.default_rng(seed)
    counts_per_unit = _median_intensity / (r * D.sigma0) ** 2
    Y = rng.poisson(np.clip(X, 0, None) * counts_per_unit) / counts_per_unit
    return D.renorm_per_spectrum(Y.astype(np.float32))


def scenario(X, profile, seed):
    rng = np.random.default_rng(seed)
    Y = _broaden_raw(X, profile['broadening'])
    Y = _shift_raw(Y, profile['shift'], rng)
    Y = _sample_raw(Y, profile['sampling'])
    Y = _noise_raw(Y, profile['noise'], rng)
    return D.renorm_per_spectrum(Y)


# ---------------------------------------------------------------------------------------------------
# Physical meaning of a severity
# ---------------------------------------------------------------------------------------------------
def exposure_for_noise(r):
    return TEST_EXPOSURE_S / (1 + r ** 2)


def describe(family, severity):
    if family in ('noise', 'poisson'):
        return f'equivalent exposure {exposure_for_noise(severity):.2g} s instead of {TEST_EXPOSURE_S:g} s'
    if family == 'broadening':
        return f'{severity:g} cm^-1 extra line width (handheld analyzers: 8-15 cm^-1 resolution)'
    if family in ('shift', 'pure_shift'):
        cm = severity * D.base_delta if family == 'pure_shift' else severity
        return f'calibration error {cm:.1f} cm^-1 (= {cm * 785 ** 2 / 1e7:.2f} nm laser drift at 785 nm)'
    if family == 'sampling':
        return f'{severity:.1f} cm^-1 per pixel (about {WINDOW_CM / severity:.0f} pixels over this window)'
    return SCENARIOS[severity]['description'] if severity in SCENARIOS else ''


# ---------------------------------------------------------------------------------------------------
# The suite
# ---------------------------------------------------------------------------------------------------
def condition_specs(groups=('grid', 'pure_shift', 'poisson', 'scenario')):
    """All conditions as small dicts (no data), in a fixed order."""
    specs = []
    if 'grid' in groups:
        for family, severities in GRID.items():
            random_family = family in ('noise', 'shift')
            for severity in severities:
                for draw in (DRAW_SEEDS if random_family else DRAW_SEEDS[:1]):
                    specs.append(dict(group='grid', family=family, severity=float(severity), draw=draw))
    if 'pure_shift' in groups:
        for points in PURE_SHIFT_POINTS:
            for draw in DRAW_SEEDS:
                specs.append(dict(group='pure_shift', family='pure_shift', severity=float(points), draw=draw))
    if 'poisson' in groups:
        for r in POISSON_LEVELS:
            for draw in DRAW_SEEDS:
                specs.append(dict(group='poisson', family='poisson', severity=float(r), draw=draw))
    if 'scenario' in groups:
        for name in SCENARIOS:
            for draw in DRAW_SEEDS:
                specs.append(dict(group='scenario', family='scenario', severity=name, draw=draw))
    for spec in specs:
        severity = spec['severity']
        label = f'{severity:g}' if isinstance(severity, float) else severity
        spec['condition'] = f"{spec['group']}:{spec['family']}_{label}@{spec['draw']}"
        spec['physical'] = describe(spec['family'], severity)
    return specs


def make(X, spec):
    """Build the degraded copy of X for one condition."""
    family, severity, draw = spec['family'], spec['severity'], spec['draw']
    if spec['group'] == 'grid':
        if family == 'noise':
            return D.add_noise(X, severity, seed=draw)
        if family == 'broadening':
            return D.broaden(X, severity)
        if family == 'shift':
            return D.shift_spectra(X, severity, seed=draw)
        if family == 'sampling':
            return D.resample_coarse(X, severity)
    if family == 'pure_shift':
        return pure_shift(X, int(severity), seed=draw)
    if family == 'poisson':
        return poisson_noise(X, severity, seed=draw)
    if family == 'scenario':
        return scenario(X, SCENARIOS[severity], seed=draw)
    raise ValueError(spec)
