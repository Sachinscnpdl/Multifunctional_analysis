"""Target transforms used by the FuncGPT regression suites."""

from __future__ import annotations

import numpy as np

DIELECTRIC_LOG_OFFSET = 1e-3
PIEZO_ZERO_THRESHOLD = 1e-3
FERRO_POLARIZATION_OFFSET = 1.0


def transform_target(y, target: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if target in ["eps_total_avg", "eps_electronic_avg"]:
        return np.log10(np.where(y <= 0, np.nan, y))
    if target == "eps_ionic_avg":
        return np.log10(np.where(y < 0, np.nan, y) + DIELECTRIC_LOG_OFFSET)
    if target == "e_ij_max":
        return np.log10(np.where(y < PIEZO_ZERO_THRESHOLD, 0.0, y) + PIEZO_ZERO_THRESHOLD)
    if target == "polarization_uC_cm2":
        return np.log10(np.where(y < 0, np.nan, y) + FERRO_POLARIZATION_OFFSET)
    if target == "energy_diff_eV_atom":
        return np.sign(y) * np.log1p(np.abs(y))
    return y


def inverse_transform_target(y_trans, target: str) -> np.ndarray:
    y_trans = np.asarray(y_trans, dtype=float)
    if target in ["eps_total_avg", "eps_electronic_avg"]:
        return 10.0**y_trans
    if target == "eps_ionic_avg":
        return np.clip((10.0**y_trans) - DIELECTRIC_LOG_OFFSET, 0.0, None)
    if target == "e_ij_max":
        return np.clip((10.0**y_trans) - PIEZO_ZERO_THRESHOLD, 0.0, None)
    if target == "polarization_uC_cm2":
        return np.clip((10.0**y_trans) - FERRO_POLARIZATION_OFFSET, 0.0, None)
    if target == "energy_diff_eV_atom":
        return np.sign(y_trans) * np.expm1(np.abs(y_trans))
    return y_trans
