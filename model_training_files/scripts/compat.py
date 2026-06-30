"""Compatibility classes for notebook-trained FuncGPT joblib bundles.

The training notebook serialized several custom classes from ``__main__``.
Joblib therefore needs classes with the same names to exist when the bundles are
loaded.  These lightweight definitions implement the inference-time methods
used by the saved models and register themselves on ``sys.modules["__main__"]``.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


_ORIGINAL_BIT_GENERATOR_CTOR = None


def _bit_generator_name(value: Any) -> Any:
    if isinstance(value, type):
        return value.__name__
    if not isinstance(value, str) and hasattr(value, "__name__"):
        return value.__name__
    return value


def _is_bit_generator_instance(value: Any) -> bool:
    return hasattr(value, "state") and value.__class__.__module__.startswith("numpy.random")


class _BitGeneratorProxy:
    def __init__(self, bit_generator_name: Any = "MT19937") -> None:
        name = _bit_generator_name(bit_generator_name)
        import numpy.random._pickle as random_pickle
        cls = random_pickle.BitGenerators.get(name)
        if cls is not None:
            self.bit_generator = cls()
        else:
            orig = _ORIGINAL_BIT_GENERATOR_CTOR
            if orig is not None:
                self.bit_generator = orig(name)
            else:
                raise RuntimeError("Original __bit_generator_ctor not available")

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, (tuple, list)) and state:
            state = state[0]
        if isinstance(state, dict):
            try:
                self.bit_generator.__setstate__(state)
            except Exception:
                try:
                    self.bit_generator.state = state
                except Exception:
                    pass


def bit_generator_ctor(bit_generator_name="MT19937"):
    if isinstance(bit_generator_name, type):
        return _BitGeneratorProxy(bit_generator_name)
    name = _bit_generator_name(bit_generator_name)
    import numpy.random._pickle as random_pickle
    if name in random_pickle.BitGenerators:
        return random_pickle.BitGenerators[name]()
    orig = _ORIGINAL_BIT_GENERATOR_CTOR
    if orig is not None:
        return orig(name)
    raise RuntimeError("Original __bit_generator_ctor not available")


def generator_ctor(bit_generator_name="MT19937", bit_generator_ctor=bit_generator_ctor):
    if isinstance(bit_generator_name, _BitGeneratorProxy):
        import numpy.random._pickle as random_pickle
        return random_pickle.Generator(bit_generator_name.bit_generator)
    if isinstance(bit_generator_ctor, _BitGeneratorProxy):
        import numpy.random._pickle as random_pickle
        return random_pickle.Generator(bit_generator_ctor.bit_generator)
    if _is_bit_generator_instance(bit_generator_name):
        import numpy.random._pickle as random_pickle
        return random_pickle.Generator(bit_generator_name)
    if _is_bit_generator_instance(bit_generator_ctor):
        import numpy.random._pickle as random_pickle
        return random_pickle.Generator(bit_generator_ctor)
    name = _bit_generator_name(bit_generator_name)
    ctor = bit_generator_ctor if callable(bit_generator_ctor) else bit_generator_ctor
    if not callable(ctor):
        ctor = bit_generator_ctor
    import numpy.random._pickle as random_pickle
    return random_pickle.Generator(ctor(name))


def randomstate_ctor(bit_generator_name="MT19937", bit_generator_ctor=bit_generator_ctor):
    if isinstance(bit_generator_name, _BitGeneratorProxy):
        import numpy.random._pickle as random_pickle
        return random_pickle.RandomState(bit_generator_name.bit_generator)
    if isinstance(bit_generator_ctor, _BitGeneratorProxy):
        import numpy.random._pickle as random_pickle
        return random_pickle.RandomState(bit_generator_ctor.bit_generator)
    if _is_bit_generator_instance(bit_generator_name):
        import numpy.random._pickle as random_pickle
        return random_pickle.RandomState(bit_generator_name)
    if _is_bit_generator_instance(bit_generator_ctor):
        import numpy.random._pickle as random_pickle
        return random_pickle.RandomState(bit_generator_ctor)
    name = _bit_generator_name(bit_generator_name)
    ctor = bit_generator_ctor if callable(bit_generator_ctor) else bit_generator_ctor
    if not callable(ctor):
        ctor = bit_generator_ctor
    import numpy.random._pickle as random_pickle
    return random_pickle.RandomState(ctor(name))


def patch_numpy_random_pickle() -> None:
    """Accept NumPy BitGenerator class objects in older notebook joblib bundles."""
    global _ORIGINAL_BIT_GENERATOR_CTOR

    try:
        import numpy.random._pickle as random_pickle
    except Exception:
        return

    original = getattr(random_pickle, "__bit_generator_ctor", None)
    if original is None or getattr(original, "_funcgpt_patched", False):
        return

    _ORIGINAL_BIT_GENERATOR_CTOR = original

    bit_generator_ctor._funcgpt_patched = True
    generator_ctor._funcgpt_patched = True
    randomstate_ctor._funcgpt_patched = True
    random_pickle.__bit_generator_ctor = bit_generator_ctor
    random_pickle.__generator_ctor = generator_ctor
    random_pickle.__randomstate_ctor = randomstate_ctor



def deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.columns.duplicated().any():
        return df.loc[:, ~df.columns.duplicated()].copy()
    return df


class TargetAwareCompressor:
    """Inference-compatible version of the notebook feature compressor."""

    @staticmethod
    def _to_numeric(X: pd.DataFrame) -> pd.DataFrame:
        X = deduplicate_columns(X)
        return X.apply(lambda s: pd.to_numeric(s, errors="coerce").astype(float))

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = self._to_numeric(X.copy())
        for c in getattr(self, "columns_in_", []):
            if c not in X.columns:
                X[c] = np.nan
        columns_in = list(getattr(self, "columns_in_", X.columns))
        X = X[columns_in]

        cols_miss = list(getattr(self, "cols_miss_", columns_in))
        for c in cols_miss:
            if c not in X.columns:
                X[c] = np.nan
        Xi = self.imputer.transform(X[cols_miss])
        Xv = self.var.transform(Xi)
        selected_idx = getattr(self, "selected_idx_", None)
        if selected_idx is None:
            selected_features = list(getattr(self, "selected_features_", []))
            cols_var = list(getattr(self, "cols_var_", []))
            idx_map = {c: i for i, c in enumerate(cols_var)}
            selected_idx = np.asarray([idx_map[c] for c in selected_features if c in idx_map], dtype=int)
        Xsel = Xv[:, selected_idx].astype(np.float32)
        if getattr(self, "scale", False):
            Xsel = self.scaler.transform(Xsel).astype(np.float32)
        reducer = getattr(self, "reducer", None)
        if reducer is not None:
            Xsel = reducer.transform(Xsel).astype(np.float32)
        return np.nan_to_num(Xsel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def fit_transform(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> np.ndarray:
        raise RuntimeError("FuncGPT inference compressors are loaded pre-fitted; fit_transform is disabled.")


class FeatureFamilySelectorCompressor(TargetAwareCompressor):
    pass


class StackingEnsemble:
    def predict(self, preds: Dict[str, np.ndarray]) -> np.ndarray:
        if getattr(self, "model", None) is None:
            raise RuntimeError("StackingEnsemble has no fitted model.")
        X = np.column_stack([np.asarray(preds[n], dtype=float) for n in self.names])
        return self.model.predict(X)

    def weights(self) -> Dict[str, float]:
        if getattr(self, "model", None) is None:
            return {}
        return {n: float(w) for n, w in zip(self.names, self.model.coef_)}


class PositiveStackingEnsemble:
    def predict(self, preds: Dict[str, np.ndarray]) -> np.ndarray:
        if getattr(self, "model", None) is None:
            raise RuntimeError("PositiveStackingEnsemble has no fitted model.")
        X = np.column_stack([np.asarray(preds[n], dtype=float) for n in self.names])
        return self.model.predict(X)

    def weights(self) -> Dict[str, float]:
        if getattr(self, "model", None) is None:
            return {}
        out = {n: float(w) for n, w in zip(self.names, self.model.coef_)}
        out["intercept"] = float(getattr(self, "intercept_", 0.0))
        return out


class TailGateMetaCalibrator:
    def _tail_prob_features(self, X: np.ndarray):
        cols = []
        mats = []
        for name, clf in getattr(self, "classifiers_", {}).items():
            try:
                if hasattr(clf, "predict_proba"):
                    p = clf.predict_proba(X)[:, 1]
                else:
                    p = clf.predict(X).astype(float)
                cols.append(f"p_{name}")
                mats.append(np.clip(np.asarray(p, dtype=float), 0.0, 1.0))
            except Exception:
                continue
        if not mats:
            return [], np.empty((X.shape[0], 0), dtype=float)
        return cols, np.column_stack(mats)

    def _make_meta_features(self, X: np.ndarray, base_pred_t: np.ndarray) -> np.ndarray:
        base = np.asarray(base_pred_t, dtype=float).reshape(-1)
        names, probs = self._tail_prob_features(X)
        feats = [base, base**2, np.tanh(base)]
        feat_names = ["base", "base_sq", "tanh_base"]
        if probs.shape[1]:
            for j, nm in enumerate(names):
                p = probs[:, j]
                feats.append(p)
                feats.append(base * p)
                qkey = nm.replace("p_q", "q")
                qt = getattr(self, "thresholds_trans_", {}).get(qkey, float(np.nanmedian(base)))
                feats.append(np.maximum(base, qt) * p)
                feat_names.extend([nm, f"base_x_{nm}", f"lift_x_{nm}"])
        self.feature_names_ = feat_names
        return np.nan_to_num(np.column_stack(feats), nan=0.0, posinf=0.0, neginf=0.0)

    def predict(self, X: np.ndarray, base_pred_t: np.ndarray) -> np.ndarray:
        base = np.asarray(base_pred_t, dtype=float).reshape(-1)
        if not getattr(self, "fitted_", False) or getattr(self, "meta_", None) is None:
            return base
        try:
            pred = np.asarray(self.meta_.predict(self._make_meta_features(X, base)), dtype=float).reshape(-1)
            lo = np.minimum(base, np.nanpercentile(base, 1)) - 0.75
            hi = np.maximum(base, np.nanpercentile(base, 99)) + 0.95
            return np.clip(pred, lo, hi)
        except Exception:
            return base


class OrdinalRegimeCalibratedMoE:
    def _predict_proba(self, clf: Any, X: np.ndarray, fallback: float) -> np.ndarray:
        if clf is None:
            return np.full(X.shape[0], float(fallback), dtype=float)
        try:
            p = clf.predict_proba(X)
            if getattr(p, "ndim", 1) == 2 and p.shape[1] > 1:
                return np.asarray(p[:, 1], dtype=float)
        except Exception:
            pass
        try:
            return np.asarray(clf.predict(X), dtype=float)
        except Exception:
            return np.full(X.shape[0], float(fallback), dtype=float)

    def _predict_original_uncalibrated(self, X: np.ndarray) -> np.ndarray:
        from .transforms import inverse_transform_target

        X = np.asarray(X, dtype=float)
        regs = self.regressors_
        pg = inverse_transform_target(np.asarray(regs["global"].predict(X), dtype=float), self.target)
        pb = inverse_transform_target(np.asarray(regs["bulk"].predict(X), dtype=float), self.target)
        ph = inverse_transform_target(np.asarray(regs["high"].predict(X), dtype=float), self.target)
        pt = inverse_transform_target(np.asarray(regs["top"].predict(X), dtype=float), self.target)
        p75 = np.clip(self._predict_proba(self.classifiers_.get("q75"), X, 0.25), 0.0, 1.0)
        p90 = np.clip(self._predict_proba(self.classifiers_.get("q90"), X, 0.10), 0.0, 1.0)
        p95 = np.clip(self._predict_proba(self.classifiers_.get("q95"), X, 0.05), 0.0, 1.0)
        p90 = np.minimum(p90, p75)
        p95 = np.minimum(p95, p90)
        w_bulk = np.clip(1.0 - p75, 0.0, 1.0)
        w_high = np.clip(p75 - p90, 0.0, 1.0)
        w_top = np.clip(p90, 0.0, 1.0)
        local = w_bulk * pb + w_high * ph + w_top * pt
        lift_strength = 0.18 if self.target == "e_ij_max" else (0.12 if self.target == "eps_ionic_avg" else 0.08)
        local = local * (1.0 + lift_strength * p95)
        alpha = 0.74 if self.target == "e_ij_max" else (0.64 if self.target == "eps_ionic_avg" else 0.58)
        raw = (1.0 - alpha) * pg + alpha * local
        return np.clip(raw, getattr(self, "raw_lo_", 0.0), getattr(self, "raw_hi_", np.inf))

    def predict(self, X: np.ndarray) -> np.ndarray:
        from .transforms import transform_target

        if not getattr(self, "used_", False):
            raise RuntimeError("OrdinalRegimeCalibratedMoE is not fitted.")
        raw = self._predict_original_uncalibrated(X)
        if getattr(self, "iso_", None) is not None:
            try:
                raw = self.iso_.predict(raw)
            except Exception:
                pass
        raw = np.clip(raw, 0.0, getattr(self, "raw_hi_", np.inf))
        return transform_target(raw, self.target)


def register_notebook_classes() -> None:
    patch_numpy_random_pickle()
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return
    for cls in [
        TargetAwareCompressor,
        FeatureFamilySelectorCompressor,
        StackingEnsemble,
        PositiveStackingEnsemble,
        TailGateMetaCalibrator,
        OrdinalRegimeCalibratedMoE,
    ]:
        setattr(main_mod, cls.__name__, cls)


register_notebook_classes()
