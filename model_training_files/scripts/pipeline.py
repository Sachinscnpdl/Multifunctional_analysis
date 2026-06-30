"""Stage-wise formula-only inference pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from . import compat  # noqa: F401 - registers notebook classes for joblib.
from .constants import (
    CLUSTER_SIGNATURES,
    CRYSTAL_SYSTEM_PG_GROUPS,
    FUNCTIONAL_CLUSTER_MAP,
    FUNCTIONAL_TARGETS,
)
from .featurize import (
    add_correlation_guided_target_priors,
    add_dielectric_component_features,
    add_formula_family_features,
    add_piezo_high_response_structural_family_features,
    add_safe_physics_prior_interactions,
    align_feature_frame,
    apply_ionic_component_consistency_features,
    build_formula_features,
    normalize_rows,
)
from .transforms import DIELECTRIC_LOG_OFFSET, FERRO_POLARIZATION_OFFSET, inverse_transform_target


REGRESSION_BUNDLES = {
    "eps_electronic_avg": "dielectric_electronic_eps_electronic_avg_metadata.joblib",
    "eps_total_avg_pre_for_ionic": "dielectric_total_pre_for_ionic_eps_total_avg_metadata.joblib",
    "eps_ionic_avg": "dielectric_ionic_eps_ionic_avg_metadata.joblib",
    "eps_total_avg_direct": "dielectric_total_direct_eps_total_avg_metadata.joblib",
    "polarization_uC_cm2": "ferroelectric_polarization_polarization_uC_cm2_metadata.joblib",
    "polar_bandgap_eV": "ferroelectric_polar_bandgap_polar_bandgap_eV_metadata.joblib",
    "e_ij_max": "piezoelectric_e_ij_max_metadata.joblib",
}


class FuncGPTDependencyError(RuntimeError):
    pass


def _load_joblib(path: Path) -> Any:
    try:
        compat.register_notebook_classes()
        return joblib.load(path)
    except ModuleNotFoundError as exc:
        raise FuncGPTDependencyError(
            f"Could not load {path.name} because dependency '{exc.name}' is missing. "
            "Install the training/inference dependencies listed in scripts/requirements.txt."
        ) from exc


def _expected_n_features(model: Any) -> Optional[int]:
    for attr in ["n_features_in_", "n_features_"]:
        try:
            value = getattr(model, attr, None)
            if value is not None:
                value = int(value)
                if value > 0:
                    return value
        except Exception:
            pass
    try:
        value = model.get_n_features_in()
        value = int(value)
        if value > 0:
            return value
    except Exception:
        pass
    try:
        importance = model.get_feature_importance()
        value = int(np.asarray(importance).shape[0])
        if value > 0:
            return value
    except Exception:
        pass
    for attr in ["regressors_", "classifiers_"]:
        try:
            nested = getattr(model, attr, None)
            if isinstance(nested, dict):
                for est in nested.values():
                    value = getattr(est, "n_features_in_", None)
                    if value is not None:
                        value = int(value)
                        if value > 0:
                            return value
        except Exception:
            pass
    for attr in ["model", "regressor", "estimator", "base_estimator"]:
        try:
            inner = getattr(model, attr, None)
            value = getattr(inner, "n_features_in_", None) if inner is not None else None
            if value is not None:
                return int(value)
        except Exception:
            pass
    return None


def _match_feature_count(X: np.ndarray, expected: Optional[int]) -> np.ndarray:
    if expected is None or X.shape[1] == expected:
        return X
    if X.shape[1] < expected:
        return np.hstack([X, np.zeros((X.shape[0], expected - X.shape[1]), dtype=float)])
    return X[:, :expected]


def _append_prediction_time_interpretation_bias(X: np.ndarray, suite: Dict[str, Any]) -> np.ndarray:
    info = suite.get("interpretation_bias_info", {}) or {}
    if not info.get("used", False):
        return X
    n = int(info.get("n_features", 0) or 0)
    if n <= 0:
        return X
    # The training metadata intentionally dropped args_runtime, so the exact
    # enrichment JSON path is not serialized.  Zero-valued standardized appended
    # priors preserve the fitted model schema without inventing target-derived
    # values at inference time.
    return np.hstack([X, np.zeros((X.shape[0], n), dtype=float)])


def apply_piezo_hurdle_meta_features(X: np.ndarray, hurdle_info: Optional[Dict[str, Any]]) -> np.ndarray:
    if not hurdle_info or not hurdle_info.get("used", False):
        return X
    cols = []
    for model in hurdle_info.get("models", []):
        if model is None:
            cols.append(np.zeros(len(X), dtype=float))
        elif hasattr(model, "predict_proba"):
            Xt = _match_feature_count(X, _expected_n_features(model))
            cols.append(model.predict_proba(Xt)[:, 1])
        else:
            Xt = _match_feature_count(X, _expected_n_features(model))
            cols.append(np.clip(model.predict(Xt), 0.0, 1.0))
    if not cols:
        return X
    M = np.column_stack(cols).astype(np.float32)
    if M.shape[1] >= 3:
        M = np.column_stack([M, M[:, 1] * M[:, 2]]).astype(np.float32)
    return np.column_stack([X, M]).astype(np.float32)


def predict_suite_on_dataframe(suite: Dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    target = suite["target"]
    Xdf = align_feature_frame(df, suite["feature_cols"])
    pre = suite["preprocessor"]
    X_base = pre.transform(Xdf)
    X_full = _append_prediction_time_interpretation_bias(X_base, suite)
    if target == "e_ij_max" and suite.get("hurdle_info") is not None:
        X_full = apply_piezo_hurdle_meta_features(X_full, suite.get("hurdle_info"))

    X_tree = None
    X_tree_full = None
    if suite.get("tree_preprocessor") is not None:
        try:
            X_tree = suite["tree_preprocessor"].transform(Xdf)
            X_tree_full = _append_prediction_time_interpretation_bias(X_tree, suite)
        except Exception:
            X_tree = None
            X_tree_full = None

    pred_map: Dict[str, np.ndarray] = {}
    preds: List[np.ndarray] = []
    names = list(suite.get("ensemble_model_names", []))
    models = suite.get("classical_models", {})
    for name in names:
        if name not in models:
            continue
        model = models[name]
        expected = _expected_n_features(model)
        candidates = [c for c in [X_tree, X_tree_full, X_full, X_base] if c is not None and c.shape[1] > 0]
        Xt = None
        for cand in candidates:
            if expected is None or cand.shape[1] == expected:
                Xt = cand
                break
        if Xt is None:
            Xt = _match_feature_count(X_full, expected)
        pred = np.asarray(model.predict(Xt), dtype=float).reshape(-1)
        pred_map[name] = pred
        preds.append(pred)
    if not preds:
        raise RuntimeError(f"No valid prediction members are available for target {target}.")

    stacker = suite.get("stacker")
    if stacker is not None and all(n in pred_map for n in getattr(stacker, "names", [])):
        pred_t = stacker.predict(pred_map)
    else:
        weights = suite.get("ensemble_weights")
        if isinstance(weights, dict):
            available = [n for n in names if n in pred_map]
            w = np.asarray([weights.get(n, 0.0) for n in available], dtype=float)
            if np.sum(np.abs(w)) <= 1e-12:
                w = np.ones(len(available), dtype=float) / max(len(available), 1)
            pred_t = np.average(np.vstack([pred_map[n] for n in available]), axis=0, weights=w)
        else:
            w = np.asarray(weights, dtype=float) if weights is not None else None
            if w is not None and len(w) != len(preds):
                w = None
            pred_t = np.average(np.vstack(preds), axis=0, weights=w)

    tgc = suite.get("tail_gate_calibrator")
    if tgc is not None and getattr(tgc, "fitted_", False):
        try:
            pred_t = tgc.predict(_match_feature_count(X_full, _expected_n_features(tgc)), pred_t)
        except Exception:
            try:
                pred_t = tgc.predict(X_full, pred_t)
            except Exception:
                pass
    rc = suite.get("residual_calibrator")
    if rc is not None and getattr(rc, "fitted_", False):
        try:
            pred_t = rc.predict(X_full, pred_t)
        except Exception:
            pass
    return inverse_transform_target(pred_t, target)


def predict_head_probability(head: Dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    Xh = align_feature_frame(X, head["feature_cols"])
    Xc = head["preprocessor"].transform(Xh)
    return np.asarray(head["model"].predict_proba(Xc)[:, 1], dtype=float)


def apply_topk_crystal_system_mask(
    pg_prob: np.ndarray,
    cs_prob: np.ndarray,
    pg_classes: Sequence[str],
    cs_classes: Sequence[str],
    top_k: int = 2,
) -> np.ndarray:
    out = np.zeros_like(pg_prob, dtype=float)
    for i in range(pg_prob.shape[0]):
        allowed = set()
        for cs_idx in np.argsort(cs_prob[i])[-top_k:]:
            allowed.update(CRYSTAL_SYSTEM_PG_GROUPS.get(str(cs_classes[cs_idx]), []))
        mask = np.asarray([pg in allowed for pg in pg_classes], dtype=bool)
        if not mask.any():
            out[i] = pg_prob[i]
        else:
            out[i, mask] = pg_prob[i, mask]
            if out[i].sum() <= 0:
                out[i, mask] = 1.0
    return normalize_rows(out)


def cluster_prob_from_pg(pg_prob: np.ndarray, pg_classes: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    cluster_classes = sorted(set(FUNCTIONAL_CLUSTER_MAP.values()))
    out = np.zeros((pg_prob.shape[0], len(cluster_classes)), dtype=float)
    for j, cl in enumerate(cluster_classes):
        idx = [i for i, pg in enumerate(pg_classes) if FUNCTIONAL_CLUSTER_MAP.get(pg) == cl]
        if idx:
            out[:, j] = pg_prob[:, idx].sum(axis=1)
    return normalize_rows(out), cluster_classes


def align_multiclass_probabilities(raw_prob: np.ndarray, model: Any, class_names: Sequence[str]) -> np.ndarray:
    """Align model probability columns to saved class-name order.

    The direct multiclass symmetry models are trained on integer-coded labels,
    while the saved metadata stores the physical class names. LightGBM therefore
    reports classes as 0..N-1; those integers must be interpreted as positions
    in the saved class-name list rather than matched against the strings.
    """
    raw = np.asarray(raw_prob, dtype=float)
    names = list(class_names)
    out = np.zeros((raw.shape[0], len(names)), dtype=float)
    classes = list(getattr(model, "classes_", range(raw.shape[1])))
    for j, cls in enumerate(classes[: raw.shape[1]]):
        idx: Optional[int] = None
        try:
            int_cls = int(cls)
            if str(cls).strip() == str(int_cls) and 0 <= int_cls < len(names):
                idx = int_cls
        except Exception:
            idx = None
        if idx is None and str(cls) in names:
            idx = names.index(str(cls))
        if idx is None and len(classes) == len(names) and j < len(names):
            idx = j
        if idx is not None:
            out[:, idx] = raw[:, j]
    if np.all(out <= 0) and raw.shape[1] == len(names):
        out = raw
    return normalize_rows(out)


class FuncGPTPredictor:
    """Load trained models and predict from formula strings."""

    def __init__(
        self,
        results_dir: Path | str = Path("mp_output/ml_results_formula_only"),
        strict_matminer: bool = False,
    ) -> None:
        self.results_dir = Path(results_dir)
        self.model_dir = self.results_dir / "models"
        self.strict_matminer = strict_matminer
        self.symmetry = _load_joblib(self.model_dir / "stage1_symmetry_classifier.joblib")
        self.suites: Dict[str, Dict[str, Any]] = {}
        for key, filename in REGRESSION_BUNDLES.items():
            path = self.model_dir / filename
            if path.exists():
                self.suites[key] = _load_joblib(path)

    def predict(self, formulas: Sequence[str], cache_features: Optional[Path | str] = None) -> pd.DataFrame:
        base = build_formula_features(
            formulas,
            strict_matminer=self.strict_matminer,
            cache_csv=Path(cache_features) if cache_features else None,
        )
        shared = self._predict_symmetry(base)
        shared = self._predict_dielectric(shared)
        shared = self._predict_ferroelectric(shared)
        shared = self._predict_piezoelectric(shared)
        return self._final_columns(shared)

    def _predict_symmetry(self, df: pd.DataFrame) -> pd.DataFrame:
        bundle = self.symmetry
        if bundle.get("symmetry_mode") == "direct_multiclass":
            return self._predict_symmetry_direct_multiclass(df)
        feature_cols = bundle["feature_cols"]
        X = align_feature_frame(df, feature_cols)
        cs_classes = list(bundle["cs_classes"])
        pg_classes = list(bundle["pg_classes"])
        cluster_classes = list(bundle["cluster_classes"])

        cs_prob = np.column_stack([predict_head_probability(h, X) for h in bundle["cs_heads"]])
        cs_prob = normalize_rows(cs_prob)
        Xpg = X.copy()
        for j, cs in enumerate(cs_classes):
            Xpg[f"cs_prior_{cs}"] = cs_prob[:, j]
        pg_raw = np.column_stack([predict_head_probability(h, Xpg) for h in bundle["pg_heads"]])
        pg_prob = apply_topk_crystal_system_mask(pg_raw, cs_prob, pg_classes, cs_classes, top_k=2)

        fc_X = bundle["fc_preprocessor"].transform(X)
        fc_direct = np.asarray(bundle["fc_model"].predict_proba(fc_X), dtype=float)
        fc_from_pg, from_pg_classes = cluster_prob_from_pg(pg_prob, pg_classes)
        fc_from_pg_aligned = np.zeros((len(df), len(cluster_classes)), dtype=float)
        for j, cl in enumerate(cluster_classes):
            if cl in from_pg_classes:
                fc_from_pg_aligned[:, j] = fc_from_pg[:, from_pg_classes.index(cl)]
        fc_hybrid = normalize_rows(0.45 * fc_direct + 0.55 * fc_from_pg_aligned)

        out = df.copy()
        for j, cs in enumerate(cs_classes):
            out[f"crystal_sys_prob_{cs}"] = cs_prob[:, j]
        out["crystal_system_pred"] = np.asarray(cs_classes)[cs_prob.argmax(axis=1)]
        out["crystal_system_confidence"] = cs_prob.max(axis=1)
        for j, pg in enumerate(pg_classes):
            out[f"pg_prob_{pg}"] = pg_prob[:, j]
        out["point_group_pred"] = np.asarray(pg_classes)[pg_prob.argmax(axis=1)]
        out["point_group_confidence"] = pg_prob.max(axis=1)
        top = np.sort(pg_prob, axis=1)
        out["point_group_margin_top1_top2"] = top[:, -1] - top[:, -2]
        for j, cl in enumerate(cluster_classes):
            out[f"functional_cluster_prob_from_pg_{cl}"] = fc_from_pg_aligned[:, j]
            out[f"functional_cluster_prob_direct_{cl}"] = fc_direct[:, j]
            out[f"functional_cluster_prob_{cl}"] = fc_hybrid[:, j]
        out["functional_cluster_pred_direct"] = np.asarray(cluster_classes)[fc_direct.argmax(axis=1)]
        out["functional_cluster_pred_hybrid"] = np.asarray(cluster_classes)[fc_hybrid.argmax(axis=1)]
        out["functional_cluster_confidence_direct"] = fc_direct.max(axis=1)
        out["functional_cluster_confidence_hybrid"] = fc_hybrid.max(axis=1)
        for target in FUNCTIONAL_TARGETS:
            cols = [
                f"pg_prob_{pg}"
                for pg in pg_classes
                if FUNCTIONAL_CLUSTER_MAP.get(pg) and CLUSTER_SIGNATURES[FUNCTIONAL_CLUSTER_MAP[pg]].get(target, 0) == 1
            ]
            out[f"pg_prior_{target}"] = out[cols].sum(axis=1).clip(0, 1) if cols else 0.0
            out[f"functional_prob_{target}"] = out[f"pg_prior_{target}"].clip(0, 1)
            out[f"functional_pred_{target}"] = (out[f"functional_prob_{target}"] >= 0.5).astype(int)
        return out

    def _predict_symmetry_direct_multiclass(self, df: pd.DataFrame) -> pd.DataFrame:
        bundle = self.symmetry
        cs_classes = list(bundle["cs_classes"])
        pg_classes = list(bundle["pg_classes"])
        cluster_classes = list(bundle["cluster_classes"])

        Xcs = align_feature_frame(df, bundle.get("feature_cols", bundle["cs_feature_cols"]))
        cs_raw = np.asarray(bundle["cs_model"].predict_proba(bundle["cs_preprocessor"].transform(Xcs)), dtype=float)
        cs_prob = align_multiclass_probabilities(cs_raw, bundle["cs_model"], cs_classes)

        df_pg = df.copy()
        for j, cs in enumerate(cs_classes):
            df_pg[f"cs_prior_{cs}"] = cs_prob[:, j]
        Xpg = align_feature_frame(df_pg, bundle.get("pg_feature_cols", bundle.get("feature_cols", [])))
        pg_raw = np.asarray(bundle["pg_model"].predict_proba(bundle["pg_preprocessor"].transform(Xpg)), dtype=float)
        pg_prob = align_multiclass_probabilities(pg_raw, bundle["pg_model"], pg_classes)
        pg_prob = apply_topk_crystal_system_mask(pg_prob, cs_prob, pg_classes, cs_classes, top_k=2)

        Xfc = align_feature_frame(df, bundle.get("fc_feature_cols", bundle.get("feature_cols", [])))
        fc_raw = np.asarray(bundle["fc_model"].predict_proba(bundle["fc_preprocessor"].transform(Xfc)), dtype=float)
        fc_direct = align_multiclass_probabilities(fc_raw, bundle["fc_model"], cluster_classes)
        fc_from_pg, from_pg_classes = cluster_prob_from_pg(pg_prob, pg_classes)
        fc_from_pg_aligned = np.zeros((len(df), len(cluster_classes)), dtype=float)
        for j, cl in enumerate(cluster_classes):
            if cl in from_pg_classes:
                fc_from_pg_aligned[:, j] = fc_from_pg[:, from_pg_classes.index(cl)]
        fc_hybrid = normalize_rows(0.45 * fc_direct + 0.55 * fc_from_pg_aligned)

        out = df.copy()
        for j, cs in enumerate(cs_classes):
            out[f"crystal_sys_prob_{cs}"] = cs_prob[:, j]
        out["crystal_system_pred"] = np.asarray(cs_classes)[cs_prob.argmax(axis=1)]
        out["crystal_system_confidence"] = cs_prob.max(axis=1)
        for j, pg in enumerate(pg_classes):
            out[f"pg_prob_{pg}"] = pg_prob[:, j]
        out["point_group_pred"] = np.asarray(pg_classes)[pg_prob.argmax(axis=1)]
        out["point_group_confidence"] = pg_prob.max(axis=1)
        top = np.sort(pg_prob, axis=1)
        out["point_group_margin_top1_top2"] = top[:, -1] - top[:, -2]
        for j, cl in enumerate(cluster_classes):
            out[f"functional_cluster_prob_from_pg_{cl}"] = fc_from_pg_aligned[:, j]
            out[f"functional_cluster_prob_direct_{cl}"] = fc_direct[:, j]
            out[f"functional_cluster_prob_{cl}"] = fc_hybrid[:, j]
        out["functional_cluster_pred_direct"] = np.asarray(cluster_classes)[fc_direct.argmax(axis=1)]
        out["functional_cluster_pred_hybrid"] = np.asarray(cluster_classes)[fc_hybrid.argmax(axis=1)]
        out["functional_cluster_confidence_direct"] = fc_direct.max(axis=1)
        out["functional_cluster_confidence_hybrid"] = fc_hybrid.max(axis=1)
        for target in FUNCTIONAL_TARGETS:
            cols = [
                f"pg_prob_{pg}"
                for pg in pg_classes
                if FUNCTIONAL_CLUSTER_MAP.get(pg) and CLUSTER_SIGNATURES[FUNCTIONAL_CLUSTER_MAP[pg]].get(target, 0) == 1
            ]
            out[f"pg_prior_{target}"] = out[cols].sum(axis=1).clip(0, 1) if cols else 0.0
            out[f"functional_prob_{target}"] = out[f"pg_prior_{target}"].clip(0, 1)
            out[f"functional_pred_{target}"] = (out[f"functional_prob_{target}"] >= 0.5).astype(int)
        return out

    def _suite_predict(self, key: str, df: pd.DataFrame) -> Optional[np.ndarray]:
        suite = self.suites.get(key)
        if suite is None:
            return None
        return predict_suite_on_dataframe(suite, df)

    def _dielectric_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "dielectric_n_elements" not in out.columns:
            out = add_formula_family_features(out, formula_col="formula", prefix="dielectric")
        out = add_dielectric_component_features(out)
        out = add_safe_physics_prior_interactions(out, prefix="dielectric")
        out = add_correlation_guided_target_priors(out, mode="dielectric_ionic")
        return out

    def _predict_dielectric(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        diel = self._dielectric_frame(out)
        pred = self._suite_predict("eps_electronic_avg", diel)
        if pred is not None:
            out["predicted_eps_electronic_avg"] = pred
            diel["predicted_eps_electronic_avg"] = pred
            diel = self._dielectric_frame(diel)
        pred = self._suite_predict("eps_total_avg_pre_for_ionic", diel)
        if pred is not None:
            out["predicted_eps_total_avg_pre_for_ionic"] = pred
            diel["predicted_eps_total_avg_pre_for_ionic"] = pred
            diel = self._dielectric_frame(diel)
        pred = self._suite_predict("eps_ionic_avg", diel)
        if pred is not None:
            out["predicted_eps_ionic_avg"] = pred
            diel["predicted_eps_ionic_avg"] = pred
            diel = self._dielectric_frame(diel)
        pred = self._suite_predict("eps_total_avg_direct", diel)
        if pred is not None:
            out["predicted_eps_total_avg_direct"] = pred
            diel["predicted_eps_total_avg_direct"] = pred
        out = apply_ionic_component_consistency_features(out)
        if {"predicted_eps_electronic_avg", "predicted_eps_ionic_avg"} <= set(out.columns):
            out["predicted_eps_total_avg_component_sum"] = out["predicted_eps_electronic_avg"] + out["predicted_eps_ionic_avg"]
            if "predicted_eps_total_avg_direct" in out.columns:
                out["predicted_eps_total_avg"] = 0.78 * out["predicted_eps_total_avg_component_sum"] + 0.22 * out["predicted_eps_total_avg_direct"]
            else:
                out["predicted_eps_total_avg"] = out["predicted_eps_total_avg_component_sum"]
        elif "predicted_eps_total_avg_direct" in out.columns:
            out["predicted_eps_total_avg"] = out["predicted_eps_total_avg_direct"]
        return add_dielectric_component_features(out)

    def _ferro_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["Formula"] = out["formula"]
        out["Identifier"] = out["material_id"]
        out = add_dielectric_component_features(out)
        out = add_formula_family_features(out, formula_col="Formula", prefix="ferro")
        out = add_safe_physics_prior_interactions(out, prefix="ferro")
        out = add_correlation_guided_target_priors(out, mode="ferro")
        return out

    def _predict_ferroelectric(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        ferro = self._ferro_frame(out)
        pred = self._suite_predict("polarization_uC_cm2", ferro)
        if pred is not None:
            out["predicted_ferro_polarization_uC_cm2"] = pred
            out["predicted_ferro_log10_polarization_plus1"] = np.log10(np.clip(pred, 0, None) + FERRO_POLARIZATION_OFFSET)
        pred = self._suite_predict("polar_bandgap_eV", ferro)
        if pred is not None:
            out["predicted_ferro_polar_bandgap_eV"] = pred
        return out

    def _piezo_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out = add_dielectric_component_features(out)
        out = add_formula_family_features(out, formula_col="formula", prefix="piezo")
        out = add_safe_physics_prior_interactions(out, prefix="piezo")
        out = add_correlation_guided_target_priors(out, mode="piezo")
        out = add_piezo_high_response_structural_family_features(out, formula_col="formula")
        if "predicted_ferro_polarization_uC_cm2" in out.columns:
            ppol = pd.to_numeric(out["predicted_ferro_polarization_uC_cm2"], errors="coerce").fillna(0).clip(lower=0)
            out["piezo_prior_log_predicted_polarization"] = np.log10(ppol + FERRO_POLARIZATION_OFFSET)
            out["piezo_prior_sqrt_predicted_polarization"] = np.sqrt(ppol)
            out["piezo_prior_predicted_polarized_flag"] = (ppol > 1.0).astype(float)
            for c in ["pg_prior_piezoelectric_allowed", "functional_prob_piezoelectric_allowed", "piezo_corr_high_piezo_pg_prob", "point_group_confidence"]:
                if c in out.columns:
                    out[f"piezo_prior_polarization_x_{c}"] = ppol * pd.to_numeric(out[c], errors="coerce").fillna(0)
                    out[f"piezo_prior_logpolarization_x_{c}"] = np.log10(ppol + FERRO_POLARIZATION_OFFSET) * pd.to_numeric(out[c], errors="coerce").fillna(0)
            for c in ["predicted_eps_ionic_avg", "predicted_eps_electronic_avg"]:
                if c in out.columns:
                    out[f"piezo_prior_polarization_x_{c}"] = ppol * pd.to_numeric(out[c], errors="coerce").fillna(0)
        return out

    def _predict_piezoelectric(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        piezo = self._piezo_frame(out)
        pred = self._suite_predict("e_ij_max", piezo)
        if pred is not None:
            out["predicted_e_ij_max"] = pred
        return out

    def _final_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        primary = [
            "formula",
            "formula_reduced",
            "crystal_system_pred",
            "crystal_system_confidence",
            "point_group_pred",
            "point_group_confidence",
            "functional_cluster_pred_hybrid",
            "functional_cluster_confidence_hybrid",
            "predicted_eps_electronic_avg",
            "predicted_eps_ionic_avg",
            "predicted_eps_total_avg_component_sum",
            "predicted_eps_total_avg_direct",
            "predicted_eps_total_avg",
            "predicted_ferro_polarization_uC_cm2",
            "predicted_ferro_polar_bandgap_eV",
            "predicted_e_ij_max",
        ]
        prob_cols = [c for c in df.columns if c.startswith(("crystal_sys_prob_", "pg_prob_", "functional_cluster_prob_", "functional_prob_", "functional_pred_"))]
        cols = [c for c in primary if c in df.columns] + [c for c in prob_cols if c not in primary]
        return df[cols].copy()
