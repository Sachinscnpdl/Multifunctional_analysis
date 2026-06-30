"""
High-contrast PNG visualizations for FuncGPT functional screening.

The output is intentionally small and interpretable:
1. one elemental composition polygon for the global screening map,
2. one piezoelectric property landscape,
3. one polar property landscape.
"""

from __future__ import annotations

import argparse
import colorsys
import re
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Circle, PathPatch, Wedge
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator


ELEMENT_ORDER = ("Al", "Hf", "Zr", "Ti", "Nb", "Ta", "V")
HALIDE_ANIONS = ("F", "Cl", "Br", "I")

INK = "#111827"
MUTED = "#64748B"
GRID = "#D9E2EC"
PAPER = "#FFFFFF"
PANEL = "#F8FAFC"
TOP = "#F5C542"
PIEZO = "#0057FF"
POLAR = "#FF006E"
MULTI = "#7CFF00"
LOW = "#CBD5E1"

PIEZO_CMAP = LinearSegmentedColormap.from_list(
    "funcgpt_piezo",
    ["#FAFBFF", "#D7F5FF", "#4CE0FF", "#0077FF", "#5B2EFF", "#C026D3", "#FFB000"],
    N=256,
)
POLAR_CMAP = LinearSegmentedColormap.from_list(
    "funcgpt_polar",
    ["#FCFBFF", "#F3E8FF", "#C084FC", "#FF2E88", "#FF4B4B", "#FF9E00", "#FFE66D"],
    N=256,
)
RESPONSE_COLORS = {
    "piezo": "#003BFF",
    "synergy": "#FFD400",
    "ferro": "#FF005C",
}

ELEMENT_COLORS = {
    "Al": "#0072B2",
    "Hf": "#785EF0",
    "Zr": "#56B4E9",
    "Ti": "#E69F00",
    "Nb": "#009E73",
    "Ta": "#CC79A7",
    "V": "#D55E00",
}

ANION_STYLES = {
    "oxide": {"symbols": ("O",), "marker": "o", "label": "oxide"},
    "nitride": {"symbols": ("N",), "marker": "^", "label": "nitride"},
    "halide": {"symbols": HALIDE_ANIONS, "marker": "s", "label": "halide"},
    "other": {"symbols": tuple(), "marker": "P", "label": "other"},
}

PLOT_STEMS = (
    "integrated_functionality_polygon",
    "piezo_property_landscape",
    "polar_property_constellation",
    "top_candidate_composition_polygons",
    "piezoelectric_screening_octagon",
    "polar_screening_octagon",
    "piezoelectric_barycentric_triangle",
    "polar_barycentric_triangle",
    "multifunctional_tradeoff",
    "screening_publication_summary",
)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 650,
            "savefig.bbox": "tight",
            "savefig.format": "png",
            "savefig.pad_inches": 0.05,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 11.0,
            "font.weight": "bold",
            "axes.titlesize": 15.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 13.0,
            "axes.labelweight": "bold",
            "axes.linewidth": 1.15,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.frameon": True,
            "legend.fontsize": 9.0,
            "legend.title_fontsize": 9.8,
        }
    )


def save_png(fig: mpl.figure.Figure, output_path: Path) -> None:
    output_path = output_path.with_suffix(".png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="png")
    for suffix in (".pdf", ".svg", ".eps"):
        stale = output_path.with_suffix(suffix)
        if stale.exists():
            stale.unlink()
    plt.close(fig)
    print(f"Saved figure: {output_path}")


def cleanup_plot_outputs(results_dir: Path) -> None:
    for stem in PLOT_STEMS:
        for suffix in (".png", ".pdf", ".svg", ".eps"):
            path = results_dir / f"{stem}{suffix}"
            if path.exists():
                path.unlink()


def math_formula(formula: object) -> str:
    parts = re.findall(r"([A-Z][a-z]?)([0-9.]+)?", str(formula))
    if not parts:
        return str(formula)
    chunks = []
    for el, num in parts:
        if num and num != "1":
            chunks.append(rf"\mathrm{{{el}}}_{{{num}}}")
        else:
            chunks.append(rf"\mathrm{{{el}}}")
    return "$" + "".join(chunks) + "$"


def robust01(values: Sequence[float], lower: float = 0.02, upper: float = 0.98) -> pd.Series:
    s = pd.to_numeric(values, errors="coerce")
    finite = s[np.isfinite(s)]
    if finite.empty:
        return pd.Series(0.0, index=s.index)
    lo, hi = np.nanquantile(finite, [lower, upper])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return pd.Series(0.0, index=s.index)
    return ((s - lo) / (hi - lo)).clip(0, 1).fillna(0)


def property_limits(values: Sequence[float], lower: float = 0.01, upper: float = 0.995, pad: float = 0.07) -> Tuple[float, float]:
    s = pd.to_numeric(values, errors="coerce")
    finite = s[np.isfinite(s)]
    if finite.empty:
        return 0.0, 1.0
    lo, hi = np.nanquantile(finite, [lower, upper])
    span = max(float(hi - lo), 1e-9)
    return float(lo - pad * span), float(hi + pad * span)


def include_values(lim: Tuple[float, float], values: Sequence[float], pad_fraction: float = 0.055) -> Tuple[float, float]:
    vals = pd.to_numeric(values, errors="coerce")
    vals = vals[np.isfinite(vals)]
    if vals.empty:
        return lim
    lo, hi = lim
    span = max(float(hi - lo), 1e-9)
    return min(lo, float(vals.min()) - pad_fraction * span), max(hi, float(vals.max()) + pad_fraction * span)


def cation_fraction_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [f"{el}_frac" for el in ELEMENT_ORDER]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing cation fraction columns: {missing}")
    W = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    row_sum = W.sum(axis=1)
    row_sum[row_sum <= 0] = 1.0
    return W / row_sum[:, None]


def infer_anion_family(value: object) -> str:
    text = str(value).strip()
    for family, spec in ANION_STYLES.items():
        if text in spec["symbols"]:
            return family
    return "other"


def motif_family(value: object) -> str:
    text = str(value)
    if "nitrides" in text:
        return "Al-Nb-Ti-V-Zr nitrides"
    if "Al-Nb-Ti-V-Zr oxides" in text:
        return "Al-Nb-Ti-V-Zr oxides"
    if "VNbTa" in text:
        return "V-Nb-Ta oxides"
    if "ZrHfNb" in text:
        return "Zr-Hf-Nb oxides"
    return "other motifs"


def functional_rgb(piezo: np.ndarray, polar: np.ndarray, multi: np.ndarray) -> np.ndarray:
    piezo = np.clip(np.asarray(piezo, dtype=float), 0, 1)
    polar = np.clip(np.asarray(polar, dtype=float), 0, 1)
    multi = np.clip(np.asarray(multi, dtype=float), 0, 1)
    intensity = np.maximum.reduce([piezo, polar, multi])
    balance = 1.0 - np.abs(piezo - polar) / (piezo + polar + 1e-9)
    balanced_high = np.clip(np.minimum(piezo, polar) * balance, 0, 1)

    base = np.asarray(to_rgb("#E8EEF7"))
    piezo_rgb = np.asarray(to_rgb("#00B2FF"))
    polar_rgb = np.asarray(to_rgb("#FF007A"))
    multi_rgb = np.asarray(to_rgb("#B6FF00"))
    amber_rgb = np.asarray(to_rgb("#FF8C00"))

    piezo_only = np.clip(piezo - 0.58 * polar, 0, 1)
    polar_only = np.clip(polar - 0.58 * piezo, 0, 1)
    both = 2.45 * np.power(balanced_high, 0.78)
    accent = 0.25 * np.power(intensity, 2.6)
    low = 0.75 * np.power(1.0 - intensity, 1.25)
    denom = piezo_only + polar_only + both + accent + low + 1e-12
    rgb = (
        piezo_only[:, None] * piezo_rgb
        + polar_only[:, None] * polar_rgb
        + both[:, None] * multi_rgb
        + accent[:, None] * amber_rgb
        + low[:, None] * base
    ) / denom[:, None]

    out = np.empty_like(rgb)
    for i, color in enumerate(rgb):
        h, s, v = colorsys.rgb_to_hsv(*np.clip(color, 0, 1))
        boost = float(np.power(intensity[i], 0.55))
        s = min(1.0, 0.16 + 0.95 * boost)
        v = min(1.0, 0.62 + 0.46 * boost)
        out[i] = colorsys.hsv_to_rgb(h, s, v)
    return np.clip(out, 0, 1)


def integrated_response_components(piezo_values: Sequence[float], polar_values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    piezo = np.clip(np.asarray(piezo_values, dtype=float), 0, 1)
    polar = np.clip(np.asarray(polar_values, dtype=float), 0, 1)
    piezo_t = np.power(piezo, 0.76)
    polar_t = np.power(polar, 0.76)
    total = piezo_t + polar_t + 1e-12
    balance = 1.0 - np.abs(piezo_t - polar_t) / total
    coupled = np.sqrt(piezo_t * polar_t)

    piezo_dominance = 1.0 / (1.0 + np.exp(-8.5 * (piezo_t - polar_t)))
    ferro_dominance = 1.0 - piezo_dominance
    synergy_core = np.power(coupled, 0.90) * np.power(np.clip(balance, 0, 1), 2.15)

    piezo_score = np.power(piezo_t, 1.04) * (0.30 + 0.70 * piezo_dominance)
    ferro_score = np.power(polar_t, 1.04) * (0.30 + 0.70 * ferro_dominance)
    synergy_score = 0.86 * synergy_core
    scores = np.column_stack([piezo_score, synergy_score, ferro_score])
    scores = np.clip(scores, 0, None) + 1e-12
    weights = scores / scores.sum(axis=1, keepdims=True)

    magnitude = (
        0.26 * np.maximum(piezo_t, polar_t)
        + 0.30 * coupled
        + 0.44 * np.clip(synergy_core / 0.42, 0, 1)
    )
    return weights, np.clip(magnitude, 0, 1)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=float), 0, 1)
    return np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=float), 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1 / 2.4) - 0.055)


def response_weights_to_rgb(weights: np.ndarray, magnitude: Sequence[float]) -> np.ndarray:
    weights = np.clip(np.asarray(weights, dtype=float), 0, None)
    weight_sum = weights.sum(axis=1, keepdims=True)
    weight_sum[weight_sum <= 0] = 1.0
    weights = weights / weight_sum
    magnitude_arr = np.clip(np.asarray(magnitude, dtype=float), 0, 1)

    palette = np.asarray(
        [
            to_rgb(RESPONSE_COLORS["piezo"]),
            to_rgb(RESPONSE_COLORS["synergy"]),
            to_rgb(RESPONSE_COLORS["ferro"]),
        ]
    )
    crisp_weights = np.power(weights, 2.35)
    crisp_weights = crisp_weights / crisp_weights.sum(axis=1, keepdims=True)
    soft_weights = np.power(weights, 1.10)
    soft_weights = soft_weights / soft_weights.sum(axis=1, keepdims=True)
    primary_rgb = palette[np.argmax(weights, axis=1)]
    crisp_rgb = linear_to_srgb(crisp_weights @ srgb_to_linear(palette))
    soft_rgb = linear_to_srgb(soft_weights @ srgb_to_linear(palette))
    hue_rgb = 0.38 * primary_rgb + 0.44 * crisp_rgb + 0.18 * soft_rgb

    shadow = np.asarray(to_rgb("#EDF2F7"))
    strength = np.power(magnitude_arr, 0.34)
    rgb = (1.0 - 0.995 * strength[:, None]) * shadow + (0.995 * strength[:, None]) * hue_rgb

    out = np.empty_like(rgb)
    for i, color in enumerate(rgb):
        h, s, v = colorsys.rgb_to_hsv(*np.clip(color, 0, 1))
        s = min(1.0, 0.36 + 0.80 * strength[i] + 0.40 * s)
        v = min(1.0, 0.60 + 0.44 * strength[i])
        out[i] = colorsys.hsv_to_rgb(h, s, v)
    return np.clip(out, 0, 1)


def integrated_balance_rgb(piezo_values: Sequence[float], polar_values: Sequence[float], magnitude: Optional[Sequence[float]] = None) -> np.ndarray:
    piezo = np.clip(np.asarray(piezo_values, dtype=float), 0, 1)
    polar = np.clip(np.asarray(polar_values, dtype=float), 0, 1)
    weights, raw_magnitude = integrated_response_components(piezo, polar)
    if magnitude is None:
        magnitude_arr = raw_magnitude
    else:
        magnitude_arr = np.clip(np.asarray(magnitude, dtype=float), 0, 1)
    return response_weights_to_rgb(weights, magnitude_arr)


def response_axis_rgb(axis_values: Sequence[float], synergy_values: Sequence[float], magnitude: Sequence[float]) -> np.ndarray:
    axis = np.clip(np.asarray(axis_values, dtype=float), 0, 1)
    synergy = np.clip(np.asarray(synergy_values, dtype=float), 0, 1)
    magnitude_arr = np.clip(np.asarray(magnitude, dtype=float), 0, 1)

    synergy_gate = 0.78 * np.power(synergy, 1.20)
    side_gate = np.clip(1.0 - 0.55 * synergy_gate, 0.16, 1.0)
    weights = np.column_stack(
        [
            (1.0 - axis) * side_gate,
            synergy_gate,
            axis * side_gate,
        ]
    )
    return response_weights_to_rgb(weights, magnitude_arr)


def integrated_response_rgb(piezo_values: Sequence[float], polar_values: Sequence[float], magnitude: Optional[Sequence[float]] = None) -> np.ndarray:
    return integrated_balance_rgb(piezo_values, polar_values, magnitude)


def property_response_rgb(df: pd.DataFrame) -> np.ndarray:
    if {"_response_axis", "_response_synergy", "_response_mag"}.issubset(df.columns):
        axis = pd.to_numeric(df["_response_axis"], errors="coerce").fillna(0.5).to_numpy(dtype=float)
        synergy = pd.to_numeric(df["_response_synergy"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        magnitude = pd.to_numeric(df["_response_mag"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return response_axis_rgb(axis, synergy, magnitude)
    if {"_response_w_piezo", "_response_w_synergy", "_response_w_ferro", "_response_mag"}.issubset(df.columns):
        weights = df[["_response_w_piezo", "_response_w_synergy", "_response_w_ferro"]].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        magnitude = pd.to_numeric(df["_response_mag"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return response_weights_to_rgb(weights, magnitude)
    if {"_response_piezo", "_response_polar", "_response_mag"}.issubset(df.columns):
        piezo = pd.to_numeric(df["_response_piezo"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        polar = pd.to_numeric(df["_response_polar"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        magnitude = pd.to_numeric(df["_response_mag"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        piezo = np.clip(df["_piezo"].to_numpy(dtype=float), 0, 1)
        polar = np.clip(df["_polar"].to_numpy(dtype=float), 0, 1)
        magnitude = None
    return integrated_response_rgb(piezo, polar, magnitude)


def blend_color(values: np.ndarray, low: str, high: str, gamma: float = 0.65, alpha: Optional[np.ndarray] = None) -> np.ndarray:
    v = np.power(np.clip(values.astype(float), 0, 1), gamma)[:, None]
    rgb = (1.0 - v) * np.asarray(to_rgb(low)) + v * np.asarray(to_rgb(high))
    if alpha is None:
        return rgb
    return np.column_stack([rgb, np.clip(alpha, 0, 1)])


def integrated_marker_style(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    piezo = np.clip(df["_piezo"].to_numpy(dtype=float), 0, 1)
    polar = np.clip(df["_polar"].to_numpy(dtype=float), 0, 1)
    coopt = np.sqrt(piezo * polar)
    if "_response_mag" in df:
        magnitude = pd.to_numeric(df["_response_mag"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        _, magnitude = integrated_response_components(piezo, polar)

    face_rgb = property_response_rgb(df)
    face_alpha = 0.08 + 0.90 * np.power(magnitude, 0.50)
    face = np.column_stack([face_rgb, face_alpha])
    edge_rgb = np.clip(face_rgb * 0.55, 0, 1)
    edge_alpha = 0.18 + 0.80 * np.power(magnitude, 0.65)
    edge = np.column_stack([edge_rgb, edge_alpha])
    sizes = 6.0 + 38.0 * np.power(magnitude, 1.15) + 18.0 * np.power(coopt, 1.15)
    widths = 0.12 + 0.72 * np.power(magnitude, 1.15)
    return face, edge, sizes, widths


def add_integrated_response_key(ax: mpl.axes.Axes) -> None:
    inset = ax.inset_axes([1.025, 0.555, 0.30, 0.18])
    inset.set_facecolor((1, 1, 1, 0.98))
    for spine in inset.spines.values():
        spine.set_color("#CBD5E1")
        spine.set_linewidth(0.75)

    inset.set_xlim(0, 1)
    inset.set_ylim(0, 1)
    inset.set_xticks([])
    inset.set_yticks([])

    x = np.linspace(0, 1, 520)
    y = np.linspace(0.12, 1, 72)
    xx, yy = np.meshgrid(x, y)
    synergy_grid = yy * np.exp(-0.5 * np.square((xx - 0.5) / 0.155))
    image = response_axis_rgb(xx.ravel(), synergy_grid.ravel(), yy.ravel()).reshape(len(y), len(x), 3)
    inset.imshow(image, origin="lower", extent=[0.06, 0.94, 0.47, 0.63], aspect="auto", zorder=1)
    inset.plot([0.06, 0.94, 0.94, 0.06, 0.06], [0.47, 0.47, 0.63, 0.63, 0.47], color="#334155", lw=0.52, zorder=2)
    for x_pos, label, label_color in (
        (0.14, "Piezo", RESPONSE_COLORS["piezo"]),
        (0.50, "Synergy", RESPONSE_COLORS["synergy"]),
        (0.86, "Ferro", RESPONSE_COLORS["ferro"]),
    ):
        inset.text(
            x_pos,
            0.25,
            label,
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color=label_color,
            path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
        )
    inset.text(0.50, 0.83, "Response", ha="center", va="center", fontsize=10.0, fontweight="bold", color=INK)


def prepare_screening_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for el in ELEMENT_ORDER:
        col = f"{el}_frac"
        if col not in out:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    for col in (
        "predicted_eps_ionic_avg",
        "predicted_eps_total_avg",
        "predicted_e_ij_max",
        "predicted_ferro_polarization_uC_cm2",
        "predicted_ferro_polar_bandgap_eV",
        "score_piezo",
        "score_polar",
    ):
        if col not in out:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    fractions = cation_fraction_matrix(out)
    has_cation = fractions.sum(axis=1) > 0
    dominant = np.argmax(fractions, axis=1)
    out["dominant_cation"] = [ELEMENT_ORDER[idx] if ok else "none" for idx, ok in zip(dominant, has_cation)]
    out["anion_family"] = out["anion"].map(infer_anion_family) if "anion" in out else "other"
    out["motif_family"] = out["motif_space"].map(motif_family) if "motif_space" in out else "other motifs"

    piezo = (
        0.62 * robust01(out["predicted_e_ij_max"], lower=0.005, upper=0.999)
        + 0.18 * robust01(out["predicted_eps_ionic_avg"], lower=0.005, upper=0.999)
        + 0.20 * robust01(out["score_piezo"], lower=0.005, upper=0.999)
    )
    polar = (
        0.58 * robust01(out["predicted_ferro_polarization_uC_cm2"], lower=0.005, upper=0.999)
        + 0.20 * robust01(out["predicted_ferro_polar_bandgap_eV"], lower=0.005, upper=0.999)
        + 0.22 * robust01(out["score_polar"], lower=0.005, upper=0.999)
    )
    multi = np.sqrt(np.clip(piezo.to_numpy(dtype=float), 0, 1) * np.clip(polar.to_numpy(dtype=float), 0, 1))
    out["_piezo"] = piezo.to_numpy(dtype=float)
    out["_polar"] = polar.to_numpy(dtype=float)
    out["_multi"] = np.clip(multi, 0, 1)
    out["_intensity"] = np.maximum.reduce([out["_piezo"].to_numpy(), out["_polar"].to_numpy(), out["_multi"].to_numpy()])
    out[["_r", "_g", "_b"]] = functional_rgb(out["_piezo"].to_numpy(), out["_polar"].to_numpy(), out["_multi"].to_numpy())
    response_piezo = np.power(robust01(out["_piezo"], lower=0.02, upper=0.995).to_numpy(dtype=float), 0.88)
    response_polar = np.power(robust01(out["_polar"], lower=0.02, upper=0.995).to_numpy(dtype=float), 0.88)
    response_weights, response_mag = integrated_response_components(response_piezo, response_polar)
    raw_axis = response_polar / (response_piezo + response_polar + 1e-12)
    raw_balance = 1.0 - np.abs(response_piezo - response_polar) / (response_piezo + response_polar + 1e-12)
    raw_synergy = np.sqrt(response_piezo * response_polar) * np.power(np.clip(raw_balance, 0, 1), 1.85)
    response_axis = robust01(pd.Series(raw_axis, index=out.index), lower=0.06, upper=0.96).to_numpy(dtype=float)
    response_synergy = np.power(robust01(pd.Series(raw_synergy, index=out.index), lower=0.18, upper=0.995).to_numpy(dtype=float), 1.28)
    equalized = np.column_stack(
        [
            robust01(pd.Series(response_weights[:, i], index=out.index), lower=0.03, upper=0.995).to_numpy(dtype=float)
            for i in range(response_weights.shape[1])
        ]
    )
    visual_weights = 0.64 * equalized + 0.36 * response_weights
    visual_weights = np.power(np.clip(visual_weights, 0, None), 1.38) + 1e-12
    visual_weights = visual_weights / visual_weights.sum(axis=1, keepdims=True)
    out["_response_piezo"] = response_piezo
    out["_response_polar"] = response_polar
    out["_response_axis"] = response_axis
    out["_response_synergy"] = response_synergy
    out["_response_w_piezo"] = visual_weights[:, 0]
    out["_response_w_synergy"] = visual_weights[:, 1]
    out["_response_w_ferro"] = visual_weights[:, 2]
    out["_response_mag"] = robust01(pd.Series(response_mag, index=out.index), lower=0.035, upper=0.995).to_numpy(dtype=float)
    out[["_map_r", "_map_g", "_map_b"]] = property_response_rgb(out)
    return out


def composition_vertices(radius: float = 1.0) -> Tuple[MplPath, np.ndarray]:
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, len(ELEMENT_ORDER), endpoint=False)
    vertices = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    path_vertices = np.vstack([vertices, vertices[0]])
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(path_vertices) - 2) + [MplPath.CLOSEPOLY]
    return MplPath(path_vertices, codes), vertices


def radviz_coordinates(df: pd.DataFrame, vertices: np.ndarray) -> np.ndarray:
    return cation_fraction_matrix(df) @ vertices


def add_polygon_frame(ax: mpl.axes.Axes, vertices: np.ndarray, path: MplPath) -> PathPatch:
    patch = PathPatch(path, facecolor=PANEL, edgecolor="none", zorder=0)
    ax.add_patch(patch)
    for frac in (0.25, 0.50, 0.75, 1.00):
        ring = vertices * frac
        closed = np.vstack([ring, ring[0]])
        ax.plot(closed[:, 0], closed[:, 1], color=GRID, lw=0.55 if frac < 1 else 1.15, zorder=1)
    for vx, vy in vertices:
        ax.plot([0, vx], [0, vy], color="#C6D3E1", lw=0.45, zorder=1)
    for el, (vx, vy) in zip(ELEMENT_ORDER, vertices):
        ax.text(
            1.16 * vx,
            1.16 * vy,
            el,
            ha="center",
            va="center",
            fontsize=18.0,
            fontweight="bold",
            color=INK,
            path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
            zorder=10,
        )
    return patch


def draw_mean_polygon(
    ax: mpl.axes.Axes,
    vertices: np.ndarray,
    data: pd.DataFrame,
    score_col: str,
    color: str,
    label: str,
    linestyle: str,
    n: int = 45,
) -> Optional[Line2D]:
    if data.empty:
        return None
    top = data.nlargest(min(n, len(data)), score_col)
    if top.empty:
        return None
    fractions = cation_fraction_matrix(top).mean(axis=0)
    coords = vertices * fractions[:, None]
    closed = np.vstack([coords, coords[0]])
    ax.fill(closed[:, 0], closed[:, 1], color=color, alpha=0.12, zorder=6)
    ax.plot(closed[:, 0], closed[:, 1], color=color, lw=2.15, ls=linestyle, zorder=8)
    ax.scatter(coords[:, 0], coords[:, 1], s=20, facecolor="white", edgecolor=color, linewidth=0.95, zorder=9)
    return Line2D([0], [0], color=color, lw=2.15, ls=linestyle, label=label)


def draw_cooptimized_region(
    ax: mpl.axes.Axes,
    data: pd.DataFrame,
    color: str = "#7CFF00",
    n: int = 110,
) -> Optional[Line2D]:
    multi_cut = max(float(data["_multi"].quantile(0.992)), 0.62)
    piezo_cut = float(data["_piezo"].quantile(0.78))
    polar_cut = float(data["_polar"].quantile(0.78))
    top = data[(data["_multi"] >= multi_cut) & (data["_piezo"] >= piezo_cut) & (data["_polar"] >= polar_cut)]
    if len(top) < 12:
        top = data.nlargest(min(n, len(data)), "_multi")
    top = top.nlargest(min(n, len(top)), "_multi").dropna(subset=["_x", "_y"])
    points = top[["_x", "_y"]].drop_duplicates().to_numpy(dtype=float)
    if len(points) < 3:
        return None

    try:
        from scipy.spatial import ConvexHull

        hull = ConvexHull(points)
        ring = points[hull.vertices]
    except Exception:
        center = points.mean(axis=0)
        order = np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
        ring = points[order]

    closed = np.vstack([ring, ring[0]])
    ax.fill(closed[:, 0], closed[:, 1], color=color, alpha=0.10, zorder=6)
    ax.plot(
        closed[:, 0],
        closed[:, 1],
        color=color,
        lw=3.2,
        ls="-",
        zorder=9,
        path_effects=[
            pe.Stroke(linewidth=7.0, foreground=INK, alpha=0.25),
            pe.Stroke(linewidth=5.5, foreground="white", alpha=0.95),
            pe.Normal(),
        ],
    )
    return Line2D([0], [0], color=color, lw=3.2, label="co-optimized region")


def pareto_frontier(x: Sequence[float], y: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    ok = np.isfinite(xv) & np.isfinite(yv)
    xv = xv[ok]
    yv = yv[ok]
    if xv.size == 0:
        return np.array([]), np.array([])
    order = np.argsort(xv)[::-1]
    keep: list[int] = []
    best_y = -np.inf
    for idx in order:
        if yv[idx] > best_y + 1e-12:
            keep.append(idx)
            best_y = yv[idx]
    keep = sorted(keep, key=lambda i: xv[i])
    return xv[keep], yv[keep]


def anion_handles(
    facecolor: str = "#94A3B8",
    edgecolor: str = "none",
    families: Optional[Sequence[str]] = None,
    markersize: float = 7.8,
) -> list[Line2D]:
    allowed = set(families) if families is not None else set(ANION_STYLES)
    return [
        Line2D(
            [0],
            [0],
            marker=spec["marker"],
            color="none",
            markerfacecolor=facecolor,
            markeredgecolor=edgecolor,
            markersize=markersize,
            label=spec["label"],
            linestyle="None",
            markeredgewidth=1.35,
        )
        for family, spec in ANION_STYLES.items()
        if family != "other" and family in allowed
    ]


def legend_box(ax: mpl.axes.Axes, handles: list[Line2D], title: Optional[str], anchor: tuple[float, float], loc: str) -> mpl.legend.Legend:
    legend = ax.legend(
        handles=handles,
        title=title if title else None,
        loc=loc,
        bbox_to_anchor=anchor,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fontsize=11.5,
        title_fontsize=12.5,
        borderpad=0.45,
        labelspacing=0.38,
        handletextpad=0.38,
    )
    legend.get_frame().set_linewidth(0.8)
    for text in legend.get_texts():
        text.set_fontweight("bold")
    if legend.get_title() and legend.get_title().get_text():
        legend.get_title().set_fontweight("bold")
    return legend


def annotate_candidates(ax: mpl.axes.Axes, rows: pd.DataFrame, x_col: str, y_col: str, n: int = 2) -> None:
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xspan = max(xlim[1] - xlim[0], 1e-9)
    yspan = max(ylim[1] - ylim[0], 1e-9)
    for k, (_, row) in enumerate(rows.head(n).iterrows()):
        x = float(row[x_col])
        y = float(row[y_col])
        xr = (x - xlim[0]) / xspan
        yr = (y - ylim[0]) / yspan
        dx = -0.13 * xspan if xr > 0.68 else 0.08 * xspan
        dy = -0.07 * yspan if yr > 0.72 else (0.07 - 0.03 * (k % 2)) * yspan
        ax.annotate(
            math_formula(row["formula"]),
            xy=(x, y),
            xytext=(x + dx, y + dy),
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.75, shrinkA=2, shrinkB=2),
            fontsize=10.5,
            fontweight="bold",
            ha="right" if dx < 0 else "left",
            va="center",
            color=INK,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#CBD5E1", lw=0.7, alpha=0.94),
            zorder=12,
        )


def style_property_axis(ax: mpl.axes.Axes) -> None:
    ax.set_facecolor("#FBFCFE")
    ax.grid(True, color="#D9E2EC", alpha=0.75, lw=0.65)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for spine in ax.spines.values():
        spine.set_color("#334155")
        spine.set_linewidth(1.15)
    ax.tick_params(colors=INK, direction="in", top=True, right=True, length=4.8, width=1.05, labelsize=12.0)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")


def cation_colors(rows: pd.DataFrame) -> np.ndarray:
    return rows["dominant_cation"].map(ELEMENT_COLORS).fillna(MUTED).to_numpy()


def smooth_masked_grid(grid: np.ndarray, sigma: float = 1.05) -> np.ndarray:
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:
        return grid
    mask = np.isfinite(grid)
    if not mask.any():
        return grid
    filled = np.where(mask, grid, 0.0)
    weights = gaussian_filter(mask.astype(float), sigma=sigma, mode="nearest")
    values = gaussian_filter(filled, sigma=sigma, mode="nearest")
    return np.divide(values, weights, out=np.full_like(grid, np.nan, dtype=float), where=weights > 1e-4)


def smooth_count_grid(grid: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:
        return np.asarray(grid, dtype=float)
    return gaussian_filter(np.asarray(grid, dtype=float), sigma=sigma, mode="nearest")


def add_composition_strip(
    ax: mpl.axes.Axes,
    rows: pd.DataFrame,
    title: str,
    bounds: tuple[float, float, float, float],
) -> None:
    if rows.empty:
        return
    fractions = cation_fraction_matrix(rows).mean(axis=0)
    total = fractions.sum()
    if total <= 0:
        return
    fractions = fractions / total

    inset = ax.inset_axes(bounds)
    inset.set_facecolor((1, 1, 1, 0.92))
    for spine in inset.spines.values():
        spine.set_color("#CBD5E1")
        spine.set_linewidth(0.65)
    inset.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=1.4)
    inset.set_xlim(0, 1)
    inset.set_ylim(-0.55, 0.62)
    inset.set_yticks([])
    inset.set_xticks([0, 0.5, 1.0])
    inset.set_xticklabels(["0", "0.5", "1"], fontsize=9.0, fontweight="bold", color=MUTED)
    inset.tick_params(axis="x", direction="in", length=2.0, width=0.55, pad=1.0, colors=MUTED)

    left = 0.0
    for el, frac in zip(ELEMENT_ORDER, fractions):
        if frac < 0.006:
            left += frac
            continue
        inset.barh(
            0,
            frac,
            left=left,
            height=0.42,
            color=ELEMENT_COLORS[el],
            edgecolor="white",
            linewidth=0.5,
        )
        if frac >= 0.075:
            inset.text(
                left + frac / 2,
                0,
                el,
                ha="center",
                va="center",
                fontsize=9.0,
                fontweight="bold",
                color="white",
                path_effects=[pe.withStroke(linewidth=1.25, foreground="black", alpha=0.28)],
            )
        left += frac


def weighted_response_surface(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    value_col: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    bins: int = 112,
    sigma: float = 1.1,
    min_density_quantile: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xedges = np.linspace(xlim[0], xlim[1], bins)
    yedges = np.linspace(ylim[0], ylim[1], bins)
    count, _, _ = np.histogram2d(data[x_col], data[y_col], bins=[xedges, yedges])
    weighted, _, _ = np.histogram2d(data[x_col], data[y_col], bins=[xedges, yedges], weights=data[value_col])
    mean = np.divide(weighted, count, out=np.full_like(weighted, np.nan, dtype=float), where=count > 0)
    mean = smooth_masked_grid(mean, sigma=sigma)
    count_smooth = smooth_count_grid(count, sigma=sigma)
    positive = count_smooth[count_smooth > 0]
    if positive.size:
        mean[count_smooth < np.nanquantile(positive, min_density_quantile)] = np.nan
    xcenters = 0.5 * (xedges[:-1] + xedges[1:])
    ycenters = 0.5 * (yedges[:-1] + yedges[1:])
    finite = mean[np.isfinite(mean)]
    if finite.size:
        lo, hi = np.nanquantile(finite, [0.025, 0.995])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
            lo, hi = 0.0, 1.0
    else:
        lo, hi = 0.0, 1.0
    levels = np.linspace(lo, hi, 22)
    return xcenters, ycenters, mean, count_smooth, levels


def x_quantile_corridor(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    xlim: tuple[float, float],
    bins: int = 28,
    min_count: int = 28,
) -> pd.DataFrame:
    edges = np.linspace(xlim[0], xlim[1], bins + 1)
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right == edges[-1]:
            sub = data[data[x_col].between(left, right)]
        else:
            sub = data[(data[x_col] >= left) & (data[x_col] < right)]
        y = pd.to_numeric(sub[y_col], errors="coerce").dropna()
        if len(y) < min_count:
            continue
        q05, q20, q50, q80, q95 = np.nanquantile(y, [0.05, 0.20, 0.50, 0.80, 0.95])
        rows.append(
            {
                "x": 0.5 * (left + right),
                "q05": q05,
                "q20": q20,
                "q50": q50,
                "q80": q80,
                "q95": q95,
                "n": len(y),
            }
        )
    return pd.DataFrame(rows)


def add_composition_glyph(
    ax: mpl.axes.Axes,
    row: pd.Series,
    x_col: str,
    y_col: str,
    size: float = 21,
    zorder: int = 13,
) -> None:
    fractions = pd.to_numeric(row[[f"{el}_frac" for el in ELEMENT_ORDER]], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    total = fractions.sum()
    if total <= 0:
        return
    fractions = fractions / total

    pad = 2
    box = size + 2 * pad
    center = box / 2
    radius = size / 2
    drawing = DrawingArea(box, box, 0, 0)
    start = 90.0
    for el, frac in zip(ELEMENT_ORDER, fractions):
        if frac <= 0:
            continue
        end = start + 360.0 * float(frac)
        drawing.add_artist(
            Wedge(
                (center, center),
                radius,
                start,
                end,
                facecolor=ELEMENT_COLORS[el],
                edgecolor="white",
                linewidth=0.35,
            )
        )
        start = end
    drawing.add_artist(Circle((center, center), radius, facecolor="none", edgecolor=INK, linewidth=0.8))
    drawing.add_artist(Circle((center, center), radius * 0.34, facecolor="white", edgecolor=INK, linewidth=0.45))
    ab = AnnotationBbox(
        drawing,
        (float(row[x_col]), float(row[y_col])),
        frameon=False,
        pad=0,
        box_alignment=(0.5, 0.5),
        zorder=zorder,
    )
    ax.add_artist(ab)


def add_candidate_glyphs(
    ax: mpl.axes.Axes,
    rows: pd.DataFrame,
    x_col: str,
    y_col: str,
    n: int,
    marker_size: float,
    center_marker: str,
) -> None:
    selected = rows.head(n)
    for _, row in selected.iterrows():
        add_composition_glyph(ax, row, x_col, y_col, size=marker_size, zorder=12)
    for family, spec in ANION_STYLES.items():
        sub = selected[selected["anion_family"].eq(family)]
        if sub.empty:
            continue
        ax.scatter(
            sub[x_col],
            sub[y_col],
            s=11,
            marker=spec["marker"] if center_marker == "anion" else center_marker,
            facecolor=TOP,
            edgecolor=INK,
            linewidth=0.65,
            zorder=14,
        )


def format_signal_colorbar(cbar: mpl.colorbar.Colorbar, levels: np.ndarray) -> None:
    ticks = np.linspace(float(levels[0]), float(levels[-1]), 5)
    cbar.set_ticks(ticks)
    cbar.ax.set_yticklabels([f"{tick:.2f}" for tick in ticks])
    cbar.ax.tick_params(labelsize=12.5, width=1.05, length=4.5)
    for label in cbar.ax.get_yticklabels():
        label.set_fontweight("bold")
    cbar.outline.set_linewidth(0.7)


def plot_integrated_functionality_polygon(data: pd.DataFrame, output_path: Path) -> None:
    path, vertices = composition_vertices()
    coords = radviz_coordinates(data, vertices)
    data = data.copy()
    data["_x"] = coords[:, 0]
    data["_y"] = coords[:, 1]

    fig, ax = plt.subplots(figsize=(7.2, 5.6), constrained_layout=True)
    patch = add_polygon_frame(ax, vertices, path)

    background = data.sample(n=min(len(data), 6000), random_state=17) if len(data) > 6000 else data
    for family, spec in ANION_STYLES.items():
        sub = background[background["anion_family"].eq(family)]
        if sub.empty:
            continue
        faces, _, sizes, _ = integrated_marker_style(sub)
        faces[:, :3] = np.asarray(to_rgb("#CBD5E1"))
        faces[:, 3] = np.minimum(faces[:, 3], 0.11)
        bg = ax.scatter(
            sub["_x"],
            sub["_y"],
            s=np.minimum(sizes, 9.0),
            marker=spec["marker"],
            c=faces,
            edgecolor="none",
            rasterized=True,
            zorder=2,
        )
        bg.set_clip_path(patch)

    focus_floor = max(0.38, float(np.nanquantile(data["_intensity"], 0.91)))
    focus = data[data["_intensity"] >= focus_floor].sort_values("_response_mag" if "_response_mag" in data else "_intensity")
    for family, spec in ANION_STYLES.items():
        sub = focus[focus["anion_family"].eq(family)]
        if sub.empty:
            continue
        faces, edges, sizes, widths = integrated_marker_style(sub)
        fg = ax.scatter(
            sub["_x"],
            sub["_y"],
            s=sizes,
            marker=spec["marker"],
            c=faces,
            edgecolors=edges,
            linewidths=widths,
            rasterized=True,
            zorder=4,
        )
        fg.set_clip_path(patch)

    draw_cooptimized_region(ax, data, color=RESPONSE_COLORS["synergy"])

    top_multi = data.nlargest(8, "_multi")
    ax.scatter(top_multi["_x"], top_multi["_y"], s=126, marker="D", facecolor="white", edgecolor=INK, linewidth=1.15, zorder=10)
    ax.scatter(top_multi["_x"], top_multi["_y"], s=44, marker="D", facecolor=RESPONSE_COLORS["synergy"], edgecolor="none", zorder=11)
    annotate_candidates(ax, top_multi, "_x", "_y", n=2)

    add_integrated_response_key(ax)
    shape_handles = anion_handles(facecolor="white", edgecolor="#475569", families=("oxide", "nitride"))
    legend_box(ax, shape_handles, "anion", (1.02, 0.96), "upper left")

    # ax.set_title("Integrated elemental map of piezo-polar functionality", loc="left", pad=8)
    ax.set_aspect("equal")
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.axis("off")
    save_png(fig, output_path)


def plot_piezo_property_landscape(data: pd.DataFrame, output_path: Path) -> None:
    x_col = "predicted_eps_ionic_avg"
    y_col = "predicted_e_ij_max"
    d = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[x_col, y_col, "_piezo"]).copy()
    d = d[(d[x_col] > 0) & (d[y_col] > 0)].copy()
    if d.empty:
        return

    top = d.nlargest(10, "_piezo")
    xlim = include_values(property_limits(d[x_col]), top[x_col], pad_fraction=0.075)
    ylim = include_values(property_limits(d[y_col], lower=0.005, upper=0.997), top[y_col], pad_fraction=0.075)
    plot_d = d[d[x_col].between(*xlim) & d[y_col].between(*ylim)]

    fig, ax = plt.subplots(figsize=(6.55, 4.70), constrained_layout=True)
    style_property_axis(ax)
    xgrid, ygrid, surface, density, levels = weighted_response_surface(
        plot_d,
        x_col,
        y_col,
        "_polar",
        xlim,
        ylim,
        bins=118,
        sigma=1.18,
        min_density_quantile=0.08,
    )
    levels = np.linspace(0, 1, 31)
    cf = ax.contourf(
        xgrid,
        ygrid,
        np.ma.masked_invalid(surface).T,
        levels=levels,
        cmap=POLAR_CMAP,
        alpha=1.0,
        zorder=1,
    )
    positive_density = density[density > 0]
    if positive_density.size:
        density_levels = np.unique(np.nanquantile(positive_density, [0.62, 0.80, 0.92]).astype(float))
        if len(density_levels):
            ax.contour(
                xgrid,
                ygrid,
                density.T,
                levels=density_levels,
                colors="#0F172A",
                linewidths=0.42,
                alpha=0.22,
                zorder=2,
            )

    corridor = x_quantile_corridor(plot_d, x_col, y_col, xlim, bins=28, min_count=30)
    if not corridor.empty:
        ax.fill_between(corridor["x"], corridor["q05"], corridor["q95"], color="#E0F2FE", alpha=0.28, lw=0, zorder=3)
        ax.fill_between(corridor["x"], corridor["q20"], corridor["q80"], color="#0EA5E9", alpha=0.12, lw=0, zorder=4)
        ax.plot(
            corridor["x"],
            corridor["q50"],
            color=INK,
            lw=1.35,
            zorder=6,
            path_effects=[pe.withStroke(linewidth=3.0, foreground="white", alpha=0.9)],
        )

    focus = d.nlargest(min(180, len(d)), "_piezo").sort_values("_piezo")
    for family, spec in ANION_STYLES.items():
        sub = focus[focus["anion_family"].eq(family)]
        if sub.empty:
            continue
        ax.scatter(
            sub[x_col],
            sub[y_col],
            s=32 + 78 * sub["_piezo"],
            marker=spec["marker"],
            facecolor=cation_colors(sub),
            edgecolor="#111827",
            linewidth=0.42,
            alpha=0.50,
            zorder=7,
        )

    px, py = pareto_frontier(plot_d[x_col], plot_d[y_col])
    if len(px):
        ax.plot(px, py, color="#F1F5F9", lw=4.5, alpha=0.95, zorder=6)
        ax.plot(px, py, color="#E11D48", lw=2.2, ls="-", zorder=7)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    add_candidate_glyphs(ax, top, x_col, y_col, n=5, marker_size=22, center_marker="anion")
    annotate_candidates(ax, top, x_col, y_col, n=1)
    add_composition_strip(ax, top, "top piezo cation mix", (0.58, 0.08, 0.34, 0.13))
    # ax.set_title("Piezoelectric landscape with polar compatibility", loc="left", pad=8)
    ax.set_xlabel(r"$\epsilon_i$", fontsize=14.0, fontweight="bold")
    ax.set_ylabel(r"$e_{ij}^{\max}$ [C m$^{-2}$]", fontsize=14.0, fontweight="bold")
    cbar = fig.colorbar(cf, ax=ax, shrink=0.86, pad=0.025)
    cbar.set_label(r"$C_{\mathrm{polar}}$", fontweight="bold", fontsize=14.5)
    format_signal_colorbar(cbar, levels)

    handles = anion_handles(facecolor="none", edgecolor="#334155", families=d["anion_family"].unique(), markersize=8.8)
    handles.extend(
        [
            Line2D([0], [0], color="#E11D48", lw=3.2, label="trade-off edge"),
        ]
    )
    legend_box(ax, handles, None, (0.02, 0.98), "upper left")
    save_png(fig, output_path)


def plot_polar_property_constellation(data: pd.DataFrame, output_path: Path) -> None:
    x_col = "predicted_ferro_polar_bandgap_eV"
    y_col = "predicted_ferro_polarization_uC_cm2"
    d = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[x_col, y_col, "_polar"]).copy()
    d = d[(d[x_col] > 0) & (d[y_col] > 0)].copy()
    if d.empty:
        return

    top = d.nlargest(10, "_polar")
    xlim = include_values(property_limits(d[x_col]), top[x_col], pad_fraction=0.075)
    ylim = include_values(property_limits(d[y_col], lower=0.005, upper=0.997), top[y_col], pad_fraction=0.095)
    d = d[d[x_col].between(*xlim) & d[y_col].between(*ylim)].copy()

    fig, ax = plt.subplots(figsize=(6.55, 4.70), constrained_layout=True)
    style_property_axis(ax)
    xgrid, ygrid, surface, density, levels = weighted_response_surface(
        d,
        x_col,
        y_col,
        "_piezo",
        xlim,
        ylim,
        bins=124,
        sigma=1.22,
        min_density_quantile=0.09,
    )
    levels = np.linspace(0, 1, 31)
    cf = ax.contourf(
        xgrid,
        ygrid,
        np.ma.masked_invalid(surface).T,
        levels=levels,
        cmap=PIEZO_CMAP,
        alpha=1.0,
        zorder=1,
    )
    finite_surface = surface[np.isfinite(surface)]
    if finite_surface.size:
        tier_levels = np.unique(np.nanquantile(finite_surface, [0.58, 0.76, 0.91]).astype(float))
        if len(tier_levels):
            ax.contour(
                xgrid,
                ygrid,
                np.ma.masked_invalid(surface).T,
                levels=tier_levels,
                colors=["#FFFFFF"] * len(tier_levels),
                linewidths=[0.55, 0.75, 1.0][: len(tier_levels)],
                alpha=0.62,
                zorder=3,
            )
    positive_density = density[density > 0]
    if positive_density.size:
        density_levels = np.unique(np.nanquantile(positive_density, [0.78, 0.91]).astype(float))
        if len(density_levels):
            ax.contour(
                xgrid,
                ygrid,
                density.T,
                levels=density_levels,
                colors="#111827",
                linewidths=0.40,
                alpha=0.25,
                zorder=4,
            )

    focus = d.nlargest(min(160, len(d)), "_polar").sort_values("_polar")
    for family, spec in ANION_STYLES.items():
        sub = focus[focus["anion_family"].eq(family)]
        if sub.empty:
            continue
        ax.scatter(
            sub[x_col],
            sub[y_col],
            s=34 + 84 * sub["_polar"],
            marker=spec["marker"],
            facecolor=cation_colors(sub),
            edgecolor="#F8FAFC",
            linewidth=0.78,
            alpha=0.68,
            zorder=6,
        )

    px, py = pareto_frontier(d[x_col], d[y_col])
    if len(px):
        ax.fill_between(px, py, ylim[1], color="#FFF7AD", alpha=0.25, lw=0, zorder=5)
        ax.plot(px, py, color="#F1F5F9", lw=4.5, alpha=0.95, zorder=6)
        ax.plot(px, py, color="#2563EB", lw=2.2, ls="-", zorder=7)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    add_candidate_glyphs(ax, top, x_col, y_col, n=6, marker_size=22, center_marker="anion")
    annotate_candidates(ax, top, x_col, y_col, n=1)
    add_composition_strip(ax, top, "top polar cation mix", (0.06, 0.08, 0.36, 0.13))
    # ax.set_title("Polar landscape with piezo compatibility", loc="left", pad=8)
    ax.set_xlabel(r"$E_g^p$ [eV]", fontsize=14.0, fontweight="bold")
    ax.set_ylabel(r"$P$ [$\mu$C cm$^{-2}$]", fontsize=14.0, fontweight="bold")
    cbar = fig.colorbar(cf, ax=ax, shrink=0.86, pad=0.025)
    cbar.set_label(r"$C_{\mathrm{piezo}}$", fontweight="bold", fontsize=14.5)
    format_signal_colorbar(cbar, levels)

    handles = anion_handles(facecolor=MUTED, edgecolor="white", families=d["anion_family"].unique(), markersize=8.8)
    handles.extend(
        [
            Line2D([0], [0], color="#2563EB", lw=2.2, label="trade-off edge"),
        ]
    )
    legend_box(ax, handles, None, (0.98, 0.98), "upper right")
    save_png(fig, output_path)


def load_screening_table(results_dir: Path, delta_x: str) -> pd.DataFrame:
    raw_path = results_dir / f"all_candidates_raw_dx{delta_x}.csv"
    if raw_path.exists():
        return pd.read_csv(raw_path)

    paths = sorted(results_dir.glob(f"*_candidates_dx{delta_x}.csv"))
    if not paths:
        print(f"Error: no screening CSV found for dx{delta_x} in {results_dir}")
        sys.exit(1)
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True).drop_duplicates("formula")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--delta-x", type=str, default="0.05", help="Composition step suffix used in screening CSV filenames.")
    parser.add_argument("--keep-legacy", action="store_true", help="Do not delete older redundant plot PNGs.")
    args = parser.parse_args()

    configure_style()
    results_dir = args.results_dir.expanduser().resolve()
    if not results_dir.exists():
        print(f"Error: results directory {results_dir} not found. Run candidate_screening.py first.")
        sys.exit(1)

    if not args.keep_legacy:
        cleanup_plot_outputs(results_dir)

    data = prepare_screening_data(load_screening_table(results_dir, args.delta_x))
    print(f"Loaded {len(data)} candidates. Anion families: {data['anion_family'].value_counts().to_dict()}")
    plot_integrated_functionality_polygon(data, results_dir / "integrated_functionality_polygon.png")
    plot_piezo_property_landscape(data, results_dir / "piezo_property_landscape.png")
    plot_polar_property_constellation(data, results_dir / "polar_property_constellation.png")
    print(f"\nRefined PNG figures saved in {results_dir}")


if __name__ == "__main__":
    main()
