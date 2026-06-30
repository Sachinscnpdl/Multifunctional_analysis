"""Build presentation-grade figures from saved training outputs using non-Cartesian plots.

The script reads saved metrics/prediction artifacts and generates advanced, circular,
network-driven, or radial visualizations, completely avoiding standard X-Y Cartesian grids.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TargetSpec:
    key: str
    title: str
    symbol: str
    family: str
    include_in_summary: bool = True


TARGETS: Tuple[TargetSpec, ...] = (
    TargetSpec("dielectric_electronic_eps_electronic_avg", "Electronic dielectric", r"$\epsilon_e$", "Dielectric"),
    TargetSpec("dielectric_ionic_eps_ionic_avg", "Ionic dielectric", r"$\epsilon_i$", "Dielectric"),
    TargetSpec("dielectric_total_direct_eps_total_avg", "Total dielectric", r"$\epsilon_{\mathrm{total}}$", "Dielectric"),
    TargetSpec("ferroelectric_polarization_polarization_uC_cm2", "Polarization", r"$P$", "Ferroelectric"),
    TargetSpec("ferroelectric_polar_bandgap_polar_bandgap_eV", "Polar band gap", r"$E_g^p$", "Ferroelectric"),
    TargetSpec("piezoelectric_e_ij_max", "Piezoelectric response", r"$e_{ij}^{\max}$", "Piezoelectric"),
    TargetSpec("dielectric_total_pre_for_ionic_eps_total_avg", "Total dielectric prior", r"$\epsilon_{\mathrm{total}}$", "Dielectric", False),
)


COLORS = {
    "ink": "#0F172A",
    "muted": "#64748B",
    "grid": "#F1F5F9",
    "bulk": "#2A6F97",
    "tail": "#2A6F97",
    "accent": "#2A9D8F",
    "amber": "#F4A261",
    "purple": "#7A5195",
    "paper": "#FFFFFF",
}

TARGET_PALETTES = {
    "dielectric_electronic_eps_electronic_avg": ("#22D3EE", "#0891B2", "#164E63"),
    "dielectric_ionic_eps_ionic_avg": ("#4ADE80", "#16A34A", "#14532D"),
    "dielectric_total_direct_eps_total_avg": ("#60A5FA", "#2563EB", "#1E3A8A"),
    "ferroelectric_polarization_polarization_uC_cm2": ("#FB7185", "#E11D48", "#881337"),
    "ferroelectric_polar_bandgap_polar_bandgap_eV": ("#C084FC", "#9333EA", "#581C87"),
    "piezoelectric_e_ij_max": ("#D9F99D", "#84CC16", "#4D7C0F"),
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 900,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.weight": "bold",
            "text.color": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "axes.edgecolor": COLORS["muted"],
            "axes.linewidth": 0.8,
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: mpl.figure.Figure, path: Path, formats: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ["png"]:
        fig.savefig(path.with_suffix(f".{fmt}"), facecolor=COLORS["paper"], dpi=900)
    plt.close(fig)


def fmt_value(x: float, decimals_small: int = 2) -> str:
    if not np.isfinite(x):
        return "n/a"
    ax = abs(float(x))
    if ax >= 100:
        return f"{x:.0f}"
    if ax >= 10:
        return f"{x:.1f}"
    return f"{x:.{decimals_small}f}"


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {"n": 0, "r2": np.nan, "mae": np.nan, "rmse": np.nan, "bias": np.nan, "q90_mae": np.nan}
    resid = p - y
    denom = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / denom if denom > 0 else np.nan
    q90 = float(np.quantile(y, 0.90)) if len(y) >= 10 else float(np.max(y))
    tail = y >= q90
    return {
        "n": float(len(y)),
        "r2": float(r2),
        "mae": float(np.mean(np.abs(resid))),
        "rmse": float(np.sqrt(np.mean(resid**2))),
        "bias": float(np.mean(resid)),
        "q90_mae": float(np.mean(np.abs(resid[tail]))) if np.any(tail) else np.nan,
        "q90_bias": float(np.mean(resid[tail])) if np.any(tail) else np.nan,
    }


def set_plot_style() -> None:
    configure_style()


def target_symbol(target: str) -> str:
    mapping = {
        "eps_ionic_avg": r"$\epsilon_i$",
        "eps_electronic_avg": r"$\epsilon_e$",
        "eps_total_avg": r"$\epsilon_{\mathrm{total}}$",
        "e_ij_max": r"$e_{ij}^{\max}$",
        "polarization_uC_cm2": r"$P$",
        "polar_bandgap_eV": r"$E_g^{p}$",
        "energy_diff_eV_atom": r"$\Delta E$",
        "dielectric_electronic_eps_electronic_avg": r"$\epsilon_e$",
        "dielectric_ionic_eps_ionic_avg": r"$\epsilon_i$",
        "dielectric_total_direct_eps_total_avg": r"$\epsilon_{\mathrm{total}}$",
        "ferroelectric_polarization_polarization_uC_cm2": r"$P$",
        "ferroelectric_polar_bandgap_polar_bandgap_eV": r"$E_g^p$",
        "piezoelectric_e_ij_max": r"$e_{ij}^{\max}$",
    }
    return mapping.get(str(target), str(target))


def title_symbol(title: str) -> str:
    t = str(title)
    replacements = [
        ("dielectric_ionic", r"dielectric: $\epsilon_i$"),
        ("dielectric_electronic", r"dielectric: $\epsilon_e$"),
        ("dielectric_total", r"dielectric: $\epsilon_{\mathrm{total}}$"),
        ("piezoelectric", "piezoelectric"),
        ("ferroelectric_polarization", r"ferroelectric: $P$"),
        ("ferroelectric_polar_bandgap", r"ferroelectric: $E_g^{p}$"),
        ("eps_ionic_avg", r"$\epsilon_i$"),
        ("eps_electronic_avg", r"$\epsilon_e$"),
        ("eps_total_avg", r"$\epsilon_{\mathrm{total}}$"),
        ("e_ij_max", r"$e_{ij}^{\max}$"),
        ("polarization_uC_cm2", r"$P$"),
        ("polar_bandgap_eV", r"$E_g^{p}$"),
        ("energy_diff_eV_atom", r"$\Delta E$"),
    ]
    for raw, sym in replacements:
        t = t.replace(raw, sym)
    return t


def _same_axis_ticks(mn: float, mx: float, nbins: int = 6) -> np.ndarray:
    return np.linspace(mn, mx, nbins)


def _parity_limits_and_ticks(y: np.ndarray, p: np.ndarray, nbins: int = 6) -> Tuple[float, float, np.ndarray]:
    vals = np.asarray(np.concatenate([y, p]), dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 0.0, 1.0, np.linspace(0.0, 1.0, nbins)
    mn = float(np.nanmin(vals))
    mx = float(np.nanmax(vals))
    ticks = np.linspace(mn, mx, nbins)
    return mn, mx, ticks


def _clean_xy(y: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    return y[mask], p[mask]


def plot_learning_curve(hist: Dict[str, List[float]], path: Path, title: str) -> None:
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    
    train_loss = hist.get("train_loss", [])
    val_loss = hist.get("val_loss", [])
    
    if not train_loss:
        return
        
    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    ax.axis("off")
    
    n_epochs = len(train_loss)
    theta = np.linspace(0.0, 2.5 * 2 * np.pi, n_epochs)
    angles = np.pi / 2 - theta
    
    all_vals = np.concatenate([train_loss, val_loss]) if len(val_loss) > 0 else np.array(train_loss)
    val_min, val_max = all_vals.min(), all_vals.max()
    val_range = val_max - val_min if val_max - val_min > 1e-6 else 1.0
    
    r_train = 0.25 + 0.70 * (np.array(train_loss) - val_min) / val_range
    x_train = r_train * np.cos(angles)
    y_train = r_train * np.sin(angles)
    
    ax.plot(x_train, y_train, color="#1B4965", lw=2.4, label="Train", zorder=3)
    
    if len(val_loss) == n_epochs:
        r_val = 0.25 + 0.70 * (np.array(val_loss) - val_min) / val_range
        x_val = r_val * np.cos(angles)
        y_val = r_val * np.sin(angles)
        ax.plot(x_val, y_val, color="#D95F02", lw=2.4, label="Validation", zorder=3)
        
    for pct in [0, 0.25, 0.50, 0.75, 1.0]:
        idx = min(n_epochs - 1, int(pct * n_epochs))
        angle = angles[idx]
        ax.plot([0, 1.15 * np.cos(angle)], [0, 1.15 * np.sin(angle)], color="#E2E8F0", ls="--", lw=0.7, zorder=1)
        ax.text(1.22 * np.cos(angle), 1.22 * np.sin(angle), f"Ep {int(pct*n_epochs)}",
                ha="center", va="center", fontsize=8.0, color=COLORS["muted"])
                
    for r_tick in [0.25, 0.625, 1.0]:
        circle_theta = np.linspace(0, 2*np.pi, 150)
        ax.plot(r_tick * np.cos(circle_theta), r_tick * np.sin(circle_theta), color="#F1F5F9", lw=0.8, zorder=1)
        
    ax.scatter(0, 0, s=1400, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0, zorder=4)
    final_val = val_loss[-1] if len(val_loss) > 0 else train_loss[-1]
    ax.text(0, 0, f"LOSS\n{final_val:.4f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color=COLORS["ink"], zorder=5)
    
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    
    ax.set_title(f"Loss Convergence Spiral\n{title_symbol(title)}", pad=12, fontsize=12, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=True, edgecolor="#F1F5F9", facecolor="white", fontsize=9.0)
    
    fig.savefig(path, dpi=900, bbox_inches="tight", facecolor=COLORS["paper"])
    plt.close(fig)


def plot_parity(y: np.ndarray, p: np.ndarray, path: Path, title: str, target: str) -> None:
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    
    sym = target_symbol(target)
    spec = TargetSpec(key=target, title=title_symbol(title), symbol=sym, family="", include_in_summary=True)
    
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    df = pd.DataFrame({"y_true_original": y, "y_pred_original": p})
    draw_parity_panel(ax, df, spec, compact=False)
    
    fig.savefig(path, dpi=900, bbox_inches="tight", facecolor=COLORS["paper"])
    plt.close(fig)


def plot_residual_vs_true(y: np.ndarray, p: np.ndarray, path: Path, title: str, target: str) -> None:
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    y, p = _clean_xy(y, p)
    if len(y) == 0:
        return
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.axis("off")
    
    sort_idx = np.argsort(y)
    y_sorted = y[sort_idx]
    residuals = p[sort_idx] - y_sorted
    
    max_pts = 350
    if len(y_sorted) > max_pts:
        indices = np.linspace(0, len(y_sorted) - 1, max_pts, dtype=int)
        y_sorted = y_sorted[indices]
        residuals = residuals[indices]
        
    M = len(y_sorted)
    angles = np.pi/2 - 2 * np.pi * (np.arange(M) / M)
    
    R_base = 1.0
    circle_theta = np.linspace(0, 2*np.pi, 200)
    ax.plot(R_base * np.cos(circle_theta), R_base * np.sin(circle_theta), color="#64748B", lw=1.2, ls="--", alpha=0.7, zorder=3)
    
    max_res = np.abs(residuals).max() if np.abs(residuals).max() > 1e-6 else 1.0
    radii = R_base + 0.35 * residuals / max_res
    
    x_base = R_base * np.cos(angles)
    y_base = R_base * np.sin(angles)
    x_res = radii * np.cos(angles)
    y_res = radii * np.sin(angles)
    
    for r_tick in [R_base - 0.35, R_base + 0.35]:
        ax.plot(r_tick * np.cos(circle_theta), r_tick * np.sin(circle_theta), color="#F1F5F9", lw=0.8, zorder=1)
        
    cmap = plt.cm.bwr
    for i in range(M):
        norm_res = (residuals[i] / max_res + 1.0) / 2.0
        spoke_color = cmap(norm_res)
        ax.plot([x_base[i], x_res[i]], [y_base[i], y_res[i]], color=spoke_color, lw=0.6, alpha=0.5, zorder=2)
        
    colors_nodes = cmap((residuals / max_res + 1.0) / 2.0)
    ax.scatter(x_res, y_res, s=10.0, color=colors_nodes, edgecolor="white", lw=0.3, zorder=4)
    
    ax.scatter(0, 0, s=1000, facecolor="#F8FAFC", edgecolor="#E2E8F0", lw=0.8, zorder=5)
    ax.text(0, 0.04, "RESIDUAL\nHORIZON", ha="center", va="center", fontsize=8.0, fontweight="bold", color=COLORS["ink"], zorder=6)
    ax.text(0, -0.08, f"Max {max_res:.2f}", ha="center", va="center", fontsize=7.0, color=COLORS["muted"], zorder=6)
    
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    
    ax.set_title(f"Circular Wavefront Error Plot: {title_symbol(title)}", pad=12, fontsize=12, fontweight="bold")
    fig.savefig(path, dpi=900, bbox_inches="tight", facecolor=COLORS["paper"])
    plt.close(fig)


def draw_distribution_panel(ax: mpl.axes.Axes, y: np.ndarray, p: np.ndarray, title: str, target: str) -> None:
    y, p = _clean_xy(y, p)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    
    if len(y) == 0:
        return
        
    all_vals = np.concatenate([y, p])
    v_min, v_max = all_vals.min(), all_vals.max()
    bins = np.linspace(v_min, v_max, 16)
    
    hist_y, _ = np.histogram(y, bins=bins)
    hist_p, _ = np.histogram(p, bins=bins)
    
    K = len(bins) - 1
    angles = np.linspace(0.05 * np.pi, 1.95 * np.pi, K + 1)
    
    max_count = max(hist_y.max(), hist_p.max()) if max(hist_y.max(), hist_p.max()) > 0 else 1.0
    r_max = 1.0
    r_min = 0.25
    
    def draw_polar_bar(ax, val, theta0, theta1, color, alpha):
        r = r_min + 0.70 * val / max_count
        t = np.linspace(theta0, theta1, 15)
        xs = np.concatenate([[0], r * np.cos(t), [0]])
        ys = np.concatenate([[0], r * np.sin(t), [0]])
        ax.fill(xs, ys, facecolor=color, edgecolor="white", lw=0.4, alpha=alpha, zorder=3)
        
    for i in range(K):
        t0 = np.pi / 2 - angles[i]
        t1 = np.pi / 2 - angles[i+1]
        
        draw_polar_bar(ax, hist_y[i], t0, t1, "#1B4965", 0.45)
        draw_polar_bar(ax, hist_p[i], t0, t1, "#E76F51", 0.45)
        
    for r_tick in [r_min, r_min + 0.35, r_max]:
        circle_theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(r_tick * np.cos(circle_theta), r_tick * np.sin(circle_theta), color="#F1F5F9", lw=0.7, zorder=1)
        
    for i in [0, int(K/4), int(K/2), int(3*K/4), K]:
        idx = min(K, i)
        t = np.pi / 2 - angles[idx]
        ax.plot([0, 1.12 * np.cos(t)], [0, 1.12 * np.sin(t)], color="#E2E8F0", ls="--", lw=0.6, zorder=1)
        val_bin = bins[idx]
        ax.text(1.20 * np.cos(t), 1.20 * np.sin(t), f"{val_bin:.1f}",
                ha="center", va="center", fontsize=10.5, color=COLORS["muted"], fontweight="bold")
                
    ax.scatter(0, 0, s=800, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8, zorder=5)
    ax.text(0, 0, target_symbol(target), ha="center", va="center", fontsize=14.0, fontweight="bold", color=COLORS["ink"], zorder=6)
    
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")


def plot_prediction_distribution(y: np.ndarray, p: np.ndarray, path: Path, title: str, target: str) -> None:
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    draw_distribution_panel(ax, y, p, f"Density Coxcomb: {title_symbol(title)}", target)
    
    legend_handles = [
        Line2D([0], [0], color="#1B4965", lw=6.0, alpha=0.5, label="True Density"),
        Line2D([0], [0], color="#E76F51", lw=6.0, alpha=0.5, label="Predicted Density")
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=True, edgecolor="#F1F5F9", facecolor="white", fontsize=8.5)
    
    fig.savefig(path, dpi=900, bbox_inches="tight", facecolor=COLORS["paper"])
    plt.close(fig)


def make_distribution_grid(
    predictions: Dict[str, pd.DataFrame],
    out_dir: Path,
    formats: Sequence[str],
) -> None:
    specs = [s for s in TARGETS if s.include_in_summary and s.key in predictions]
    if not specs:
        return
    ncols = 3
    nrows = int(math.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.0, 4.2 * nrows), constrained_layout=True)
    axes_arr = np.atleast_1d(axes).reshape(nrows, ncols)
    for ax, spec in zip(axes_arr.flat, specs):
        df = predictions[spec.key]
        y = pd.to_numeric(df["y_true_original"], errors="coerce").to_numpy(float)
        p = pd.to_numeric(df["y_pred_original"], errors="coerce").to_numpy(float)
        draw_distribution_panel(ax, y, p, spec.title, spec.key)
    for ax in axes_arr.flat[len(specs) :]:
        ax.axis("off")
    save_figure(fig, out_dir / "training_distribution_summary", formats)


def draw_range_mae_panel(ax: mpl.axes.Axes, y: np.ndarray, p: np.ndarray, title: str, target: str) -> None:
    y, p = _clean_xy(y, p)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    
    if len(y) == 0:
        return
        
    if target == "e_ij_max":
        bins = [0.0, 1.0, 3.0, 5.0, np.inf]
        labels = ["[0,1)", "[1,3)", "[3,5)", ">=5"]
    else:
        qs = np.unique(np.quantile(y, [0.0, 0.50, 0.80, 0.90, 1.0]))
        if len(qs) < 3:
            return
        bins = list(qs[:-1]) + [qs[-1] + 1e-12]
        labels = ["q0-50", "q50-80", "q80-90", "q90-100"][: len(bins) - 1]
        
    maes, counts, used_labels = [], [], []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        mask = y >= lo if np.isinf(hi) else ((y >= lo) & (y < hi))
        if int(mask.sum()) == 0:
            continue
        maes.append(float(np.mean(np.abs(p[mask] - y[mask]))))
        counts.append(int(mask.sum()))
        used_labels.append(labels[i])
        
    if not maes:
        return
        
    K = len(maes)
    angles = np.linspace(0, 2*np.pi, K + 1)
    
    max_mae = max(maes) if max(maes) > 0 else 1.0
    r_min = 0.3
    r_max = 1.0
    
    for r_tick in [r_min, r_min + 0.35, r_max]:
        circle_theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(r_tick * np.cos(circle_theta), r_tick * np.sin(circle_theta), color="#F1F5F9", lw=0.7, zorder=1)
        
    cmap = plt.cm.YlOrRd
    
    for i in range(K):
        t0 = np.pi / 2 - angles[i]
        t1 = np.pi / 2 - angles[i+1]
        
        mae_val = maes[i]
        norm_mae = mae_val / max_mae
        color_wedge = cmap(0.25 + 0.75 * norm_mae)
        
        r = r_min + 0.70 * norm_mae
        t = np.linspace(t0, t1, 15)
        xs = np.concatenate([[0], r * np.cos(t), [0]])
        ys = np.concatenate([[0], r * np.sin(t), [0]])
        ax.fill(xs, ys, facecolor=color_wedge, edgecolor="white", lw=0.5, alpha=0.85, zorder=3)
        
        mid_angle = 0.5 * (t0 + t1)
        label_r = r + 0.18
        lx = label_r * np.cos(mid_angle)
        ly = label_r * np.sin(mid_angle)
        
        ax.text(
            lx, ly, f"{used_labels[i]}\n{mae_val:.2f}\nn={counts[i]}",
            ha="center", va="center", fontsize=10.0, fontweight="bold",
            color=COLORS["ink"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#CBD5E1", lw=0.5, alpha=0.9),
            zorder=6
        )
        
    ax.scatter(0, 0, s=900, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8, zorder=5)
    ax.text(0, 0, f"{target_symbol(target)}", ha="center", va="center", fontsize=13.0, fontweight="bold", color=COLORS["ink"], zorder=6)
    
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")


def plot_range_mae(y: np.ndarray, p: np.ndarray, path: Path, title: str, target: str) -> None:
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    draw_range_mae_panel(ax, y, p, f"Radial Error Gauge: {title_symbol(title)}", target)
    
    fig.savefig(path, dpi=900, bbox_inches="tight", facecolor=COLORS["paper"])
    plt.close(fig)


def make_error_profile_grid(
    predictions: Dict[str, pd.DataFrame],
    out_dir: Path,
    formats: Sequence[str],
) -> None:
    specs = [s for s in TARGETS if s.include_in_summary and s.key in predictions]
    if not specs:
        return
    ncols = 3
    nrows = int(math.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.0, 4.2 * nrows), constrained_layout=True)
    axes_arr = np.atleast_1d(axes).reshape(nrows, ncols)
    for ax, spec in zip(axes_arr.flat, specs):
        df = predictions[spec.key]
        y = df["y_true_original"].to_numpy(float)
        p = df["y_pred_original"].to_numpy(float)
        draw_range_mae_panel(ax, y, p, spec.title, spec.key)
    for ax in axes_arr.flat[len(specs) :]:
        ax.axis("off")
    save_figure(fig, out_dir / "training_error_profile_summary", formats)


def load_prediction(results_dir: Path, key: str) -> Optional[pd.DataFrame]:
    path = results_dir / "metrics" / f"{key}_predictions.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    needed = {"y_true_original", "y_pred_original"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def load_all_predictions(results_dir: Path) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for spec in TARGETS:
        df = load_prediction(results_dir, spec.key)
        if df is not None:
            out[spec.key] = df
    return out


def axis_limits(y: np.ndarray, p: np.ndarray) -> Tuple[float, float, np.ndarray]:
    vals = np.concatenate([np.asarray(y, dtype=float), np.asarray(p, dtype=float)])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 0.0, 1.0, np.linspace(0, 1, 5)
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    ticks = np.linspace(lo, hi, 5)
    return lo, hi, ticks


def least_crowded_corner(y: np.ndarray, p: np.ndarray) -> Tuple[float, float, str, str]:
    return 0.04, 0.96, "left", "top"


def draw_parity_panel(
    ax: mpl.axes.Axes,
    df: pd.DataFrame,
    spec: TargetSpec,
    compact: bool = False,
) -> Dict[str, float]:
    y = pd.to_numeric(df["y_true_original"], errors="coerce").to_numpy(dtype=float)
    p = pd.to_numeric(df["y_pred_original"], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]

    metrics = regression_metrics(y, p)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    if len(y) == 0:
        return metrics

    sort_idx = np.argsort(y)
    y_sorted, p_sorted = y[sort_idx], p[sort_idx]

    max_pts = 200 if compact else 450
    if len(y_sorted) > max_pts:
        idx = np.linspace(0, len(y_sorted) - 1, max_pts, dtype=int)
        y_sorted, p_sorted = y_sorted[idx], p_sorted[idx]

    M = len(y_sorted)
    theta = 0.05 * np.pi + 1.90 * np.pi * (np.arange(M) / max(1, M))
    angles = np.pi / 2 - theta

    y_min, y_max = float(y_sorted.min()), float(y_sorted.max())
    y_range = y_max - y_min if y_max - y_min > 1e-6 else 1.0

    p_clipped = np.clip(p_sorted, y_min - 0.2 * y_range, y_max + 0.2 * y_range)

    r_true = 0.45 + 0.60 * (y_sorted - y_min) / y_range
    r_pred = 0.45 + 0.60 * (p_clipped - y_min) / y_range

    x_true = r_true * np.cos(angles)
    y_true = r_true * np.sin(angles)
    x_pred = r_pred * np.cos(angles)
    y_pred = r_pred * np.sin(angles)

    light_c, mid_c, dark_c = TARGET_PALETTES.get(spec.key, ("#DBEAFE", "#3B82F6", "#1E3A8A"))
    lane_cmap = LinearSegmentedColormap.from_list(
        f"{spec.key}_single",
        [(0.0, light_c), (0.5, mid_c), (1.0, dark_c)],
    )

    for r_tick in [0.45, 0.75, 1.05]:
        circle_theta = np.linspace(0, 2 * np.pi, 100)
        ax.plot(
            r_tick * np.cos(circle_theta),
            r_tick * np.sin(circle_theta),
            color="#F1F5F9",
            lw=0.7,
            zorder=1,
        )

    errors = np.abs(p_sorted - y_sorted)
    err_max = errors.max() if errors.max() > 1e-6 else 1.0

    for i in range(M):
        err_norm = float(errors[i] / err_max)
        ax.plot(
            [x_true[i], x_pred[i]],
            [y_true[i], y_pred[i]],
            color=lane_cmap(0.3 + 0.7 * err_norm),
            lw=0.15 + 0.7 * err_norm,
            alpha=0.12 + 0.45 * err_norm,
            zorder=2,
        )

    ax.plot(x_true, y_true, color="#64748B", lw=1.0, ls="--", alpha=0.55, zorder=3)
    ax.scatter(
        x_true,
        y_true,
        s=3.0 if compact else 5.0,
        color="#64748B",
        alpha=0.70,
        edgecolor="none",
        zorder=4,
    )

    value_norm = np.clip((y_sorted - y_min) / y_range, 0.0, 1.0)
    pred_colors = lane_cmap(0.3 + 0.7 * value_norm)

    ax.plot(x_pred, y_pred, color=mid_c, lw=3.0, alpha=0.08, zorder=3)
    ax.plot(x_pred, y_pred, color=mid_c, lw=1.2, alpha=0.90, zorder=4)
    ax.scatter(
        x_pred,
        y_pred,
        s=7.0 if compact else 12.0,
        color=pred_colors,
        alpha=0.80,
        edgecolor="white",
        lw=0.25,
        zorder=5,
    )

    badge_size = 900 if compact else 1300
    ax.scatter(0, 0, s=badge_size, facecolor="#F8FAFC", edgecolor="#E2E8F0", lw=0.9, zorder=6)

    ax.text(
        0.0,
        0.0,
        spec.symbol,
        ha="center",
        va="center",
        fontsize=18.5 if compact else 23.0,
        fontweight="bold",
        color=dark_c,
        zorder=7,
    )

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")

    return metrics


def summarize_predictions(predictions: Dict[str, pd.DataFrame]) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for spec in TARGETS:
        df = predictions.get(spec.key)
        if df is None:
            continue
        y = pd.to_numeric(df["y_true_original"], errors="coerce").to_numpy(dtype=float)
        p = pd.to_numeric(df["y_pred_original"], errors="coerce").to_numpy(dtype=float)
        metrics = regression_metrics(y, p)
        rows.append({"key": spec.key, "title": spec.title, "family": spec.family, **metrics})
    return rows


def make_individual_parity_plots(
    predictions: Dict[str, pd.DataFrame],
    out_dir: Path,
    formats: Sequence[str],
) -> None:
    for spec in TARGETS:
        df = predictions.get(spec.key)
        if df is None:
            continue
        fig, ax = plt.subplots(figsize=(7.0, 7.0))
        draw_parity_panel(ax, df, spec, compact=False)
        fig.tight_layout(pad=0.7)
        save_figure(fig, out_dir / f"{spec.key}_parity_presentation", formats)


def make_parity_grid(
    predictions: Dict[str, pd.DataFrame],
    out_dir: Path,
    formats: Sequence[str],
) -> None:
    specs = [s for s in TARGETS if s.include_in_summary and s.key in predictions]
    if not specs:
        return

    fig, ax = plt.subplots(figsize=(7.2, 7.5))
    fig.patch.set_facecolor(COLORS["paper"])
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)

    ax.set_facecolor(COLORS["paper"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    ax.set_xlim(-1.50, 1.50)
    ax.set_ylim(-1.55, 1.55)
    ax.set_aspect("equal")

    for radius, alpha, color in [
        (0.29, 0.025, "#94A3B8"),
        (0.26, 0.045, "#CBD5E1"),
        (0.24, 0.075, "#E2E8F0"),
        (0.22, 0.140, "#F1F5F9"),
        (0.20, 0.400, "#F8FAFC"),
    ]:
        ax.add_patch(
            plt.Circle((0, 0), radius, facecolor=color, edgecolor="none", alpha=alpha, zorder=7)
        )
    ax.add_patch(
        plt.Circle((0, 0), 0.21, facecolor="#FAFBFD", edgecolor="#E2E8F0", lw=0.6, zorder=7)
    )
    r_start = 0.42
    r_step = 0.44
    lane_half_width = 0.13
    span_left = (108.0, 266.0)
    span_right = (-86.0, 72.0)
    grid_color = "#E2E8F0"
    truth_color = "#475569"

    def path_segments(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        points = np.column_stack([x, y])
        return np.stack([points[:-1], points[1:]], axis=1)

    for j, spec in enumerate(specs):
        df = predictions[spec.key]
        y = pd.to_numeric(df["y_true_original"], errors="coerce").to_numpy(dtype=float)
        p = pd.to_numeric(df["y_pred_original"], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(y) & np.isfinite(p)
        y, p = y[mask], p[mask]

        if len(y) == 0:
            continue

        sort_idx = np.argsort(y)
        y_sorted = y[sort_idx]
        p_sorted = p[sort_idx]

        M = 400
        if len(y_sorted) > M:
            idx = np.linspace(0, len(y_sorted) - 1, M, dtype=int)
            y_sorted, p_sorted = y_sorted[idx], p_sorted[idx]
        else:
            M = len(y_sorted)

        is_left = j < 3
        ring_idx = j if is_left else (j - 3)

        R_mid = r_start + ring_idx * r_step
        R_min = R_mid - lane_half_width
        R_max = R_mid + lane_half_width

        y_min, y_max = float(y_sorted.min()), float(y_sorted.max())
        y_range = y_max - y_min if y_max - y_min > 1e-6 else 1.0
        p_clipped = np.clip(p_sorted, y_min - 0.15 * y_range, y_max + 0.15 * y_range)

        r_true = R_min + 2.0 * lane_half_width * (y_sorted - y_min) / y_range
        r_pred = R_min + 2.0 * lane_half_width * (p_clipped - y_min) / y_range

        if is_left:
            angles_deg = span_left[1] - (span_left[1] - span_left[0]) * (np.arange(M) / max(1, M - 1))
            theta_arc = np.linspace(np.radians(span_left[0]), np.radians(span_left[1]), 400)
        else:
            angles_deg = span_right[0] + (span_right[1] - span_right[0]) * (np.arange(M) / max(1, M - 1))
            theta_arc = np.linspace(np.radians(span_right[0]), np.radians(span_right[1]), 400)

        light_c, mid_c, dark_c = TARGET_PALETTES.get(spec.key, ("#DBEAFE", "#3B82F6", "#1E3A8A"))
        lane_cmap = LinearSegmentedColormap.from_list(
            f"{spec.key}_orbit",
            [(0.0, light_c), (0.45, mid_c), (1.0, dark_c)],
        )

        n_grad = 18
        for gi in range(n_grad):
            r_lo = R_min + (R_max - R_min) * gi / n_grad
            r_hi = R_min + (R_max - R_min) * (gi + 1) / n_grad
            t = (gi + 0.5) / n_grad
            ax.fill(
                np.concatenate([r_hi * np.cos(theta_arc), r_lo * np.cos(theta_arc[::-1])]),
                np.concatenate([r_hi * np.sin(theta_arc), r_lo * np.sin(theta_arc[::-1])]),
                facecolor=lane_cmap(0.25 + 0.50 * t),
                edgecolor="none",
                alpha=0.012,
                zorder=0,
            )

        for r_tick, lw, color, alpha in [
            (R_min, 0.28, grid_color, 0.28),
            (R_max, 0.42, mid_c, 0.09),
        ]:
            ax.plot(
                r_tick * np.cos(theta_arc),
                r_tick * np.sin(theta_arc),
                color=color,
                lw=lw,
                alpha=alpha,
                solid_capstyle="round",
                zorder=1,
            )

        for tick_i in range(6):
            frac = tick_i / 5
            theta_t = theta_arc[0] + frac * (theta_arc[-1] - theta_arc[0])
            for r_base, sign in [(R_min, -1), (R_max, 1)]:
                x1, y1_tick = r_base * np.cos(theta_t), r_base * np.sin(theta_t)
                x2 = (r_base + sign * 0.012) * np.cos(theta_t)
                y2 = (r_base + sign * 0.012) * np.sin(theta_t)
                ax.plot([x1, x2], [y1_tick, y2], color=grid_color, lw=0.20, alpha=0.14, zorder=1)

        angles_rad = np.radians(angles_deg)
        x_true = r_true * np.cos(angles_rad)
        y_true = r_true * np.sin(angles_rad)
        x_pred = r_pred * np.cos(angles_rad)
        y_pred = r_pred * np.sin(angles_rad)

        value_norm = np.clip((y_sorted - y_min) / y_range, 0.0, 1.0)
        pred_colors = lane_cmap(0.30 + 0.70 * value_norm)
        errors = np.abs(p_sorted - y_sorted)
        err_max = errors.max() if errors.max() > 1e-6 else 1.0

        for i in range(M):
            en = float(errors[i] / err_max)
            if en < 0.05:
                continue
            ax.plot(
                [x_true[i], x_pred[i]], [y_true[i], y_pred[i]],
                color=lane_cmap(0.35 + 0.65 * en),
                lw=0.10 + 1.05 * (en ** 0.85),
                alpha=0.08 + 0.42 * (en ** 1.15),
                solid_capstyle="round",
                zorder=2,
            )

        ax.add_collection(
            LineCollection(
                path_segments(x_true, y_true),
                colors=[truth_color],
                linewidths=2.4,
                alpha=0.04,
                capstyle="round",
                zorder=2,
            )
        )
        ax.plot(x_true, y_true, color=truth_color, lw=0.70, alpha=0.48, ls="--", zorder=3)
        ax.add_collection(
            LineCollection(
                path_segments(x_pred, y_pred),
                colors=pred_colors[:-1],
                linewidths=3.6,
                alpha=0.07,
                capstyle="round",
                zorder=3,
            )
        )
        ax.add_collection(
            LineCollection(
                path_segments(x_pred, y_pred),
                colors=pred_colors[:-1],
                linewidths=1.35,
                alpha=0.95,
                capstyle="round",
                zorder=4,
            )
        )
        ax.scatter(x_pred, y_pred, s=24.0, color=pred_colors, alpha=0.08, edgecolor="none", zorder=4)
        ax.scatter(x_true, y_true, s=1.6, color=truth_color, alpha=0.20, edgecolor="none", zorder=5)
        ax.scatter(x_pred, y_pred, s=10.5, color=pred_colors, alpha=1.0, edgecolor="white", lw=0.22, zorder=6)

        theta_label_rad = np.radians(105.0 if is_left else 75.0)
        label_r = R_max + 0.072
        xl, yl = label_r * np.cos(theta_label_rad), label_r * np.sin(theta_label_rad)
        ax.text(
            xl,
            yl,
            spec.symbol,
            ha="center",
            va="center",
            fontsize=26.0,
            fontweight="bold",
            color=dark_c,
            zorder=10,
            path_effects=[pe.withStroke(linewidth=6.5, foreground="white", alpha=0.96)],
        )

    save_figure(fig, out_dir / "figure_1_regression_parity_grid", formats)


def quantile_error_profile(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return pd.DataFrame(columns=["range", "mae", "bias", "n"])
    edges = np.quantile(y, [0.0, 0.5, 0.8, 0.9, 1.0])
    labels = ["q0-50", "q50-80", "q80-90", "q90-100"]
    rows = []
    for i, label in enumerate(labels):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (y >= lo) & (y <= hi) if i == 0 else (y > lo) & (y <= hi)
        resid = p[m] - y[m]
        rows.append(
            {
                "range": label,
                "mae": float(np.mean(np.abs(resid))) if len(resid) else np.nan,
                "bias": float(np.mean(resid)) if len(resid) else np.nan,
                "n": int(len(resid)),
            }
        )
    return pd.DataFrame(rows)


def make_performance_overview(summary_rows: pd.DataFrame, out_dir: Path, formats: Sequence[str]) -> None:
    df = summary_rows[summary_rows["key"].isin([s.key for s in TARGETS if s.include_in_summary])].copy()
    if df.empty:
        return
    order = [s.key for s in TARGETS if s.include_in_summary]
    df["order"] = df["key"].map({k: i for i, k in enumerate(order)})
    df = df.sort_values("order")
    df["tail_ratio"] = df["q90_mae"] / df["mae"]
    
    specs = [s for s in TARGETS if s.include_in_summary and s.key in df["key"].values]
    if not specs:
        return
        
    ncols = 3
    nrows = int(math.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.0, 4.2 * nrows), constrained_layout=True)
    axes_arr = np.atleast_1d(axes).reshape(nrows, ncols)
    
    for ax, spec in zip(axes_arr.flat, specs):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        
        row = df[df["key"] == spec.key].iloc[0]
        r2 = max(0.0, min(1.0, float(row["r2"])))
        tail_ratio = float(row["tail_ratio"])
        
        t_max_tail = 5.0
        tail_frac = max(0.0, min(1.0, tail_ratio / t_max_tail))
        
        circle_theta = np.linspace(0, 2*np.pi, 150)
        ax.plot(1.0 * np.cos(circle_theta), 1.0 * np.sin(circle_theta), color="#F1F5F9", lw=8.0, zorder=1)
        ax.plot(0.7 * np.cos(circle_theta), 0.7 * np.sin(circle_theta), color="#F1F5F9", lw=8.0, zorder=1)
        
        r2_theta = np.linspace(0, r2 * 2 * np.pi, 100)
        r2_angles = np.pi / 2 - r2_theta
        ax.plot(1.0 * np.cos(r2_angles), 1.0 * np.sin(r2_angles), color="#2A9D8F", lw=8.0, zorder=2)
        
        tail_theta = np.linspace(0, tail_frac * 2 * np.pi, 100)
        tail_angles = np.pi / 2 - tail_theta
        ax.plot(0.7 * np.cos(tail_angles), 0.7 * np.sin(tail_angles), color="#7A5195", lw=8.0, zorder=2)
        
        ax.scatter(0, 0, s=600, facecolor="#F8FAFC", edgecolor="none", zorder=3)
        ax.text(0, 0.05, f"{spec.symbol}", ha="center", va="center", fontsize=14.0, fontweight="bold", color=COLORS["ink"])
        ax.text(0, -0.09, f"{r2:.2f}\n{tail_ratio:.1f}x", ha="center", va="center", fontsize=10.5, color=COLORS["ink"])
        
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        
    for ax in axes_arr.flat[len(specs) :]:
        ax.axis("off")
        
    legend_handles = [
        Line2D([0], [0], color="#2A9D8F", lw=5.0, label="R² Predictive Fit (Outer Ring)"),
        Line2D([0], [0], color="#7A5195", lw=5.0, label="High-Response Penalty (Inner Ring, max: 5x)")
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=True, edgecolor="#F1F5F9", facecolor="white", fontsize=10.5)
    
    save_figure(fig, out_dir / "training_performance_overview", formats)


def read_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def make_classification_summary(results_dir: Path, out_dir: Path, formats: Sequence[str]) -> None:
    metrics = read_json(results_dir / "metrics" / "stage1_classification_metrics.json")
    if not metrics:
        return
    summary = [
        ("CS top-1", metrics.get("cs_primary_accuracy")),
        ("CS top-3", metrics.get("crystal_system_multilabel", {}).get("crystal_system_binary_top3_hit_multilabel")),
        ("PG top-1", metrics.get("pg_top1_hit_multilabel")),
        ("PG top-3", metrics.get("pg_top3_hit_multilabel")),
        ("Functional", metrics.get("functional_cluster_direct_accuracy")),
    ]
    summary = [(k, float(v)) for k, v in summary if v is not None and np.isfinite(float(v))]
    
    fig, axes = plt.subplots(1, len(summary), figsize=(2.5 * len(summary), 3.4), constrained_layout=True)
    
    for idx, (label, val) in enumerate(summary):
        ax = axes[idx]
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        
        circle_theta = np.linspace(0, 2*np.pi, 150)
        ax.plot(1.0 * np.cos(circle_theta), 1.0 * np.sin(circle_theta), color="#F1F5F9", lw=8.0, zorder=1)
        
        angles = np.pi / 2 - np.linspace(0, val * 2 * np.pi, 100)
        color = plt.cm.Accent(idx % 8)
        ax.plot(1.0 * np.cos(angles), 1.0 * np.sin(angles), color=color, lw=8.0, zorder=2)
        
        ax.text(0, 0, f"{val*100:.1f}%", ha="center", va="center", fontsize=14.0, fontweight="bold", color=COLORS["ink"])
        
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.set_title(label, pad=4, fontsize=13.0, fontweight="bold")
        
    save_figure(fig, out_dir / "classification_summary", formats)


def draw_confusion_network(ax: mpl.axes.Axes, mat: pd.DataFrame, support: pd.Series, title: str) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    
    classes = list(mat.index)
    num_classes = len(classes)
    
    angles = np.linspace(0, 2 * np.pi, num_classes, endpoint=False)
    angles = np.pi/2 - angles
    
    node_xs = 1.05 * np.cos(angles)
    node_ys = 1.05 * np.sin(angles)
    
    recalls = np.diagonal(mat.values)
    cmap = plt.cm.YlGn
    
    for i in range(num_classes):
        for j in range(num_classes):
            if i == j:
                continue
            w = float(mat.iloc[i, j])
            if w < 0.015:
                continue
                
            x0, y0 = node_xs[i], node_ys[i]
            x1, y1 = node_xs[j], node_ys[j]
            
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            cx, cy = mx * 0.45, my * 0.45
            
            t = np.linspace(0, 1, 25)
            x_curve = (1-t)**2 * x0 + 2*(1-t)*t * cx + t**2 * x1
            y_curve = (1-t)**2 * y0 + 2*(1-t)*t * cy + t**2 * y1
            
            lw = 0.3 + 4.5 * w
            alpha = 0.10 + 0.65 * w
            
            ax.plot(x_curve, y_curve, color="#EF4444", lw=lw, alpha=alpha, zorder=2)
            
    max_sup = support.max() if support.max() > 0 else 1.0
    for i in range(num_classes):
        sup = float(support.loc[classes[i]]) if classes[i] in support else 1.0
        rec = recalls[i]
        
        sz = 80 + 350 * sup / max_sup
        node_color = cmap(0.3 + 0.7 * rec)
        
        ax.scatter(node_xs[i], node_ys[i], s=sz, facecolor=node_color, edgecolor="#64748B", lw=0.8, zorder=4)
        
        offset = 1.23 + 0.04 * (sup / max_sup)
        lx = offset * np.cos(angles[i])
        ly = offset * np.sin(angles[i])
        
        rot = np.degrees(angles[i])
        if rot > 90 or rot < -90:
            rot += 180
            
        ax.text(
            lx, ly, f"{classes[i]}\nRec={rec:.2f}",
            ha="center", va="center", fontsize=9.0, fontweight="bold",
            color=COLORS["ink"], rotation=rot, rotation_mode="anchor",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#CBD5E1", lw=0.5, alpha=0.9),
            zorder=6
        )
        
    ax.scatter(0, 0, s=900, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9, zorder=5)
    ax.text(0, 0, "FLOW\nERRORS", ha="center", va="center", fontsize=10.0, fontweight="bold", color=COLORS["ink"], zorder=6)
    
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.55, 1.55)
    ax.set_aspect("equal")
    ax.set_title(title, pad=12, fontsize=11.5, fontweight="bold")


def make_crystal_confusion(results_dir: Path, out_dir: Path, formats: Sequence[str]) -> None:
    path = results_dir / "metrics" / "stage1_crystal_system_confusion_matrix_normalized.csv"
    if not path.exists():
        return
    mat = pd.read_csv(path, index_col=0)
    
    cs_metrics_path = results_dir / "metrics" / "stage1_cs_per_class_test_metrics.csv"
    if cs_metrics_path.exists():
        cs_df = pd.read_csv(cs_metrics_path)
        support = cs_df.set_index("class")["support"]
    else:
        support = pd.Series(1.0, index=mat.index)
        
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    draw_confusion_network(ax, mat, support, "Crystal-System Confusion Network")
    
    sm = plt.cm.ScalarMappable(cmap=plt.cm.YlGn, norm=plt.Normalize(vmin=0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.35, pad=0.03, aspect=15, orientation="horizontal", location="bottom")
    cbar.set_label("Class Recall Accuracy", fontsize=10.0, fontweight="bold", color="#475569")
    cbar.outline.set_visible(False)
    
    save_figure(fig, out_dir / "crystal_system_confusion_matrix_presentation", formats)


def make_point_group_confusion(results_dir: Path, out_dir: Path, formats: Sequence[str], top_n: int = 12) -> None:
    counts_path = results_dir / "metrics" / "stage1_point_group_confusion_matrix_counts.csv"
    norm_path = results_dir / "metrics" / "stage1_point_group_confusion_matrix_normalized.csv"
    if not counts_path.exists() or not norm_path.exists():
        return
    counts = pd.read_csv(counts_path, index_col=0)
    norm = pd.read_csv(norm_path, index_col=0)
    
    support = counts.sum(axis=1).sort_values(ascending=False)
    top = [c for c in support.head(top_n).index if c in norm.index and c in norm.columns]
    if not top:
        return
    mat = norm.loc[top, top].copy()
    
    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    draw_confusion_network(ax, mat, support.loc[top], f"Point-Group Confusion Network: Top {len(top)} Classes")
    
    sm = plt.cm.ScalarMappable(cmap=plt.cm.YlGn, norm=plt.Normalize(vmin=0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.35, pad=0.03, aspect=15, orientation="horizontal", location="bottom")
    cbar.set_label("Class Recall Accuracy", fontsize=10.0, fontweight="bold", color="#475569")
    cbar.outline.set_visible(False)
    
    save_figure(fig, out_dir / "point_group_confusion_top_classes_presentation", formats)


def write_summary_table(rows: List[Dict[str, float]], out_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    ordered_cols = ["key", "title", "family", "n", "r2", "mae", "rmse", "bias", "q90_mae", "q90_bias"]
    df = df[[c for c in ordered_cols if c in df.columns]]
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "presentation_regression_metrics.csv", index=False)
    return df


def build_figures(results_dir: Path, out_dir: Path, formats: Sequence[str]) -> List[Path]:
    formats = ["png"]
    configure_style()
    predictions = load_all_predictions(results_dir)
    if not predictions:
        raise FileNotFoundError(f"No prediction CSV files found in {results_dir / 'metrics'}")

    rows = summarize_predictions(predictions)
    summary = write_summary_table(rows, out_dir)
    make_individual_parity_plots(predictions, out_dir, formats)
    make_parity_grid(predictions, out_dir, formats)
    make_error_profile_grid(predictions, out_dir, formats)
    make_distribution_grid(predictions, out_dir, formats)
    make_performance_overview(summary, out_dir, formats)
    make_classification_summary(results_dir, out_dir, formats)
    make_crystal_confusion(results_dir, out_dir, formats)
    make_point_group_confusion(results_dir, out_dir, formats)

    generated: List[Path] = []
    for fmt in formats:
        generated.extend(sorted(out_dir.glob(f"*.{fmt}")))
    generated.extend(sorted(out_dir.glob("*.csv")))
    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("mp_output/ml_results_formula_only"), help="Directory containing metrics/, figures/, models/, etc.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for presentation figures.")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"], help="Figure formats to write.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir
    out_dir = args.out_dir or (results_dir / "presentation_figures")
    generated = build_figures(results_dir=results_dir, out_dir=out_dir, formats=args.formats)
    print(f"Wrote {len(generated)} presentation artifacts to {out_dir}")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
