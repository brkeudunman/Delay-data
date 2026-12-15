"""plots.py — heatmap helper shared by arm 12's scripts (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402,F401

# Colors (dataviz reference palette): sequential blue, diverging red <-> gray <-> blue.
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_red_blue", ["#a51e1f", "#ec4647", "#efefef", "#338ced", "#0f4a96"])
MISSING = "#f5f5f5"
TEXT_DARK, TEXT_LIGHT = "#1f1f1f", "#ffffff"



# ── plotting ─────────────────────────────────────────────────────────────────
def _text_color(rgba) -> str:
    r, g, b = rgba[:3]
    return TEXT_LIGHT if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else TEXT_DARK


def heatmap(values: pd.DataFrame, path: Path, title: str, cmap, norm, cbar_label: str,
            annot: pd.DataFrame | None = None, fmt: str = "{:.2f}", subtitle: str = "",
            cell_w: float = 1.05, cell_h: float = 0.42) -> None:
    n_r, n_c = values.shape
    fig_w = max(6.0, 2.6 + cell_w * n_c)
    fig_h = max(3.2, 1.6 + cell_h * n_r)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    arr = values.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(arr)
    cm = cmap.copy()
    cm.set_bad(MISSING)
    im = ax.imshow(masked, cmap=cm, norm=norm, aspect="auto")
    ax.set_xticks(range(n_c), labels=list(values.columns), rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(n_r), labels=list(values.index), fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n_c, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_r, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(n_r):
        for j in range(n_c):
            v = arr[i, j]
            txt = annot.iat[i, j] if annot is not None else ("—" if np.isnan(v) else fmt.format(v))
            if not txt:
                continue
            color = TEXT_DARK if np.isnan(v) else _text_color(cm(norm(v)))
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=color)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(cbar_label, fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_visible(False)
    ax.set_title(title, fontsize=10.5, loc="left", pad=10 if not subtitle else 12 + 10 * (subtitle.count("\n") + 1))
    if subtitle:
        ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=7.5, color="#555555", va="bottom")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
