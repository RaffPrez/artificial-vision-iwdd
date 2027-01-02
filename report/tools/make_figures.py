"""Genera i grafici PNG (1-6) della relazione a partire dai risultati registrati in EXPERIMENTS.md.

Tutti i numeri sono quelli ufficiali `eval.py --strict` su dataset/val/ (100 video) o le metriche
OOF 5-fold su dataset/train/ (400 video) riportate in EXPERIMENTS.md. Nessun dato inventato.

Uso:  python report/tools/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0B1F3A"
TEAL = "#0FA3A3"
ORANGE = "#F28C28"
RED = "#D64545"
GREEN = "#2E9E5B"
GRAY = "#8A94A6"
LIGHT = "#EEF2F7"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "axes.edgecolor": "#C9D1DC",
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "text.color": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
    }
)


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("salvato", OUT / name)


# --------------------------------------------------------------------------------------------
# Fig. 1 - Progressione F1 / Delay dei milestone
# --------------------------------------------------------------------------------------------
MILESTONES = [
    ("E01\nR(2+1)D\nbaseline", 0.6392, 1.968, 0.188),
    ("E04\nS3D v2\n(sampling)", 0.6526, 2.000, 0.111),
    ("E05\nEns. CNN\nS3D+R2", 0.7010, 2.412, 0.237),
    ("E10\nTrio v2\nSwin+S3D+R2", 0.7692, 2.257, 0.934),
    ("E13\nVideoMAE\nSSv2", 0.6729, 2.722, 0.383),
    ("E15\nVideoMAE-v4\n+TTA/Zoom", 0.7692, 2.350, 0.519),
    ("E17\nVideoMAE-v4\n+Night gate", 0.7885, 2.317, 0.519),
    ("E19\nV-JEPA 2\n(singolo)", 0.7843, 2.350, 0.990),
    ("E19\nCoppia\nVJ+VM", 0.8000, 2.225, 1.158),
    ("E30\nLSTR-MIL\n(BEST)", 0.8283, 1.610, 1.158),
]


def fig1_progression() -> None:
    labels = [m[0] for m in MILESTONES]
    f1 = [m[1] for m in MILESTONES]
    delay = [m[2] for m in MILESTONES]
    colors = [GRAY, GRAY, GRAY, GRAY, TEAL, TEAL, TEAL, TEAL, ORANGE, RED]

    fig, (ax, axd) = plt.subplots(
        2, 1, figsize=(13, 7.6), sharex=True, gridspec_kw={"height_ratios": [3.2, 1.1], "hspace": 0.08}
    )
    x = list(range(len(labels)))
    bars = ax.bar(x, f1, color=colors, width=0.62, zorder=3)
    ax.set_ylim(0.55, 0.88)
    ax.set_ylabel("F1-score su val/ (100 video)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", color="#E3E8EF", zorder=0)
    ax.axhline(0.80, color=ORANGE, ls="--", lw=1.2, zorder=2)
    ax.text(-0.45, 0.803, "soglia 0.80", color=ORANGE, fontsize=9)
    for b, v in zip(bars, f1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")

    axd.plot(x, delay, color=NAVY, marker="o", lw=2, zorder=4)
    axd.set_ylim(1.3, 3.2)
    axd.set_ylabel("Delay D [s]\n(meno = meglio)", fontsize=10.5, fontweight="bold")
    axd.grid(axis="y", color="#E3E8EF", zorder=0)
    axd.scatter([x[-1]], [delay[-1]], color=RED, s=110, zorder=5)
    for i, d in enumerate(delay):
        axd.text(i, d + 0.22, f"{d:.2f}s", ha="center", fontsize=9, color=NAVY, fontweight="bold" if i == len(delay) - 1 else None)
    axd.set_xticks(x)
    axd.set_xticklabels(labels, fontsize=9)
    ax.tick_params(axis="x", length=0)

    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color=GRAY, label="Fase 1 - CNN 3D (Kinetics / IN22K)"),
            Patch(color=TEAL, label="Fase 2 - Video Transformer SSv2 + TTA/Zoom"),
            Patch(color=ORANGE, label="Fase 3 - Coppia complementare"),
            Patch(color=RED, label="Fase 4 - + testa OAD causale (E30)"),
        ],
        loc="upper left",
        fontsize=9,
        frameon=False,
    )
    ax.set_title("Progressione dei risultati: da 0.639 a 0.828 F1 (-0.36 s di Delay)", fontsize=14, fontweight="bold", pad=14)
    _save(fig, "fig1_progressione_f1_delay.png")


# --------------------------------------------------------------------------------------------
# Fig. 2 - VRAM vs F1
# --------------------------------------------------------------------------------------------
def fig2_vram() -> None:
    pts = [
        ("E01 R(2+1)D", 0.188, 0.6392, GRAY, (6, -12)),
        ("E04 S3D v2", 0.111, 0.6526, GRAY, (6, 6)),
        ("E05 Ens. CNN", 0.237, 0.7010, GRAY, (6, -12)),
        ("E10 Trio v2", 0.934, 0.7692, GRAY, (8, -14)),
        ("E13 VideoMAE SSv2", 0.383, 0.6729, TEAL, (6, -12)),
        ("E15 VideoMAE-v4+Zoom", 0.519, 0.7692, TEAL, (-8, -4)),
        ("E17 VideoMAE-v4+Gate", 0.519, 0.7885, TEAL, (-8, 5)),
        ("E19 V-JEPA 2", 0.990, 0.7843, TEAL, (-10, 7)),
        ("E19 Coppia VJ+VM", 1.158, 0.8000, ORANGE, (8, -14)),
        ("E30 blend @0.45", 1.158, 0.8155, RED, (8, -4)),
        ("E30 LSTR-MIL (BEST)", 1.158, 0.8283, RED, (8, 4)),
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.axvspan(2.0, 2.3, color="#FBE3E3", zorder=0)
    ax.axvline(2.0, color=RED, ls="--", lw=1.6, zorder=1)
    ax.text(2.02, 0.645, "limite 2.0 GiB\n(M_norm > 0)", color=RED, fontsize=9, va="bottom")
    for name, xv, yv, c, off in pts:
        size = 190 if "BEST" in name else 90
        ax.scatter(xv, yv, s=size, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ha = "right" if off[0] < 0 else "left"
        ax.annotate(name, (xv, yv), textcoords="offset points", xytext=off, ha=ha, fontsize=8.5, fontweight="bold" if "BEST" in name else None)
    ax.set_xlim(0.0, 2.3)
    ax.set_ylim(0.62, 0.85)
    ax.set_xlabel("Picco GPU VRAM [GiB]", fontsize=12, fontweight="bold")
    ax.set_ylabel("F1-score su val/", fontsize=12, fontweight="bold")
    ax.grid(color="#E3E8EF", zorder=0)
    ax.set_title("Efficienza: tutti i modelli finali restano sotto il limite di 2.0 GiB (M_norm = 0)", fontsize=13, fontweight="bold", pad=12)
    _save(fig, "fig2_vram_vs_f1.png")


# --------------------------------------------------------------------------------------------
# Fig. 3 - Architettura E30
# --------------------------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, fc, ec=None, fs=10, tc="white", bold=False):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec or fc, lw=1.5, zorder=2
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else None, zorder=3)


def _arrow(ax, x1, y1, x2, y2, color=NAVY, rad=0.0, lw=2.0):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=1
        )
    )


def fig3_architecture() -> None:
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    _box(ax, 0.2, 2.9, 1.9, 1.4, "Video\nstreaming\n16 frame @ 5 fps\n(chunk 3.2 s)", NAVY, fs=9.5, bold=True)

    _box(ax, 2.9, 4.6, 3.6, 1.7, "V-JEPA 2 ViT-L SSv2\n256x256  (FP16)\n+ Flip-TTA + Motion-Zoom 2x", TEAL, fs=10, bold=True)
    _box(ax, 2.9, 1.0, 3.6, 1.7, "VideoMAE-Base SSv2 v4\n224x224  (FP16)\nFull frame", TEAL, fs=10, bold=True)

    _box(ax, 7.2, 5.0, 1.7, 0.9, "feat 1024-d\n+ logit A", LIGHT, ec=TEAL, tc=NAVY, fs=9)
    _box(ax, 7.2, 1.4, 1.7, 0.9, "feat 768-d\n+ logit B", LIGHT, ec=TEAL, tc=NAVY, fs=9)

    # Testa OAD
    p = FancyBboxPatch((9.4, 1.0), 3.3, 5.2, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#FFF4E8", ec=ORANGE, lw=2.2, zorder=1)
    ax.add_patch(p)
    ax.text(11.05, 5.95, "CausalLSTRHead (LSTR-MIL-d48)", ha="center", fontsize=10.5, fontweight="bold", color=ORANGE)
    ax.text(11.05, 5.62, "105k parametri - 422 KiB - FP32", ha="center", fontsize=8.5, color=NAVY)
    _box(ax, 9.65, 4.55, 2.8, 0.7, "Proiezioni + fusione (d=48)", ORANGE, fs=8.8, bold=True)
    _box(ax, 9.65, 3.65, 2.8, 0.7, "Attenzione causale lungo termine", ORANGE, fs=8.8, bold=True)
    _box(ax, 9.65, 2.75, 2.8, 0.7, "Conv1d causale breve termine", ORANGE, fs=8.8, bold=True)
    _box(ax, 9.65, 1.85, 2.8, 0.7, "Delta_0 = h_t - h_0  +  residuo tanh", ORANGE, fs=8.8, bold=True)
    ax.text(11.05, 1.25, "stato per video: solo passato (streaming)", ha="center", fontsize=8, color=NAVY, style="italic")

    _box(ax, 13.3, 3.05, 1.5, 1.1, "p_t\nsoglia 0.65\nk = 1", RED, fs=9.5, bold=True)
    ax.text(14.05, 2.6, "onset [s]\n(intero)", ha="center", fontsize=9, fontweight="bold", color=RED)

    _arrow(ax, 2.1, 3.9, 2.9, 5.4)
    _arrow(ax, 2.1, 3.3, 2.9, 1.9)
    _arrow(ax, 6.5, 5.4, 7.2, 5.45)
    _arrow(ax, 6.5, 1.9, 7.2, 1.85)
    _arrow(ax, 8.9, 5.45, 9.4, 5.0)
    _arrow(ax, 8.9, 1.85, 9.4, 2.2)
    _arrow(ax, 12.7, 3.6, 13.3, 3.6)

    ax.text(7.5, 6.9, "Base E19 (50% + 50%) = probabilita' iniziale: la testa parte esattamente da E19 (zero-init)", ha="center", fontsize=9, color=GRAY, style="italic")
    ax.set_title("Architettura finale E30 - Online Action Detection causale su due backbone SSv2", fontsize=14, fontweight="bold", pad=10)
    _save(fig, "fig3_architettura_e30.png")


# --------------------------------------------------------------------------------------------
# Fig. 4 - Stabilita' OOF
# --------------------------------------------------------------------------------------------
def fig4_stability() -> None:
    names = ["E17\nVideoMAE-v4\n(singolo)", "E19\nCoppia\nVJ+VM", "E30\nLSTR-MIL\n(standalone)", "E30\nBlend 50/50\nE19+LSTR"]
    means = [0.7040, 0.7781, 0.7826, 0.7906]
    stds = [0.086, 0.0556, 0.0175, 0.0474]
    cols = [GRAY, TEAL, RED, ORANGE]
    fold_lstr = [0.811, 0.773, 0.771, 0.795, 0.763]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(names))
    ax.bar(x, means, yerr=stds, capsize=8, color=cols, width=0.58, zorder=3, error_kw={"lw": 2, "ecolor": NAVY})
    ax.scatter([2] * 5, fold_lstr, color="white", edgecolor=NAVY, s=36, zorder=5, label="singoli fold E30 (LSTR-MIL)")
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, 0.575, f"{m:.3f}\n+/- {s:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold", color="white", zorder=6)
    ax.set_ylim(0.55, 0.92)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("F1 OOF (5-fold CV su 400 video di train/)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#E3E8EF", zorder=0)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Stabilita' tra fold: la testa OAD riduce la deviazione standard di 3.2x rispetto a E19", fontsize=12.5, fontweight="bold", pad=12)
    _save(fig, "fig4_stabilita_oof.png")


# --------------------------------------------------------------------------------------------
# Fig. 5 - Ablation / scelte scartate (val/)
# --------------------------------------------------------------------------------------------
def fig5_ablation() -> None:
    rows = [
        ("E20  VideoMAE-v5 3 classi + KD (singolo)", 0.6607, GRAY),
        ("E20  Coppia VJ + VideoMAE-v5", 0.7500, GRAY),
        ("E24d Model Soup (6 checkpoint V-JEPA 2)", 0.7879, GRAY),
        ("E24b Trio 3 famiglie (+R(2+1)D-KD)", 0.7921, GRAY),
        ("E19  Coppia VJ+VM (campione precedente)", 0.8000, TEAL),
        ("E30  Blend 50/50 E19 + LSTR @0.45", 0.8155, ORANGE),
        ("E30  LSTR-MIL-d48 @0.65 (campione finale)", 0.8283, RED),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    y = list(range(len(rows)))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62, zorder=3)
    for yy, r in zip(y, rows):
        ax.text(r[1] + 0.003, yy, f"{r[1]:.4f}", va="center", fontsize=10, fontweight="bold", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(0.60, 0.86)
    ax.set_xlabel("F1-score su val/", fontsize=11, fontweight="bold")
    ax.axvline(0.80, color=ORANGE, ls="--", lw=1.2, zorder=2)
    ax.grid(axis="x", color="#E3E8EF", zorder=0)
    ax.set_title("Varianti testate e scartate vs campione finale (stesso protocollo eval.py --strict)", fontsize=12.5, fontweight="bold", pad=12)
    _save(fig, "fig5_ablation_scartati.png")


# --------------------------------------------------------------------------------------------
# Fig. 6 - Matrice di confusione + breakdown E30
# --------------------------------------------------------------------------------------------
def fig6_breakdown() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})

    # matrice confusione (TP=41 TN=46 FP=8 FN=9)
    cm = [[46, 8], [9, 41]]
    im = ax1.imshow([[0.85, 0.2], [0.25, 0.8]], cmap="Blues", vmin=0, vmax=1)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, f"{labels[i][j]}\n{cm[i][j]}", ha="center", va="center", fontsize=17, fontweight="bold",
                     color="white" if (i == j) else NAVY)
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Predetto: normale", "Predetto: dumping"], fontsize=10)
    ax1.set_yticklabels(["Reale: normale", "Reale: dumping"], fontsize=10)
    ax1.set_title("Matrice di confusione (val/, 100 video)\nP = 0.837  |  R = 0.820  |  F1 = 0.828", fontsize=11.5, fontweight="bold")
    for s in ax1.spines.values():
        s.set_visible(False)

    # breakdown eval.py
    cats = ["TP\nin anticipo\n(g-5..g)", "TP\nesatto", "TP\nin ritardo\n(g..g+10)", "Onset\nanticipato\n(< g-5 s)", "Missed", "Falso\nallarme", "TN"]
    vals = [4, 6, 31, 4, 5, 4, 46]
    cols = [TEAL, GREEN, TEAL, RED, RED, RED, GRAY]
    ax2.bar(range(len(cats)), vals, color=cols, zorder=3)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.8, str(v), ha="center", fontsize=11, fontweight="bold")
    ax2.set_xticks(range(len(cats)))
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("Numero di video", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", color="#E3E8EF", zorder=0)
    ax2.set_title("Esiti eval.py --strict - Delay D = 1.610 s  (night F1 = 0.909, dynamic R = 0.880)", fontsize=11.5, fontweight="bold")
    _save(fig, "fig6_confusione_breakdown_e30.png")


if __name__ == "__main__":
    fig1_progression()
    fig2_vram()
    fig3_architecture()
    fig4_stability()
    fig5_ablation()
    fig6_breakdown()
