"""Costruisce gli asset derivati dai video di test E30 (timeline, galleria frame, slide, video di presentazione).

Input  : report/assets/videos/raw/<stem>_annotated.mp4 + <stem>.txt  (debug_video.py, E30)
         report/assets/logs/<stem>.log                                (output verbose chunk-per-chunk)
         dataset/val/labels/<stem>.json                               (ground truth, solo lettura)
Output : report/assets/figures/fig7_timeline_test.png, fig8_galleria_frame.png
         report/assets/slides/slide_XX.png
         report/assets/videos/test_XX_*.mp4, presentazione_E30.mp4

Uso:  python report/tools/make_assets_from_videos.py
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "report"
ASSETS = REPORT / "assets"
FIG = ASSETS / "figures"
SLIDES = ASSETS / "slides"
VIDEOS = ASSETS / "videos"
RAW = VIDEOS / "raw"
LOGS = ASSETS / "logs"
LABELS = ROOT / "dataset" / "val" / "labels"
THR = 0.65

NAVY = "#0B1F3A"
TEAL = "#0FA3A3"
ORANGE = "#F28C28"
RED = "#D64545"
GREEN = "#2E9E5B"
GRAY = "#8A94A6"

# (stem, etichetta breve, descrizione, file di output)
TESTS = [
    ("vid0023", "Dynamic dumping - giorno", "Abbandono in movimento (dynamic dumping), luce diurna"),
    ("vid0044", "Static dumping - giorno", "Abbandono da fermo (static dumping), luce diurna, Full-HD"),
    ("vid0084", "Static dumping - notte", "Abbandono da fermo in scena notturna a bassa illuminazione"),
    ("vid0040", "Normale - notte", "Video senza abbandono (scena notturna): non deve scattare l'allarme"),
    ("vid0005", "Normale - giorno", "Video senza abbandono (scena diurna): non deve scattare l'allarme"),
]


# --------------------------------------------------------------------------------------------
# Dati
# --------------------------------------------------------------------------------------------
def load_gt(stem: str) -> dict:
    d = json.loads((LABELS / f"{stem}.json").read_text(encoding="utf-8"))
    return {
        "positive": str(d["label"]).lower() == "true",
        "onset": float(d["timestamp"]) if str(d["label"]).lower() == "true" else None,
        "event": d["metadata"]["event_type"],
        "tod": d["metadata"]["time_of_day"],
        "duration": float(d["metadata"]["duration"]),
        "res": d["metadata"]["resolution"],
    }


def load_pred(stem: str) -> int | None:
    fp = RAW / f"{stem}.txt"
    if not fp.is_file():
        return None
    txt = fp.read_text(encoding="utf-8").strip()
    return int(txt) if txt else None


CHUNK_RE = re.compile(r"chunk#(\d+)\s+\[\s*([\d.]+)s\s*->\s*([\d.]+)s\]\s+raw=([\d.]+)")


def load_chunks(stem: str) -> list[tuple[float, float, float]]:
    fp = LOGS / f"{stem}.log"
    text = fp.read_text(encoding="utf-8", errors="ignore").replace("\x00", "")
    rows = []
    for m in CHUNK_RE.finditer(text):
        rows.append((float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return rows


def outcome(gt: dict, pred: int | None) -> tuple[str, str]:
    """Esito secondo eval.py (finestra valida g-5 <= p <= g+10)."""
    if not gt["positive"]:
        return ("TN", "Corretto: nessun allarme") if pred is None else ("FP", f"Falso allarme a {pred}s")
    g = gt["onset"]
    if pred is None:
        return "FN", "Mancato (nessun allarme)"
    if g - 5 <= pred <= g + 10:
        return "TP", f"Rilevato a {pred}s (GT {g:g}s, errore {pred - g:+g}s)"
    return "FP+FN", f"Onset fuori finestra ({pred}s vs GT {g:g}s)"


# --------------------------------------------------------------------------------------------
# Fig. 7 - timeline probabilita'
# --------------------------------------------------------------------------------------------
def make_timeline() -> None:
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False})
    n = len(TESTS)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.5 * n), sharex=False)
    for ax, (stem, short, _desc) in zip(axes, TESTS):
        gt = load_gt(stem)
        pred = load_pred(stem)
        rows = load_chunks(stem)
        res, txt = outcome(gt, pred)
        for t0, t1, p in rows:
            col = RED if p >= THR else TEAL
            ax.bar((t0 + t1) / 2, p, width=(t1 - t0) * 0.9, color=col, alpha=0.9, zorder=3)
            ax.text((t0 + t1) / 2, min(p + 0.04, 0.98), f"{p:.2f}", ha="center", fontsize=9, fontweight="bold", color=NAVY)
        ax.axhline(THR, color=ORANGE, ls="--", lw=1.4, zorder=2)
        ax.text(0.01, THR + 0.03, f"soglia {THR:.2f}", transform=ax.get_yaxis_transform(), color=ORANGE, fontsize=8.5)
        if gt["positive"]:
            ax.axvspan(gt["onset"] - 5, gt["onset"] + 10, color="#E7F6EC", zorder=0)
            ax.axvline(gt["onset"], color=GREEN, lw=2.2, zorder=4, label=f"GT onset {gt['onset']:g}s")
        if pred is not None:
            ax.axvline(pred, color=RED, lw=2.2, ls=":", zorder=4, label=f"E30 onset {pred}s")
        ax.set_ylim(0, 1.08)
        ax.set_xlim(0, max(gt["duration"], rows[-1][1] if rows else 1) + 0.3)
        ax.set_ylabel("p(chunk)")
        ax.grid(axis="y", color="#E3E8EF", zorder=0)
        ax.set_title(f"{stem} - {short}   [{res}] {txt}", fontsize=10.5, fontweight="bold", loc="left", color=NAVY)
        if gt["positive"] or pred is not None:
            ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    axes[-1].set_xlabel("Tempo [s]   (barre = probabilita' di E30 per chunk da 3.2 s; verde chiaro = finestra valida [g-5, g+10])")
    fig.suptitle("Probabilita' di E30 chunk per chunk sui video di test (dataset/val/)", fontsize=13, fontweight="bold", color=NAVY, y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_timeline_test.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("salvato fig7_timeline_test.png")


# --------------------------------------------------------------------------------------------
# Fig. 8 - galleria di frame
# --------------------------------------------------------------------------------------------
def _read_frame(path: Path, t_sec: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = max(0, min(total - 1, int(round(t_sec * fps))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def _frame_times(gt: dict, pred: int | None, dur: float) -> list[tuple[float, str]]:
    if pred is not None:
        return [(0.8, "Prima dell'evento"), (min(dur - 0.3, pred + 0.6), f"Allarme E30 (onset {pred}s)"), (max(0.0, dur - 0.5), "Fine video")]
    return [(0.8, "Inizio"), (dur * 0.5, "Meta' video"), (max(0.0, dur - 0.5), "Fine video")]


def make_gallery() -> None:
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"]})
    n = len(TESTS)
    fig, axes = plt.subplots(n, 3, figsize=(15, 3.55 * n))
    for r, (stem, short, _d) in enumerate(TESTS):
        gt = load_gt(stem)
        pred = load_pred(stem)
        vp = RAW / f"{stem}_annotated.mp4"
        cap = cv2.VideoCapture(str(vp))
        dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        for c, (t, label) in enumerate(_frame_times(gt, pred, dur)):
            ax = axes[r][c]
            fr = _read_frame(vp, t)
            ax.axis("off")
            if fr is not None:
                ax.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{label}  (t={t:.1f}s)", fontsize=10, color=NAVY)
            if c == 0:
                res, txt = outcome(gt, pred)
                ax.text(-0.02, 0.5, f"{stem}\n{short}\n[{res}]", transform=ax.transAxes, ha="right", va="center", fontsize=10.5, fontweight="bold", color=NAVY)
    fig.suptitle("Analisi qualitativa E30: frame estratti dai video annotati (HUD, ROI Motion-Zoom, YOLO-World)", fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=(0.07, 0, 1, 0.985))
    fig.savefig(FIG / "fig8_galleria_frame.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("salvato fig8_galleria_frame.png")


# --------------------------------------------------------------------------------------------
# Slide (PIL)
# --------------------------------------------------------------------------------------------
def _font(bold: bool, size: int) -> ImageFont.FreeTypeFont:
    names = ["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    import matplotlib as mpl

    return ImageFont.truetype(str(Path(mpl.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


W, H = 1920, 1080


def _dark_canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), "#0B1F3A")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 18, H], fill="#0FA3A3")
    d.rectangle([W - 420, H - 10, W, H], fill="#F28C28")
    return img, d


def _light_canvas(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 120], fill="#0B1F3A")
    d.rectangle([0, 120, W, 128], fill="#0FA3A3")
    d.text((60, 28), title, font=_font(True, 52), fill="white")
    return img, d


def _paste_fit(img: Image.Image, fig_path: Path, box: tuple[int, int, int, int]) -> None:
    fig = Image.open(fig_path).convert("RGB")
    bx1, by1, bx2, by2 = box
    scale = min((bx2 - bx1) / fig.width, (by2 - by1) / fig.height)
    nw, nh = int(fig.width * scale), int(fig.height * scale)
    fig = fig.resize((nw, nh), Image.LANCZOS)
    img.paste(fig, (bx1 + ((bx2 - bx1) - nw) // 2, by1 + ((by2 - by1) - nh) // 2))


def build_slides() -> list[Path]:
    SLIDES.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []

    def save(img: Image.Image, name: str) -> None:
        p = SLIDES / name
        img.save(p)
        out.append(p)

    # 1 - titolo
    img, d = _dark_canvas()
    d.text((120, 260), "Rilevazione causale dell'abbandono", font=_font(True, 88), fill="white")
    d.text((120, 370), "illecito di rifiuti in streaming", font=_font(True, 88), fill="white")
    d.text((120, 520), "MIVIA-IWDD-500  -  Artificial Vision  -  UNISA DIEM / MIVIA", font=_font(False, 44), fill="#9FB4CC")
    d.rectangle([120, 620, 620, 626], fill="#F28C28")
    d.text((120, 660), "E30: V-JEPA 2 + VideoMAE + CausalLSTRHead (Online Action Detection)", font=_font(True, 44), fill="#0FA3A3")
    d.text((120, 930), "Manu  -  Raffi  -  Fabio", font=_font(False, 40), fill="#9FB4CC")
    save(img, "slide_01_titolo.png")

    # 2 - problema e vincoli
    img, d = _light_canvas("Problema e vincoli del benchmark")
    bullets = [
        ("Obiettivo", "individuare l'istante (in secondi) in cui un rifiuto viene abbandonato, da camere fisse di videosorveglianza"),
        ("Dati", "400 video di train/ + 100 video di val/ (OOD), 6-60 fps, da 320x240 a 1920x1080, giorno/notte"),
        ("Metrica", "F1-score (primaria), Delay D (spareggio); detection valida se  g-5 s <= p <= g+10 s"),
        ("Vincolo", "inferenza 100% causale (streaming) e 100% offline, picco GPU <= 2.0 GiB"),
        ("Rigore", "scelte fatte solo su 5-fold CV (OOF) su train/; val/ usato una sola volta per la verifica finale"),
    ]
    y = 220
    for head, body in bullets:
        d.text((90, y), head, font=_font(True, 46), fill="#0FA3A3")
        d.text((420, y + 4), body, font=_font(False, 38), fill="#0B1F3A")
        y += 160
    save(img, "slide_02_problema.png")

    # 3 - progressione
    img, d = _light_canvas("Progressione dei risultati (E01 -> E30)")
    _paste_fit(img, FIG / "fig1_progressione_f1_delay.png", (60, 150, W - 60, H - 30))
    save(img, "slide_03_progressione.png")

    # 4 - architettura
    img, d = _light_canvas("Architettura finale E30")
    _paste_fit(img, FIG / "fig3_architettura_e30.png", (60, 160, W - 60, H - 40))
    save(img, "slide_04_architettura.png")

    # 5 - numeri chiave
    img, d = _dark_canvas()
    d.text((120, 90), "E30 su dataset/val/ (100 video, eval.py --strict)", font=_font(True, 58), fill="white")
    cards = [
        ("0.828", "F1-score", "+18.9% vs baseline E01", "#F28C28"),
        ("1.61 s", "Delay medio D", "-0.62 s vs E19", "#0FA3A3"),
        ("1.16 GiB", "Picco VRAM", "limite 2.0 GiB (M_norm = 0)", "#0FA3A3"),
        ("4 / 50", "Falsi allarmi", "92% di specificita'", "#D64545"),
    ]
    x = 120
    for big, label, sub, col in cards:
        d.rounded_rectangle([x, 290, x + 400, 720], radius=28, fill="#12305A", outline=col, width=5)
        d.text((x + 30, 340), big, font=_font(True, 92), fill=col)
        d.text((x + 30, 490), label, font=_font(True, 46), fill="white")
        d.text((x + 30, 560), sub, font=_font(False, 32), fill="#9FB4CC")
        x += 440
    d.text((120, 800), "Night F1 0.909 (R=1.00)   |   Low-light F1 1.000   |   Dynamic R 0.880   |   P 0.837  R 0.820", font=_font(False, 40), fill="#9FB4CC")
    d.text((120, 880), "100% causale - 100% offline - 105k parametri aggiuntivi (422 KiB)", font=_font(True, 40), fill="white")
    save(img, "slide_05_numeri_chiave.png")

    # 6 - confusione
    img, d = _light_canvas("Matrice di confusione e breakdown degli esiti")
    _paste_fit(img, FIG / "fig6_confusione_breakdown_e30.png", (60, 160, W - 60, H - 40))
    save(img, "slide_06_confusione.png")

    # 7 - stabilita'
    img, d = _light_canvas("Stabilita' tra fold (5-fold CV OOF su train/)")
    _paste_fit(img, FIG / "fig4_stabilita_oof.png", (260, 150, W - 260, H - 30))
    save(img, "slide_07_stabilita.png")

    # 8 - divisore test
    img, d = _dark_canvas()
    d.text((120, 400), "Test qualitativi", font=_font(True, 100), fill="white")
    d.text((120, 540), "5 video di dataset/val/ analizzati da E30 (CPU, offline)", font=_font(False, 48), fill="#9FB4CC")
    d.text((120, 640), "HUD di stato  -  ROI Motion-Zoom V-JEPA 2  -  attori e rifiuti (YOLO-World)", font=_font(False, 40), fill="#0FA3A3")
    save(img, "slide_08_test.png")

    # 9 - conclusioni
    img, d = _dark_canvas()
    d.text((120, 120), "Conclusioni", font=_font(True, 84), fill="white")
    pts = [
        "Da una baseline CNN 3D (F1 0.639) a E30 (F1 0.828) con Delay 1.61 s",
        "Due Video Transformer SSv2 complementari + testa OAD causale da soli 105k parametri",
        "Loss MIL allineata alla metrica ufficiale: meno falsi allarmi e varianza tra fold 3.2x minore",
        "Tutto sotto 2.0 GiB, causale e offline; scelte validate su 5-fold CV senza leakage",
        "Sviluppi futuri: VLM video quantizzati, adattamento a nuove telecamere, annotazioni di box sui rifiuti",
    ]
    y = 290
    for t in pts:
        d.ellipse([130, y + 16, 154, y + 40], fill="#F28C28")
        d.text((190, y), t, font=_font(False, 40), fill="white")
        y += 120
    save(img, "slide_09_conclusioni.png")
    return out


# --------------------------------------------------------------------------------------------
# Video
# --------------------------------------------------------------------------------------------
VW, VH, FPS = 1280, 720, 30
CAP_H = 72


class _Writer:
    def __init__(self, path: Path) -> None:
        import imageio_ffmpeg

        self._gen = imageio_ffmpeg.write_frames(
            str(path), (VW, VH), pix_fmt_in="bgr24", pix_fmt_out="yuv420p", fps=FPS, codec="libx264",
            macro_block_size=1, quality=6, output_params=["-movflags", "+faststart"],
        )
        self._gen.send(None)

    def write(self, frame_bgr: np.ndarray) -> None:
        self._gen.send(np.ascontiguousarray(frame_bgr).tobytes())

    def close(self) -> None:
        self._gen.close()


def _slide_frame(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((VW, VH), Image.LANCZOS)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _caption_strip(left: str, right: str, color: str) -> np.ndarray:
    strip = Image.new("RGB", (VW, CAP_H), "#0B1F3A")
    d = ImageDraw.Draw(strip)
    d.rectangle([0, 0, 10, CAP_H], fill=color)
    d.text((28, 10), left, font=_font(True, 27), fill="white")
    d.text((28, 42), right, font=_font(False, 21), fill="#9FB4CC")
    return cv2.cvtColor(np.array(strip), cv2.COLOR_RGB2BGR)


def _write_clip(w: _Writer, src: Path, strip: np.ndarray) -> None:
    cap = cv2.VideoCapture(str(src))
    sfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    area_h = VH - CAP_H
    next_t = 0.0
    i = 0
    last = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = i / sfps
        i += 1
        h, wd = fr.shape[:2]
        s = min(VW / wd, area_h / h)
        nw, nh = int(wd * s), int(h * s)
        canvas = np.zeros((VH, VW, 3), dtype=np.uint8)
        resized = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        ox, oy = (VW - nw) // 2, (area_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        canvas[area_h:, :] = strip
        last = canvas
        while next_t <= t + 1e-6:
            w.write(canvas)
            next_t += 1.0 / FPS
    cap.release()
    if last is not None:
        for _ in range(int(0.6 * FPS)):
            w.write(last)


def build_videos(slides: list[Path]) -> None:
    VIDEOS.mkdir(parents=True, exist_ok=True)
    by_name = {p.name: p for p in slides}

    # copie descrittive dei video di test
    for k, (stem, short, _d) in enumerate(TESTS, 1):
        slug = short.lower().replace(" - ", "_").replace(" ", "_")
        shutil.copy2(RAW / f"{stem}_annotated.mp4", VIDEOS / f"test{k}_{slug}_{stem}.mp4")

    out = VIDEOS / "presentazione_E30.mp4"
    w = _Writer(out)
    hold = {
        "slide_01_titolo.png": 4.0, "slide_02_problema.png": 7.0, "slide_03_progressione.png": 7.0,
        "slide_04_architettura.png": 7.0, "slide_05_numeri_chiave.png": 6.0, "slide_06_confusione.png": 6.0,
        "slide_07_stabilita.png": 5.0, "slide_08_test.png": 4.0,
    }
    for name, secs in hold.items():
        fr = _slide_frame(by_name[name])
        for _ in range(int(secs * FPS)):
            w.write(fr)

    for k, (stem, short, desc) in enumerate(TESTS, 1):
        gt = load_gt(stem)
        pred = load_pred(stem)
        res, txt = outcome(gt, pred)
        gt_txt = f"GT onset {gt['onset']:g}s" if gt["positive"] else "GT: nessun abbandono"
        left = f"Test {k}/{len(TESTS)} - {stem} - {short}"
        right = f"{gt_txt}   |   E30: {txt}   |   esito {res}"
        col = "#2E9E5B" if res in ("TP", "TN") else "#D64545"
        _write_clip(w, RAW / f"{stem}_annotated.mp4", _caption_strip(left, right, col))

    fr = _slide_frame(by_name["slide_09_conclusioni.png"])
    for _ in range(int(6.0 * FPS)):
        w.write(fr)
    w.close()
    print("salvato", out)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    make_timeline()
    make_gallery()
    sl = build_slides()
    build_videos(sl)
