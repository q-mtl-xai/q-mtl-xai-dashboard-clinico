
"""Reporte PDF de un estudio guardado (fpdf2 + matplotlib). Solo usa datos guardados: nada estimado ni inventado."""
import io
import re
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from fpdf import FPDF

from clinical import (FS_MODEL, LEADS_12, MODEL_VERSION, TASK_INFO, TZ, class_label, class_color,
                      confidence_band, fmt_dt, age_from_birth, sqi_label, is_current, task_of, partes_of, AVISO_ST)

BRAND = (15, 110, 140)
INK = (27, 39, 51)
MUTED = (91, 107, 122)
DISCLAIMER = ("Herramienta de apoyo a la decisión clínica basada en inteligencia artificial. "
              "No reemplaza el juicio de un profesional de la salud.")


def _latin(text):
    """Las fuentes base del PDF solo admiten Latin-1: se reemplazan símbolos y emojis."""
    if text is None:
        return ""
    rep = {"→": "->", "←": "<-", "—": "-", "–": "-", "•": "-", "≈": "~", "≥": ">=", "≤": "<=", "·": "-",
           "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...", "×": "x"}
    s = str(text)
    for k, v in rep.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "ignore").decode("latin-1")


def _plain_markdown(text):
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", str(text or ""))
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    s = re.sub(r"^#+\s*", "", s, flags=re.M)
    return s.strip()


def _hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ------------------------------------------------------------------ figuras
def _paper_axes(ax, y_lim):
    ax.set_facecolor("white")
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_minor_locator(MultipleLocator(0.04))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.grid(which="major", color="#F2B8B8", lw=0.6)
    ax.grid(which="minor", color="#FBE4E4", lw=0.3)
    ax.set_ylim(*y_lim)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for s in ax.spines.values():
        s.set_visible(False)


def _ylim(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return (-1.5, 1.5)
    return (max(min(np.percentile(a, 0.2) - 0.2, -1.0), -6), min(max(np.percentile(a, 99.8) + 0.2, 1.5), 6))


def _xai_axis(ax, sal, seconds):
    sal = np.asarray(sal, float)[: int(seconds * FS_MODEL)]
    if sal.size == 0:
        ax.axis("off")
        return
    ax.imshow(sal[None, :], aspect="auto", cmap="YlOrRd", vmin=0, vmax=1,
              extent=[0, len(sal) / FS_MODEL, 0, 1])
    ax.set_yticks([])
    ax.set_xlim(0, seconds)
    ax.set_xlabel("Tiempo (s) - franja: importancia para el modelo (XAI)", fontsize=7, color="#5B6B7A")
    ax.tick_params(labelsize=7, length=2)


def png_ecg12(sig, saliency=None, fs=FS_MODEL, seconds=10.0):
    sig = np.asarray(sig, float)[:, : int(seconds * fs)]
    t = np.arange(sig.shape[1]) / fs
    yl = _ylim(sig)
    layout = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
    has_xai = saliency is not None and len(saliency) > 0
    fig = plt.figure(figsize=(10, 6.4 if has_xai else 6))
    gs = fig.add_gridspec(5 if has_xai else 4, 4, height_ratios=[1, 1, 1, 1.15] + ([0.28] if has_xai else []),
                          hspace=0.08, wspace=0.01)
    seg = seconds / 4
    for r, row in enumerate(layout):
        for c, lead in enumerate(row):
            ax = fig.add_subplot(gs[r, c])
            m = (t >= c * seg) & (t < (c + 1) * seg)
            ax.plot(t[m], sig[LEADS_12.index(lead)][m], color="#1B2733", lw=0.7)
            ax.set_xlim(c * seg, (c + 1) * seg)
            _paper_axes(ax, yl)
            ax.text(c * seg + 0.05, yl[1] - 0.1, lead, fontsize=8, va="top", color="#5B6B7A", weight="bold")
    ax = fig.add_subplot(gs[3, :])
    ax.plot(t, sig[1], color="#1B2733", lw=0.7)
    ax.set_xlim(0, seconds)
    _paper_axes(ax, yl)
    ax.text(0.05, yl[1] - 0.1, "II - ritmo", fontsize=8, va="top", color="#5B6B7A", weight="bold")
    if has_xai:
        _xai_axis(fig.add_subplot(gs[4, :]), saliency, seconds)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def png_rhythm(x, saliency=None, fs=FS_MODEL, seconds=10.0, lead="MLII"):
    x = np.asarray(x, float).reshape(-1)[: int(seconds * fs)]
    t = np.arange(len(x)) / fs
    has_xai = saliency is not None and len(saliency) > 0
    fig = plt.figure(figsize=(10, 2.6 if has_xai else 2.2))
    gs = fig.add_gridspec(2 if has_xai else 1, 1, height_ratios=[1, 0.25] if has_xai else [1], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    ax.plot(t, x, color="#1B2733", lw=0.7)
    ax.set_xlim(0, seconds)
    yl = _ylim(x)
    _paper_axes(ax, yl)
    ax.text(0.05, yl[1] - 0.1, lead, fontsize=8, va="top", color="#5B6B7A", weight="bold")
    if has_xai:
        _xai_axis(fig.add_subplot(gs[1]), saliency, seconds)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


# ------------------------------------------------------------------ PDF
class _Report(FPDF):
    def header(self):
        self.set_fill_color(*BRAND)
        self.rect(0, 0, 210, 18, "F")
        self.set_xy(10, 5)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 13)
        self.cell(120, 8, _latin("Q-MTL-XAI  |  Reporte de ECG asistido por IA"))
        self.set_font("Helvetica", "", 8)
        self.cell(70, 8, _latin(f"Generado: {datetime.now(TZ).strftime('%d/%m/%Y %H:%M')}"), align="R")
        self.set_text_color(*INK)
        self.set_y(24)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(*MUTED)
        self.multi_cell(0, 3.5, _latin(DISCLAIMER + f"   Pagina {self.page_no()}"), align="C", new_x="LMARGIN", new_y="NEXT")


def _section(pdf, title):
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(*BRAND)
    pdf.cell(0, 6, _latin(title.upper()), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*BRAND)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(2)
    pdf.set_text_color(*INK)


def _kv_row(pdf, pairs, widths):
    for (k, v), w in zip(pairs, widths):
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(*MUTED)
        x, y = pdf.get_x(), pdf.get_y()
        pdf.cell(w, 4, _latin(k.upper()))
        pdf.set_xy(x, y + 4)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(*INK)
        pdf.cell(w, 6, _latin(v))
        pdf.set_xy(x + w, y)
    pdf.ln(11)


def build_report(patient, study, signal=None, hr=None):
    """patient y study: dicts del backend. signal: señal guardada (250 Hz). hr: (lpm, ritmo) o None."""
    pdf = _Report(format="A4")
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_margins(10, 24, 10)
    pdf.add_page()

    pred = study.get("ai_prediction")
    task = task_of(study)
    current = is_current(pred)

    _section(pdf, "Paciente")
    age = age_from_birth(patient.get("birth_date"))
    _kv_row(pdf, [("Nombre", patient.get("full_name", "-")), ("DNI", patient.get("dni", "-")),
                  ("Edad", f"{age} años" if age is not None else "-"), ("Sexo", patient.get("gender") or "-")],
            [80, 40, 35, 35])

    _section(pdf, "Estudio")
    _kv_row(pdf, [("Fecha", fmt_dt(study.get("study_date"))),
                  ("Análisis", TASK_INFO.get(task, {}).get("label", "-")),
                  ("Modelo", MODEL_VERSION if current else "anterior"),
                  ("ID", str(study.get("id", ""))[:8])], [55, 45, 45, 45])

    # Resultado
    r, g, b = _hex_rgb(class_color(pred))
    pdf.set_fill_color(r, g, b)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 12, _latin(f"  {class_label(pred)}"), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(*INK)
    pdf.ln(2)
    conf = study.get("ai_confidence")
    abst = str(pred).upper() == "NO_APTA"
    _kv_row(pdf, [("Confianza", "no aplica" if abst or conf is None else f"{conf:.1%} ({confidence_band(conf)})"),
                  ("Calidad de señal", sqi_label(study.get("sqi_score"))),
                  ("Frecuencia estimada", f"{hr[0]} lpm ({hr[1].lower()})" if hr and hr[0] else "-"),
                  ("Validación médica", study.get("medical_validation") or "Pendiente")], [45, 45, 50, 50])
    if abst:
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(198, 40, 40)
        pdf.multi_cell(0, 5, _latin("La calidad de la señal no permitió un resultado confiable: repetir la toma."), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(*INK)
    if not current:
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.multi_cell(0, 4.5, _latin("Estudio analizado con una versión anterior del modelo; sus clases no "
                                      "corresponden al modelo actual."), new_x="LMARGIN", new_y="NEXT")

    # Trazado
    if signal is not None:
        sig = np.asarray(signal, float)
        sal = study.get("saliency_data")
        if isinstance(sal, str):
            import json
            try:
                sal = json.loads(sal)
            except Exception:
                sal = None
        if abst or not sal or not np.any(np.asarray(sal, float)):
            sal = None
        _section(pdf, "Trazado analizado (primeros 10 s)")
        try:
            if sig.ndim == 2 and sig.shape[0] == 12:
                img = png_ecg12(sig, sal)
                pdf.image(img, x=10, w=190)
            else:
                img = png_rhythm(sig.reshape(-1), sal)
                pdf.image(img, x=10, w=190)
            pdf.set_font("Helvetica", "", 7.5)
            pdf.set_text_color(*MUTED)
            pdf.multi_cell(0, 3.8, _latin("Papel: cuadro grande 0.2 s x 0.5 mV. Franja inferior: zonas del trazado "
                                          "que más influyeron en la decisión del modelo (mapa de saliencia)."), new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(*INK)
        except Exception as e:                               # el reporte sale aunque falle la figura
            pdf.set_font("Helvetica", "I", 8)
            pdf.multi_cell(0, 4, _latin(f"No se pudo dibujar el trazado: {e}"), new_x="LMARGIN", new_y="NEXT")

    ep = partes_of(study.get("xai_partes")) if not abst else None
    if ep:
        _section(pdf, "Explicación por partes del ECG")
        pdf.set_font("Helvetica", "", 9.5)
        pdf.multi_cell(0, 5, _latin(ep.get("frase", "")), new_x="LMARGIN", new_y="NEXT")
        p0 = float(ep.get("p_original") or 0)
        for i, t in enumerate(ep.get("top") or [], 1):
            pdf.set_font("Helvetica", "", 8.5)
            pdf.multi_cell(0, 4.5, _latin(f"{i}. {str(t.get('texto', ''))[:1].upper() + str(t.get('texto', ''))[1:]}: si fuera normal, P(isquemia) "
                                          f"{p0:.2f} -> {float(t.get('p_si_normal', 0)):.2f}"
                                          + (" (cambiaría el resultado)" if t.get("cambia_decision") else "")),
                           new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 7.5)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(0, 3.8, _latin("Método: cada parte (grupo de derivaciones x P, QRS, ST, T) se reemplaza por la de "
                                      "un latido normal de referencia. " + AVISO_ST), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(*INK)

    notes = study.get("medical_notes")
    if notes:
        _section(pdf, "Notas clínicas")
        pdf.set_font("Helvetica", "", 9.5)
        pdf.multi_cell(0, 5, _latin(notes), new_x="LMARGIN", new_y="NEXT")

    if study.get("llm_explanation"):
        _section(pdf, "Interpretación asistida")
        pdf.set_font("Helvetica", "", 9.5)
        pdf.multi_cell(0, 5, _latin(_plain_markdown(study["llm_explanation"])), new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
