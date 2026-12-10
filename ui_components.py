
"""Gráficos del dashboard (Plotly): ECG en papel milimetrado, mapa XAI, latidos y tendencias."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from clinical import (CLASS_INFO, ARR_CLASSES, LEADS_12, FS_MODEL, class_color, class_label,
                      minmax_downsample, norm_pred, partes_grid, partes_shading, GRUPO_LABEL, SEG_LABEL)

FONT = "Inter, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
INK, MUTED = "#1B2733", "#5B6B7A"
GRID_MAJOR, GRID_MINOR = "#F2B8B8", "#FBE4E4"
TRACE = "#1B2733"
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False, "responsive": True}
XAI_SCALE = [[0.0, "rgba(255,255,255,0)"], [0.35, "#FFE0B2"], [0.7, "#FB8C00"], [1.0, "#C62828"]]
LAYOUT_12 = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]


def _base(fig, height, margin=None):
    fig.update_layout(height=height, font=dict(family=FONT, color=INK, size=12),
                      paper_bgcolor="white", plot_bgcolor="white", showlegend=False,
                      margin=margin or dict(l=10, r=10, t=10, b=10), dragmode=False,
                      hoverlabel=dict(font=dict(family=FONT)))
    return fig


def _paper(fig, row=None, col=None, ticks=False, y_range=None):
    kw = dict(row=row, col=col) if row else {}
    fig.update_xaxes(showgrid=True, gridcolor=GRID_MAJOR, gridwidth=1, dtick=0.2, zeroline=False,
                     minor=dict(dtick=0.04, showgrid=True, gridcolor=GRID_MINOR, gridwidth=0.5),
                     showticklabels=ticks, ticks="", fixedrange=True, showline=False, **kw)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_MAJOR, gridwidth=1, dtick=0.5, zeroline=False,
                     minor=dict(dtick=0.1, showgrid=True, gridcolor=GRID_MINOR, gridwidth=0.5),
                     showticklabels=False, fixedrange=True, range=y_range, **kw)


def _y_range(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return [-1.5, 1.5]
    lo, hi = np.percentile(a, 0.2), np.percentile(a, 99.8)
    lo, hi = min(lo - 0.2, -1.0), max(hi + 0.2, 1.5)
    return [max(lo, -6.0), min(hi, 6.0)]


def _trace(t, y, max_points=3000, color=TRACE, width=1.1, name="ECG"):
    idx, yy = minmax_downsample(y, max_points)
    return go.Scatter(x=np.asarray(t)[idx], y=yy, mode="lines", line=dict(color=color, width=width),
                      name=name, hovertemplate="%{x:.2f} s · %{y:.2f} mV<extra></extra>")


def _xai_strip(fig, sal, row, col=1, t0=0.0, t1=None):
    sal = np.asarray(sal, dtype=float)
    t = np.arange(len(sal)) / FS_MODEL
    keep = (t >= t0) & (t <= (t1 if t1 is not None else np.inf))
    if not keep.any():
        return
    idx, z = minmax_downsample(sal[keep], 1500)
    fig.add_trace(go.Heatmap(x=t[keep][idx], z=[z], zmin=0, zmax=1, colorscale=XAI_SCALE, showscale=False,
                             hovertemplate="%{x:.2f} s · importancia %{z:.2f}<extra></extra>"), row=row, col=col)
    fig.update_yaxes(showticklabels=False, showgrid=False, fixedrange=True, row=row, col=col)
    fig.update_xaxes(showgrid=False, fixedrange=True, row=row, col=col)


# ------------------------------------------------------------------ 12 derivaciones
SHADE = ["rgba(198,40,40,0.20)", "rgba(251,140,0,0.16)", "rgba(251,140,0,0.10)"]   # 1.ª, 2.ª y 3.ª parte


def _shade_parts(fig, partes, seconds, seg, rhythm_row=4):
    """Sombrea en el 3×4 (y en la tira de II) las partes que más pesaron según la explicación por partes."""
    zones = partes_shading(partes)
    for z in zones[::-1]:                                     # la principal se dibuja al final (encima)
        color = SHADE[min(z["rank"], len(SHADE) - 1)]
        for lead in z["leads"]:
            for r, row in enumerate(LAYOUT_12):
                if lead not in row:
                    continue
                c = row.index(lead)
                lo, hi = c * seg, (c + 1) * seg
                for a, b in z["ventanas"]:
                    a, b = max(a, lo), min(b, hi, seconds)
                    if b > a:
                        fig.add_vrect(x0=a, x1=b, fillcolor=color, line_width=0, layer="below",
                                      row=r + 1, col=c + 1)
            if lead.upper() == "II" and rhythm_row:
                for a, b in z["ventanas"]:
                    a, b = max(a, 0.0), min(b, seconds)
                    if b > a:
                        fig.add_vrect(x0=a, x1=b, fillcolor=color, line_width=0, layer="below",
                                      row=rhythm_row, col=1)
    return len(zones)


def fig_ecg12(sig, fs, saliency=None, names=None, seconds=10.0, partes=None):
    """Formato clínico 3×4 (2.5 s por columna) + tira de ritmo en II + mapa XAI combinado.
    partes: explicacion_partes del backend; si viene, se sombrean las partes que más pesaron."""
    sig = np.asarray(sig, dtype=float)
    names = list(names) if names and len(names) == 12 else list(LEADS_12)
    pos = {n.upper(): i for i, n in enumerate(names)}
    n = min(sig.shape[1], int(round(seconds * fs)))
    sig = sig[:, :n]
    t = np.arange(n) / fs
    has_xai = saliency is not None and len(saliency) > 0
    rows = 5 if has_xai else 4
    specs = [[{}, {}, {}, {}] for _ in range(3)] + [[{"colspan": 4}, None, None, None]]
    heights = [1, 1, 1, 1.15]
    if has_xai:
        specs.append([{"colspan": 4}, None, None, None])
        heights.append(0.22)
    fig = make_subplots(rows=rows, cols=4, specs=specs, row_heights=heights,
                        horizontal_spacing=0.004, vertical_spacing=0.025)
    yr = _y_range(sig)
    seg = seconds / 4
    for r, row in enumerate(LAYOUT_12):
        for c, lead in enumerate(row):
            i = pos.get(lead.upper(), LEADS_12.index(lead))
            m = (t >= c * seg) & (t < (c + 1) * seg)
            fig.add_trace(_trace(t[m], sig[i][m], 1200, name=lead), row=r + 1, col=c + 1)
            _paper(fig, r + 1, c + 1, y_range=yr)
            fig.update_xaxes(range=[c * seg, (c + 1) * seg], row=r + 1, col=c + 1)
            fig.add_annotation(text=f"<b>{lead}</b>", x=c * seg + 0.05, y=yr[1] - 0.15, xanchor="left",
                               yanchor="top", showarrow=False, font=dict(size=11, color=MUTED),
                               row=r + 1, col=c + 1)
    ii = pos.get("II", 1)
    fig.add_trace(_trace(t, sig[ii], 4000, name="II"), row=4, col=1)
    _paper(fig, 4, 1, ticks=not has_xai, y_range=yr)
    fig.update_xaxes(range=[0, seconds], row=4, col=1)
    fig.add_annotation(text="<b>II · ritmo</b>", x=0.05, y=yr[1] - 0.15, xanchor="left", yanchor="top",
                       showarrow=False, font=dict(size=11, color=MUTED), row=4, col=1)
    if partes:
        _shade_parts(fig, partes, seconds, seg)
    if has_xai:
        _xai_strip(fig, saliency, 5, 1, 0, seconds)
        fig.update_xaxes(range=[0, seconds], showticklabels=True, ticksuffix=" s", dtick=1, row=5, col=1)
    return _base(fig, 640 if has_xai else 600, dict(l=6, r=6, t=6, b=24))


def fig_partes(partes):
    """Mapa 4 × 4 (grupo de derivaciones × P, QRS, ST, T): cuánto empuja cada parte hacia isquemia (log-odds).
    Rojo = esa parte acerca a isquemia (si fuera normal, P bajaría); azul = la aleja. Texto: P si fuera normal."""
    g = partes_grid(partes)
    if g is None:
        return None
    grupos, segs, Z, P = g
    zmax = max(1.0, float(np.nanmax(np.abs(Z)))) if np.isfinite(Z).any() else 1.0
    text = [[("" if not np.isfinite(Z[i, j]) else f"{Z[i, j]:+.1f}<br><span style='font-size:10px'>"
              f"P→{P[i, j]:.2f}</span>") for j in range(len(segs))] for i in range(len(grupos))]
    fig = go.Figure(go.Heatmap(
        z=Z, x=[SEG_LABEL.get(x, x) for x in segs], y=[GRUPO_LABEL.get(gr, gr) for gr in grupos],
        zmin=-zmax, zmax=zmax, colorscale=[[0.0, "#1565C0"], [0.5, "#FFFFFF"], [1.0, "#C62828"]],
        text=text, texttemplate="%{text}", textfont=dict(size=12, color=INK), xgap=3, ygap=3, showscale=False,
        hovertemplate="%{y} · %{x}<br>empuje hacia isquemia %{z:+.2f} log-odds<extra></extra>"))
    fig.update_yaxes(autorange="reversed", fixedrange=True, showgrid=False)
    fig.update_xaxes(side="top", fixedrange=True, showgrid=False)
    return _base(fig, 250, dict(l=6, r=6, t=28, b=6))


# ------------------------------------------------------------------ una derivación
def fig_rhythm(x, fs, start, end, saliency=None, beats=None, lead_name="MLII"):
    """Ventana de una derivación con latidos marcados por clase y, debajo, el mapa XAI."""
    x = np.asarray(x, dtype=float).reshape(-1)
    i0, i1 = int(start * fs), int(min(len(x), end * fs))
    t = np.arange(i0, i1) / fs
    y = x[i0:i1]
    has_xai = saliency is not None and len(saliency) > 0
    fig = make_subplots(rows=2 if has_xai else 1, cols=1, shared_xaxes=True,
                        row_heights=[0.84, 0.16] if has_xai else [1], vertical_spacing=0.02)
    yr = _y_range(y)
    fig.add_trace(_trace(t, y, 4000, name=lead_name), row=1, col=1)
    _paper(fig, 1, 1, ticks=not has_xai, y_range=[yr[0], yr[1] + 0.35])
    if beats:
        for cls in ARR_CLASSES:
            bt = [b["t"] for b in beats if b.get("clase") == cls and start <= b["t"] <= end]
            if not bt:
                continue
            color = class_color(cls)
            fig.add_trace(go.Scatter(
                x=bt, y=[yr[1] + 0.12] * len(bt), mode="markers+text" if cls != "N" else "markers",
                text=[cls] * len(bt), textposition="top center", textfont=dict(color=color, size=11),
                marker=dict(symbol="triangle-down", size=9 if cls != "N" else 6,
                            color=color if cls != "N" else "#B0BEC5"),
                hovertemplate=f"{class_label(cls)} · %{{x:.2f}} s<extra></extra>"), row=1, col=1)
    fig.add_annotation(text=f"<b>{lead_name}</b>", x=start + 0.05, y=yr[1] + 0.3, xanchor="left",
                       yanchor="top", showarrow=False, font=dict(size=11, color=MUTED), row=1, col=1)
    fig.update_xaxes(range=[start, end], row=1, col=1)
    if has_xai:
        _xai_strip(fig, saliency, 2, 1, start, end)
        fig.update_xaxes(range=[start, end], showticklabels=True, ticksuffix=" s", dtick=1, row=2, col=1)
    else:
        fig.update_xaxes(ticksuffix=" s", row=1, col=1)
    return _base(fig, 330, dict(l=6, r=6, t=6, b=24))


def fig_overview(x, fs, beats=None, window=None):
    """Tira completa reducida: ubica la ventana mostrada y los latidos anormales."""
    x = np.asarray(x, dtype=float).reshape(-1)
    t = np.arange(len(x)) / fs
    fig = go.Figure(_trace(t, x, 1500, color="#78909C", width=0.8))
    if window:
        fig.add_vrect(x0=window[0], x1=window[1], fillcolor="rgba(15,110,140,0.12)",
                      line=dict(color="#0F6E8C", width=1))
    y_top = float(np.nanmax(x)) if len(x) else 1
    for cls in ("S", "V", "F"):
        bt = [b["t"] for b in (beats or []) if b.get("clase") == cls]
        if bt:
            fig.add_trace(go.Scatter(x=bt, y=[y_top] * len(bt), mode="markers",
                                     marker=dict(symbol="line-ns", size=10, line=dict(width=2, color=class_color(cls))),
                                     hovertemplate=f"{cls} · %{{x:.1f}} s<extra></extra>"))
    fig.update_xaxes(showgrid=False, ticksuffix=" s", fixedrange=True, range=[0, t[-1] if len(t) else 1])
    fig.update_yaxes(visible=False, fixedrange=True)
    return _base(fig, 110, dict(l=6, r=6, t=4, b=22))


def fig_signal_preview(sig, fs, names=None, seconds=None):
    """Vista previa rápida antes de analizar: derivación de ritmo, todo el archivo reducido."""
    sig = np.asarray(sig, dtype=float)
    x = sig[1] if sig.ndim == 2 and sig.shape[0] == 12 else (sig[0] if sig.ndim == 2 else sig)
    if seconds:
        x = x[: int(seconds * fs)]
    t = np.arange(len(x)) / fs
    fig = go.Figure(_trace(t, x, 3000))
    _paper(fig, ticks=True, y_range=_y_range(x))
    fig.update_xaxes(ticksuffix=" s", dtick=1 if len(x) / fs <= 20 else 5, showticklabels=True)
    return _base(fig, 220, dict(l=6, r=6, t=6, b=24))


# ------------------------------------------------------------------ resultados
def fig_isq_probability(p_isq, threshold):
    fig = go.Figure(go.Indicator(
        mode="number+gauge", value=round(100 * float(p_isq), 1), number=dict(suffix=" %", font=dict(size=26)),
        gauge=dict(shape="bullet", axis=dict(range=[0, 100], ticksuffix="%"),
                   bar=dict(color=CLASS_INFO["ISQ"]["color"] if p_isq >= threshold else CLASS_INFO["NORM"]["color"],
                            thickness=0.55),
                   threshold=dict(line=dict(color=INK, width=3), thickness=0.9, value=100 * threshold),
                   steps=[dict(range=[0, 100 * threshold], color="#EEF5EF"),
                          dict(range=[100 * threshold, 100], color="#FBEDED")]),
        domain=dict(x=[0.12, 1], y=[0, 1])))
    fig.add_annotation(text="P(isquemia)", x=0, y=0.5, xref="paper", yref="paper", showarrow=False,
                       xanchor="left", font=dict(size=12, color=MUTED))
    return _base(fig, 90, dict(l=6, r=16, t=8, b=8))


def fig_beat_counts(counts):
    total = max(1, sum(counts.get(c, 0) for c in ARR_CLASSES))
    cls = ARR_CLASSES[::-1]
    vals = [counts.get(c, 0) for c in cls]
    fig = go.Figure(go.Bar(
        y=[class_label(c) for c in cls], x=vals, orientation="h",
        marker=dict(color=[class_color(c) for c in cls]),
        text=[f"{v}  ({100 * v / total:.0f} %)" for v in vals], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x} latidos<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, max(vals + [1]) * 1.35], fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return _base(fig, 170, dict(l=6, r=10, t=6, b=6))


# ------------------------------------------------------------------ resumen del paciente
def fig_timeline(rows):
    """rows: lista de dict(fecha datetime, pred, conf, sqi). Un punto por estudio, color por clase."""
    order = ["NO_APTA", "F", "V", "S", "N", "ISQ", "NORM"]
    present = [c for c in order if any(norm_pred(r["pred"]) == c for r in rows)]
    fig = go.Figure()
    for c in present:
        rr = [r for r in rows if norm_pred(r["pred"]) == c]
        fig.add_trace(go.Scatter(
            x=[r["fecha"] for r in rr], y=[class_label(c)] * len(rr), mode="markers",
            marker=dict(size=13, color=class_color(c), line=dict(color="white", width=1.5)),
            customdata=[[f"{(r['conf'] or 0):.0%}", r["sqi"] or "—"] for r in rr],
            hovertemplate="%{x|%d/%m/%Y %H:%M}<br>%{y} · confianza %{customdata[0]} · SQI %{customdata[1]}"
                          "<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=[class_label(c) for c in present], fixedrange=True,
                     showgrid=True, gridcolor="#EEF2F5")
    fig.update_xaxes(showgrid=False, fixedrange=True)
    return _base(fig, max(160, 46 * len(present) + 60), dict(l=6, r=10, t=6, b=24))


def fig_hr_trend(points):
    """points: lista de dict(fecha, bpm, ritmo, pred)."""
    fig = go.Figure()
    fig.add_hrect(y0=60, y1=100, fillcolor="rgba(46,125,50,0.07)", line_width=0)
    xs = [p["fecha"] for p in points]
    fig.add_trace(go.Scatter(x=xs, y=[p["bpm"] for p in points], mode="lines+markers",
                             line=dict(color="#90A4AE", width=1.5, dash="dot"),
                             marker=dict(size=10, color=["#C62828" if p["ritmo"] == "Irregular" else "#0F6E8C"
                                                         for p in points],
                                         symbol=["diamond" if p["ritmo"] == "Irregular" else "circle"
                                                 for p in points], line=dict(color="white", width=1)),
                             customdata=[[p["ritmo"], class_label(p["pred"])] for p in points],
                             hovertemplate="%{x|%d/%m/%Y}<br>%{y} lpm · ritmo %{customdata[0]}<br>"
                                           "%{customdata[1]}<extra></extra>"))
    lo = min([p["bpm"] for p in points] + [50]) - 10
    hi = max([p["bpm"] for p in points] + [110]) + 10
    fig.update_yaxes(range=[lo, hi], title=None, ticksuffix=" lpm", fixedrange=True, gridcolor="#EEF2F5")
    fig.update_xaxes(showgrid=False, fixedrange=True)
    return _base(fig, 220, dict(l=6, r=10, t=6, b=24))


def fig_donut(counts, title):
    labels = [k for k, v in counts.items() if v]
    fig = go.Figure(go.Pie(labels=[class_label(k) for k in labels], values=[counts[k] for k in labels],
                           hole=0.62, sort=False, marker=dict(colors=[class_color(k) for k in labels],
                                                              line=dict(color="white", width=2)),
                           textinfo="value", hovertemplate="%{label}: %{value}<extra></extra>"))
    fig.add_annotation(text=f"<b>{sum(counts.values())}</b><br>{title}",
                       showarrow=False, font=dict(size=18))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
    return _base(fig, 260, dict(l=6, r=6, t=6, b=6)).update_layout(showlegend=True)
