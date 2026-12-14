
"""Q-MTL-XAI · Dashboard clínico v4.1 (modelos finales + explicación por partes del backend v4.4).

Modo Clínico: pacientes → Resumen / Historial / Nuevo ECG (se guarda).
Entorno de pruebas: Sandbox con ejemplos (no se guarda), Acerca del modelo, Cómo leer los resultados, Galería XAI.
"""
import os
import glob
import json
import html
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
import requests
import streamlit as st

import clinical as C
import ui_components as U
from api_client import APIClient, APIError, SessionExpired

BACKEND_URL = os.environ.get("BACKEND_URL", "https://q-mtl-xai-backend-clinico.onrender.com")
APP_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(APP_DIR, "assets")
XAI_DIR = os.path.join(ASSETS_DIR, "xai")
EX_DIR = os.path.join(ASSETS_DIR, "ejemplos")
APP_VERSION = "v4.1"
DISCLAIMER = ("Herramienta de apoyo a la decisión clínica. No reemplaza el juicio de un profesional de la salud.")

st.set_page_config(page_title="Q-MTL-XAI · ECG clínico", page_icon="🫀", layout="wide",
                   initial_sidebar_state="expanded")

# =====================================================================================
# ESTILO
# =====================================================================================
st.markdown("""
<style>
:root { --brand:#0F6E8C; --ink:#1B2733; --muted:#5B6B7A; --line:#E3E9EE; --soft:#F4F7F9; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }
h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.01em; }
[data-testid="stSidebar"] { background: #F4F7F9; border-right: 1px solid var(--line); }
[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; }
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; }
.qm-brand { font-weight: 800; font-size: 1.15rem; color: var(--ink); }
.qm-brand span { color: var(--brand); }
.qm-sub { color: var(--muted); font-size: .86rem; }
.qm-hero { text-align:center; margin: 2.2rem 0 1.4rem; }
.qm-hero h1 { font-size: 2.2rem; margin-bottom: .2rem; }
.qm-hero p { color: var(--muted); font-size: 1rem; }
.qm-card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 18px; }
.qm-patient { display:flex; align-items:center; gap:16px; background:#fff; border:1px solid var(--line);
  border-radius:14px; padding:14px 18px; margin: .4rem 0 1rem; }
.qm-avatar { width:46px; height:46px; border-radius:50%; background:#E1EFF3; color:var(--brand);
  display:flex; align-items:center; justify-content:center; font-weight:800; font-size:1.05rem; }
.qm-patient .name { font-weight:700; font-size:1.15rem; color:var(--ink); }
.qm-patient .meta { color:var(--muted); font-size:.88rem; }
.qm-banner { border-radius:14px; padding:16px 20px; border:1px solid; display:flex; justify-content:space-between;
  align-items:center; gap:16px; margin-bottom: .8rem; }
.qm-banner .lbl { font-size:.78rem; text-transform:uppercase; letter-spacing:.05em; opacity:.85; }
.qm-banner .res { font-size:1.6rem; font-weight:800; line-height:1.15; }
.qm-banner .desc { font-size:.92rem; color:var(--ink); margin-top:2px; }
.qm-banner .right { text-align:right; }
.qm-banner .conf { font-size:1.6rem; font-weight:800; }
.qm-chip { display:inline-block; padding:2px 9px; border-radius:999px; font-size:.78rem; font-weight:600;
  margin:2px 4px 2px 0; border:1px solid transparent; }
.qm-pill { display:inline-flex; align-items:center; gap:6px; font-size:.8rem; padding:3px 10px; border-radius:999px;
  background:#fff; border:1px solid var(--line); color:var(--ink); }
.qm-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.qm-kicker { font-size:.75rem; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); font-weight:700;
  margin: .2rem 0 .3rem; }
.qm-note { background:#FFF8E1; border:1px solid #F3D27A; border-radius:10px; padding:10px 14px; font-size:.9rem; }
.qm-disclaimer { font-size:.75rem; color:var(--muted); }
.qm-step { font-weight:700; color:var(--brand); font-size:.8rem; text-transform:uppercase; letter-spacing:.05em; }
.qm-why { border-radius:10px; padding:10px 14px; font-size:.95rem; color:var(--ink); margin:.2rem 0 .6rem; }
.qm-why .tag { font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; font-weight:700; }
</style>
""", unsafe_allow_html=True)


def esc(s):
    return html.escape(str(s if s is not None else ""))


def chip(text, color, bg=None):
    return (f'<span class="qm-chip" style="color:{color};background:{bg or "#fff"};border-color:{color}33">'
            f'{esc(text)}</span>')


def kicker(text):
    st.markdown(f'<div class="qm-kicker">{esc(text)}</div>', unsafe_allow_html=True)


# =====================================================================================
# ESTADO, SERVIDOR Y CACHÉ
# =====================================================================================
DEFAULTS = {"logged_in": False, "doctor": None, "current_patient": None, "nav_mode": "Pacientes",
            "pt_section": "Resumen", "lab_section": "Sandbox", "flash": None, "dni_not_found": None}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
if "client" not in st.session_state:
    st.session_state.client = APIClient(BACKEND_URL)
client: APIClient = st.session_state.client


@st.cache_resource
def _waker():
    return {"last": 0.0, "lock": threading.Lock()}


def _wake_in_background():
    w = _waker()
    with w["lock"]:
        if time.time() - w["last"] < 75:
            return
        w["last"] = time.time()
    threading.Thread(target=lambda: APIClient(BACKEND_URL).wake(), daemon=True).start()


@st.cache_data(ttl=45, show_spinner=False)
def backend_health(url):
    try:
        r = requests.get(f"{url}/health", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def backend_pill():
    h = backend_health(BACKEND_URL)
    if h:
        return '<span class="qm-pill"><span class="qm-dot" style="background:#2E7D32"></span>Servidor activo</span>', h
    _wake_in_background()
    return ('<span class="qm-pill"><span class="qm-dot" style="background:#F9A825"></span>'
            'Servidor despertando (≈1 min)</span>'), None


@st.cache_data(ttl=60, show_spinner=False)
def cached_studies(patient_id, token, _client):
    return _client.list_studies(patient_id)


@st.cache_data(ttl=900, max_entries=64, show_spinner=False)
def cached_signal(study_id, token, _client):
    return np.asarray(_client.get_study_signal(study_id), dtype=np.float32)


@st.cache_data(ttl=900, show_spinner=False)
def cached_hr_points(items, token, _client):
    """items: tupla de (id, fecha, pred). Descarga en paralelo solo los últimos estudios y estima la FC."""
    def one(it):
        sid, fecha, pred = it
        try:
            sig = np.asarray(_client.get_study_signal(sid), dtype=np.float64)
            bpm, ritmo = C.hr_from_signal(C.rhythm_lead(sig), C.FS_MODEL)
            if bpm:
                return dict(fecha=C.parse_dt(fecha), bpm=bpm, ritmo=ritmo, pred=pred)
        except Exception:
            return None
        return None
    with ThreadPoolExecutor(max_workers=4) as ex:
        pts = [p for p in ex.map(one, items) if p]
    return sorted(pts, key=lambda p: p["fecha"])


def refresh_patient_data():
    cached_studies.clear()
    cached_hr_points.clear()


def expire_session(msg="Su sesión expiró. Vuelva a iniciar sesión."):
    keep = {"client"}
    for k in list(st.session_state.keys()):
        if k not in keep:
            del st.session_state[k]
    client.logout()
    st.session_state["flash"] = msg
    st.rerun()


def api(fn, *args, **kwargs):
    """Llama al backend y muestra el error en español si falla. Devuelve None si hubo error."""
    try:
        return fn(*args, **kwargs)
    except SessionExpired as e:
        expire_session(e.message)
    except APIError as e:
        st.error(e.message, icon="⚠️")
    except Exception as e:                                   # error inesperado: mensaje corto
        st.error(f"Error inesperado: {e}", icon="⚠️")
    return None


@st.cache_data(show_spinner=False)
def load_model_info():
    p = os.path.join(ASSETS_DIR, "model_info.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


@st.cache_data(show_spinner=False)
def load_examples():
    p = os.path.join(EX_DIR, "ejemplos.json")
    if not os.path.exists(p):
        return []
    items = json.load(open(p, encoding="utf-8"))
    return [e for e in items if os.path.exists(os.path.join(EX_DIR, e["archivo"]))]


# =====================================================================================
# LOGIN
# =====================================================================================
def show_login():
    pill, _ = backend_pill()
    st.markdown(f"""
    <div class="qm-hero">
      <h1>🫀 Q-MTL-XAI <span style="color:#0F6E8C">Clínico</span></h1>
      <p>Detección asistida de isquemia y arritmias en ECG, con control de calidad de señal y explicaciones.</p>
      {pill}
    </div>""", unsafe_allow_html=True)
    if st.session_state.get("flash"):
        st.info(st.session_state.pop("flash"), icon="🔒")
    _, mid, _ = st.columns([1, 1.25, 1])
    with mid:
        t_in, t_reg = st.tabs(["Iniciar sesión", "Crear cuenta"])
        with t_in:
            with st.form("login"):
                email = st.text_input("Correo", placeholder="nombre@hospital.pe")
                pwd = st.text_input("Contraseña", type="password")
                ok = st.form_submit_button("Ingresar", type="primary", width="stretch")
            if ok:
                if not email or not pwd:
                    st.warning("Ingrese su correo y contraseña.")
                else:
                    with st.spinner("Verificando…"):
                        data = api(client.login, email.strip(), pwd)
                    if data:
                        st.session_state.logged_in, st.session_state.doctor = True, data
                        st.rerun()
        with t_reg:
            with st.form("register"):
                n2 = st.text_input("Nombre completo")
                e2 = st.text_input("Correo")
                p2 = st.text_input("Contraseña (mínimo 8 caracteres)", type="password")
                l2 = st.text_input("N.º de colegiatura (opcional)")
                ok2 = st.form_submit_button("Crear cuenta", type="primary", width="stretch")
            if ok2:
                if not (n2 and e2 and p2):
                    st.warning("Complete nombre, correo y contraseña.")
                elif len(p2) < 8:
                    st.warning("La contraseña debe tener al menos 8 caracteres.")
                else:
                    with st.spinner("Creando cuenta…"):
                        data = api(client.register, e2.strip(), p2, n2.strip(), l2.strip() or None)
                    if data:
                        st.session_state.logged_in, st.session_state.doctor = True, data
                        st.rerun()
        st.markdown(f'<p class="qm-disclaimer" style="text-align:center;margin-top:1rem">{DISCLAIMER}</p>',
                    unsafe_allow_html=True)


# =====================================================================================
# VISOR DE RESULTADOS (compartido por Nuevo ECG, Sandbox e Historial)
# =====================================================================================
def result_banner(result):
    pred = C.norm_pred(result.get("prediction"))
    info = C.CLASS_INFO.get(pred, {})
    color, bg = C.class_color(pred), C.class_bg(pred)
    task = C.TASK_INFO.get(result.get("task"), {}).get("label", "")
    if pred == "NO_APTA":
        msg = (result.get("sqi_detail") or {}).get("mensaje") or "Calidad insuficiente."
        right = '<div class="right"><div class="lbl">Acción</div><div class="conf">Repetir la toma</div></div>'
        desc = f"{esc(msg)} Revise electrodos, contacto con la piel y movimiento del paciente."
    else:
        conf = float(result.get("confidence") or 0)
        right = (f'<div class="right"><div class="lbl">Confianza</div><div class="conf">{conf:.0%}</div>'
                 f'<div class="lbl">{C.confidence_band(conf)}</div></div>')
        desc = esc(info.get("desc", ""))
        if result.get("task") == "arritmia" and pred == "N":
            desc = "No se detectaron latidos S ni V en el tramo analizado."
    st.markdown(f"""
    <div class="qm-banner" style="background:{bg};border-color:{color}55">
      <div><div class="lbl" style="color:{color}">{esc(task)} · resultado</div>
           <div class="res" style="color:{color}">{esc(C.class_label(pred))}</div>
           <div class="desc">{desc}</div></div>
      {right}
    </div>""", unsafe_allow_html=True)


def quality_chips(result):
    d = result.get("sqi_detail") or {}
    if result.get("task") == "isquemia" and d.get("niveles_por_derivacion"):
        lv = d["niveles_por_derivacion"]
        names = C.LEADS_12 if len(lv) == 12 else [f"D{i + 1}" for i in range(len(lv))]
        items = [chip(f"{n}", C.SQI_INFO.get(v, {}).get("color", "#999"), "#fff") for n, v in zip(names, lv)]
        return "Calidad por derivación: " + "".join(items)
    if result.get("task") == "arritmia" and d.get("niveles_por_ventana_10s"):
        lv = d["niveles_por_ventana_10s"]
        items = [chip(f"{10 * i}–{10 * (i + 1)} s", C.SQI_INFO.get(v, {}).get("color", "#999"), "#fff")
                 for i, v in enumerate(lv[:30])]
        more = f" … (+{len(lv) - 30})" if len(lv) > 30 else ""
        return "Calidad por tramo de 10 s: " + "".join(items) + more
    return ""


@st.fragment
def rhythm_viewer(key, x, fs, saliency=None, beats=None, lead="MLII"):
    """Visor de una derivación por ventanas de 10 s. Se actualiza solo (fragmento) al mover la ventana."""
    total = len(x) / fs
    width = 10.0 if total > 12 else total
    abn = C.abnormal_beats(beats)
    sel_key, applied_key, win_key = f"{key}_tbl", f"{key}_tbl_applied", f"{key}_win"
    sel = st.session_state.get(sel_key)
    rows = []
    try:
        rows = list(sel["selection"]["rows"]) if sel else []
    except Exception:
        rows = []
    if rows and rows[0] < len(abn) and st.session_state.get(applied_key) != rows[0]:
        st.session_state[applied_key] = rows[0]
        st.session_state[win_key] = float(round(max(0.0, min(abn[rows[0]]["t"] - width / 2, total - width))))
    if total > width:
        start = st.slider("Ventana (inicio, s)", 0.0, float(max(0.0, total - width)), step=1.0, key=win_key,
                          help="Mueva la ventana de 10 s o elija un latido en la tabla para ir a él.")
    else:
        start = 0.0
    s0, s1 = C.window_bounds(total, start, width)
    st.plotly_chart(U.fig_rhythm(x, fs, s0, s1, saliency, beats, lead), config=U.PLOT_CONFIG, key=f"{key}_fig")
    if total > width:
        st.plotly_chart(U.fig_overview(x, fs, beats, (s0, s1)), config=U.PLOT_CONFIG, key=f"{key}_ov")
    if abn:
        kicker(f"Latidos no normales ({len(abn)}) · seleccione uno para verlo")
        df = pd.DataFrame([{"Tiempo (s)": round(b["t"], 2), "Clase": C.class_label(b["clase"]),
                            "Confianza": f'{b.get("conf", 0):.0%}'} for b in abn])
        st.dataframe(df, hide_index=True, height=min(260, 38 + 35 * len(df)), on_select="rerun",
                     selection_mode="single-row", key=sel_key, width="stretch")


def render_result(result, sig, fs, names, key, reference=None, threshold=0.56):
    """Muestra un resultado del backend. sig: señal original (L, n) a 'fs'."""
    result_banner(result)
    pred = C.norm_pred(result.get("prediction"))
    task = result.get("task")
    sig = np.asarray(sig, dtype=np.float64)
    x = C.rhythm_lead(sig, names)

    if reference:
        st.markdown(f'<div class="qm-note">📌 <b>Ejemplo ilustrativo.</b> {esc(reference)}</div>',
                    unsafe_allow_html=True)
        st.write("")

    # --- indicadores
    if task == "arritmia" and result.get("beats"):
        bpm, ritmo = C.hr_from_beats(result["beats"])
    else:
        bpm, ritmo = C.hr_from_signal(x, fs) if pred != "NO_APTA" else (None, None)
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True):
        st.metric("Confianza", "—" if pred == "NO_APTA" else f"{float(result.get('confidence') or 0):.0%}",
                  help="Qué tan seguro está el modelo en ESTE caso. No es la exactitud del modelo.")
    with c2, st.container(border=True):
        st.metric("Calidad de señal", C.sqi_label(result.get("sqi")),
                  help="Evaluada por el modelo SQI. Con calidad mala el sistema se abstiene.")
    with c3, st.container(border=True):
        st.metric("Frecuencia estimada", f"{bpm} lpm" if bpm else "—",
                  help="Estimación a partir de los latidos detectados. Referencial.")
        if ritmo:
            st.caption(f"Ritmo {ritmo.lower()}")
    with c4, st.container(border=True):
        lat = result.get("latency_ms")
        st.metric("Tiempo de análisis", f"{lat / 1000:.1f} s" if lat else "—",
                  help="Tiempo de cálculo en el servidor.")

    chips_html = quality_chips(result)
    if chips_html:
        st.markdown(f'<div class="qm-sub" style="margin:.2rem 0 .6rem">{chips_html}</div>', unsafe_allow_html=True)
    d = result.get("sqi_detail") or {}
    if pred != "NO_APTA" and d.get("mensaje"):
        st.info(d["mensaje"], icon="ℹ️")

    # --- detalle por tarea
    if task == "arritmia" and result.get("summary"):
        s = result["summary"]
        a, b = st.columns([1.1, 1])
        with a:
            kicker("Conteo de latidos")
            st.plotly_chart(U.fig_beat_counts(s.get("conteo", {})), config=U.PLOT_CONFIG, key=f"{key}_counts")
        with b:
            kicker("Resumen")
            st.markdown(f"- **{s.get('latidos_analizados', 0)}** latidos analizados en **{s.get('duracion_s', 0)} s**")
            if d.get("latidos_excluidos"):
                st.markdown(f"- **{d['latidos_excluidos']}** latidos excluidos por mala calidad de señal")
            if d.get("recortada_a_5_min"):
                st.markdown("- La señal se recortó a los primeros 5 minutos")
            st.markdown("- El resultado principal es la clase anormal (S o V) más frecuente; "
                        "si no hay, es N.")
            if d.get("nota_F"):
                st.warning(d["nota_F"], icon="⚠️")
    elif task == "isquemia" and pred != "NO_APTA":
        p = (result.get("probabilities") or {}).get("ISQ")
        if p is not None:
            kicker("Probabilidad de isquemia")
            st.plotly_chart(U.fig_isq_probability(p, threshold), config=U.PLOT_CONFIG, key=f"{key}_prob")
            st.caption(f"Línea negra: umbral de decisión ({threshold:.2f}), elegido en validación. "
                       "Por encima se informa Isquemia.")
        partes_block(result.get("explicacion_partes"), key)

    # --- trazado
    kicker("Trazado analizado")
    sal = result.get("saliency") if pred != "NO_APTA" else None
    if sal is not None and not np.any(np.asarray(sal)):
        sal = None
    if task == "isquemia":
        ep = C.partes_of(result.get("explicacion_partes")) if pred != "NO_APTA" else None
        st.plotly_chart(U.fig_ecg12(sig, fs, sal, names, partes=ep), config=U.PLOT_CONFIG, key=f"{key}_ecg12")
        st.caption(ecg12_caption(sal is not None, ep))
    else:
        rhythm_viewer(key, x, fs, sal, result.get("beats"), (names or ["MLII"])[0] if names else "MLII")
        st.caption("Triángulos: latidos detectados (gris = N; con letra = S, V o F). "
                   + ("Franja inferior: zonas que más influyeron en la clasificación de cada latido (mapa XAI)."
                      if sal is not None else ""))


def ecg12_caption(has_sal, ep, saved=False):
    txt = ("Señal guardada: filtrada y llevada a 250 Hz (primeros 10 s, los que analizó el modelo). " if saved else
           "Formato clínico: 2.5 s por columna y tira de ritmo en II (primeros 10 s, los que analiza el modelo). ")
    txt += "Papel: cuadro grande = 0.2 s × 0.5 mV. "
    if ep and C.partes_shading(ep):
        txt += ("Sombreado: las partes del ECG que más pesaron, en sus derivaciones (rojo = la principal; "
                "naranja = la 2.ª y 3.ª). ")
    if has_sal:
        txt += "Franja inferior: mapa de saliencia (combinado de las 12 derivaciones)."
    return txt


def partes_block(partes, key):
    """Explicación por partes del ECG (isquemia): qué pesó y qué P(isquemia) quedaría si esa parte fuera normal."""
    ep = C.partes_of(partes)
    if ep is None:
        if isinstance(partes, dict) and partes.get("mensaje"):
            st.caption(f"Explicación por partes: {partes['mensaje']}")
        return
    sentido = ep.get("sentido") or "sostiene_isquemia"
    info = C.SENTIDO_INFO.get(sentido, C.SENTIDO_INFO["sostiene_isquemia"])
    p0 = float(ep.get("p_original") or 0)
    with st.container(border=True):
        kicker("Qué parte del ECG pesó · explicación por partes")
        st.markdown(f'<div class="qm-why" style="border-left:4px solid {info["color"]};background:{info["bg"]}">'
                    f'<div class="tag" style="color:{info["color"]}">{esc(info["label"])}</div>'
                    f'{esc(ep.get("frase", ""))}</div>', unsafe_allow_html=True)
        top = ep.get("top") or []
        if top:
            st.dataframe(pd.DataFrame([{
                "#": i + 1,
                "Parte del ECG": (lambda s: s[:1].upper() + s[1:])(str(t.get("texto", t.get("parte", "")))),
                "P(isquemia) si fuera normal": f"{p0:.2f} → {float(t.get('p_si_normal', 0)):.2f}",
                "¿Cambia el resultado?": "Sí" if t.get("cambia_decision") else "No",
                "Peso (log-odds)": round(float(t.get("caida_logodds", 0)), 2)} for i, t in enumerate(top)]),
                hide_index=True, width="stretch")
        with st.expander("Ver las 16 partes del ECG"):
            fig = U.fig_partes(ep)
            if fig is not None:
                st.plotly_chart(fig, config=U.PLOT_CONFIG, key=f"{key}_partes")
                st.caption("Cada casilla: cuánto empuja esa parte hacia isquemia (log-odds; +1 ≈ las probabilidades "
                           "a favor se multiplican por 2.7) y la P(isquemia) que quedaría si esa parte fuera la de un "
                           "latido normal. Rojo = acerca a isquemia; azul = la aleja.")
            dl = ep.get("delimitacion") or {}
            if dl:
                st.caption(f"Delimitación automática del latido: QRS {dl.get('qrs_ms', '—')} ms · "
                           f"QT {dl.get('qt_ms', '—')} ms"
                           + ("" if dl.get("ok", True) else " · fuera de rango: se usaron tiempos estándar"))
            st.caption("Método: cada parte se reemplaza por la de un latido normal de referencia y se mide el "
                       "cambio de la probabilidad (validado en el notebook 07: ver Galería XAI).")
        if sentido == "sostiene_isquemia":
            st.caption(f"ℹ️ {C.AVISO_ST}")
        else:
            st.warning(C.AVISO_ST, icon="⚠️")


def explanation_block(result, key, saved_study_id=None):
    exp_key = f"{key}_explanation"
    exp = st.session_state.get(exp_key)
    with st.container(border=True):
        kicker("Interpretación asistida")
        if exp:
            st.markdown(exp["explicacion"])
            st.caption("Generada por IA generativa (Gemini)." if exp.get("source") == "llm"
                       else "Generada por reglas clínicas predefinidas.")
        else:
            st.caption("Resumen en lenguaje clínico del resultado, la confianza y la calidad de señal.")
            if st.button("Generar interpretación", key=f"{key}_explain_btn", icon=":material/psychology:"):
                with st.spinner("Redactando interpretación…"):
                    out = api(client.explain_saved, saved_study_id) if saved_study_id else api(client.explain, result)
                if out:
                    st.session_state[exp_key] = out
                    if saved_study_id:
                        refresh_patient_data()
                    st.rerun()


# =====================================================================================
# CARGA DE ECG (Nuevo ECG y Sandbox)
# =====================================================================================
def _reset_analysis(p):
    for k in [k for k in st.session_state.keys() if k.startswith(f"{p}_res")]:
        del st.session_state[k]


def signal_input(p, allow_examples=False):
    """Devuelve dict(sig, fs, names, task, meta) listo para analizar, o None."""
    source = "Subir archivo"
    examples = load_examples() if allow_examples else []
    if examples:
        st.session_state.setdefault(f"{p}_src", "Usar ejemplo")
        source = st.segmented_control("Origen de la señal", ["Usar ejemplo", "Subir archivo"], key=f"{p}_src",
                                      required=True, label_visibility="collapsed") or "Usar ejemplo"
    meta, fixed_fs = None, None
    if source == "Usar ejemplo":
        i_ex = st.selectbox("Ejemplo", list(range(len(examples))), format_func=lambda i: examples[i]["titulo"],
                            key=f"{p}_ex")
        ex = examples[i_ex]
        st.caption(ex.get("descripcion", ""))
        sig = C._as_leads(np.load(os.path.join(EX_DIR, ex["archivo"])))
        names, fixed_fs, src_name = C.default_lead_names(sig.shape[0]), float(ex["fs"]), f"ejemplo:{ex['id']}"
        meta = ex
    else:
        files = st.file_uploader(
            "ECG del paciente", type=["npy", "csv", "txt", "hea", "dat"], accept_multiple_files=True,
            key=f"{p}_files",
            help="Formatos: .npy, .csv o .txt (una columna por derivación, en mV) o WFDB (.hea + .dat). "
                 "1 derivación → arritmias (10 s a 5 min). 12 derivaciones → isquemia (≥ 10 s).")
        if not files:
            st.markdown('<div class="qm-sub">Suba el archivo exportado por el electrocardiógrafo. '
                        'El sistema reconoce la tarea por el número de derivaciones.</div>', unsafe_allow_html=True)
            return None
        src_name = "|".join(sorted(f"{f.name}:{f.size}" for f in files))
        cache = st.session_state.get(f"{p}_filecache")
        if not cache or cache["key"] != src_name:
            try:
                d = C.load_signal_files({f.name: f.getvalue() for f in files})
            except C.SignalFileError as e:
                st.error(str(e), icon="📄")
                return None
            cache = {"key": src_name, "data": d}
            st.session_state[f"{p}_filecache"] = cache
        d = cache["data"]
        sig, names, fixed_fs = d["signal"], d["names"] or C.default_lead_names(d["signal"].shape[0]), d["fs"]

    if st.session_state.get(f"{p}_srcname") != src_name:        # señal nueva: se borra el resultado anterior
        _reset_analysis(p)
        st.session_state[f"{p}_srcname"] = src_name

    n_leads = sig.shape[0]
    task = C.detect_task(n_leads)
    if task is None:
        if 2 <= n_leads <= 11:
            st.info(f"El archivo tiene {n_leads} derivaciones. Para arritmias se usa una sola: elija cuál "
                    "(se recomienda MLII / II).", icon="🔀")
            i = st.selectbox("Derivación para arritmias", list(range(n_leads)), index=C.pick_mlii(names),
                             format_func=lambda k: names[k] if k < len(names) else f"Derivación {k + 1}",
                             key=f"{p}_lead")
            sig, names, task = sig[i:i + 1], [names[i] if i < len(names) else "MLII"], "arritmia"
        else:
            st.error(f"Se recibieron {n_leads} derivaciones. Se necesita 1 (arritmias) o 12 (isquemia).")
            return None

    if C.looks_microvolts(sig):
        if st.checkbox("La señal parece estar en microvoltios (µV): convertir a mV (÷ 1000)", value=True,
                       key=f"{p}_uv"):
            sig = sig / 1000.0

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.2])
        info = C.TASK_INFO[task]
        c1.markdown(f'<div class="qm-step">Tarea detectada</div><div style="font-size:1.15rem;font-weight:800">'
                    f'{info["icon"]} {info["label"]}</div><div class="qm-sub">{info["leads"]}</div>',
                    unsafe_allow_html=True)
        if fixed_fs:
            fs = float(fixed_fs)
            c2.metric("Frecuencia de muestreo", f"{fs:g} Hz", help="Tomada del archivo.")
        else:
            fs = c2.number_input("Frecuencia de muestreo (Hz)", min_value=50.0, max_value=2000.0, step=10.0,
                                 value=float(C.suggest_fs(n_leads)), key=f"{p}_fs_{n_leads}",
                                 help="Puntos por segundo con que grabó el equipo. Sugerido: 500 Hz para 12 "
                                      "derivaciones (PTB-XL), 360 Hz para MIT-BIH. Revise el manual del equipo.")
        c3.metric("Duración", f"{C.duration_s(sig, fs):.1f} s")
        c4.metric("Derivaciones", f"{sig.shape[0]}")
    errors, notes = C.check_signal(sig, fs, task)
    for e in errors:
        st.error(e, icon="⛔")
    for n in notes:
        st.caption(f"ℹ️ {n}")
    stale = st.session_state.get(f"{p}_res_sig") != _signature(dict(sig=sig, fs=fs, task=task))
    if not errors and (not st.session_state.get(f"{p}_res") or stale):
        st.plotly_chart(U.fig_signal_preview(sig, fs, names, seconds=10 if task == "isquemia" else None),
                        config=U.PLOT_CONFIG, key=f"{p}_preview")
    if errors:
        return None
    return dict(sig=sig, fs=fs, names=names, task=task, meta=meta)


def _signature(data):
    """Identifica la señal tal como se enviaría (frecuencia, tarea, forma, amplitud)."""
    return (float(data["fs"]), data["task"], tuple(data["sig"].shape), round(float(np.ptp(data["sig"])), 4))


def current_result(p, data):
    """Resultado vigente; si el médico cambió la frecuencia, la derivación o las unidades, se descarta."""
    res = st.session_state.get(f"{p}_res")
    if res and st.session_state.get(f"{p}_res_sig") != _signature(data):
        _reset_analysis(p)
        return None
    return res


def analyze_button(p, data):
    if st.button("Analizar ECG", type="primary", icon=":material/monitor_heart:", key=f"{p}_go", width="stretch"):
        with st.spinner("Analizando… (si el servidor estaba inactivo puede tardar cerca de un minuto)"):
            res = api(client.predict, data["sig"], data["task"], data["fs"])
        if res:
            _reset_analysis(p)
            st.session_state[f"{p}_res"] = res
            st.session_state[f"{p}_res_sig"] = _signature(data)
            st.rerun()


# =====================================================================================
# MODO CLÍNICO
# =====================================================================================
def patient_header(patient, n_studies):
    initials = "".join(w[0] for w in str(patient.get("full_name", "?")).split()[:2]).upper()
    age = C.age_from_birth(patient.get("birth_date"))
    sex = {"M": "Masculino", "F": "Femenino"}.get(patient.get("gender"), patient.get("gender") or "")
    meta = " · ".join(x for x in [f"DNI {patient.get('dni')}", f"{age} años" if age is not None else "", sex,
                                  f"{n_studies} estudio(s)"] if x)
    st.markdown(f"""<div class="qm-patient"><div class="qm-avatar">{esc(initials)}</div>
      <div><div class="name">{esc(patient.get('full_name'))}</div><div class="meta">{esc(meta)}</div></div></div>""",
                unsafe_allow_html=True)


def patient_search():
    with st.form("search", border=False):
        c1, c2 = st.columns([4, 1])
        dni = c1.text_input("Buscar paciente por DNI", placeholder="DNI del paciente", label_visibility="collapsed")
        go = c2.form_submit_button("Buscar", type="primary", width="stretch", icon=":material/search:")
    if go and dni.strip():
        with st.spinner("Buscando…"):
            p = api(client.search_patient, dni.strip())
        st.session_state.current_patient = p
        st.session_state.dni_not_found = None if p else dni.strip()
        if p:
            st.rerun()
    nf = st.session_state.get("dni_not_found")
    if nf and not st.session_state.current_patient:
        st.warning(f"No existe un paciente con DNI {nf}. Puede registrarlo:")
        with st.form("new_patient"):
            c1, c2 = st.columns(2)
            r_dni = c1.text_input("DNI", value=nf)
            r_nm = c2.text_input("Nombre completo")
            c3, c4 = st.columns(2)
            r_bt = c3.date_input("Fecha de nacimiento", value=None, min_value=date(1900, 1, 1),
                                 max_value=date.today(), format="DD/MM/YYYY")
            r_gn = c4.selectbox("Sexo", ["F", "M", "Otro"], index=None, placeholder="Seleccione",
                                format_func=lambda g: {"F": "Femenino", "M": "Masculino"}.get(g, g))
            ok = st.form_submit_button("Registrar paciente", type="primary")
        if ok:
            if not (r_dni.strip() and r_nm.strip()):
                st.warning("Complete DNI y nombre.")
            else:
                p = api(client.create_patient, r_dni.strip(), r_nm.strip(),
                        r_bt.isoformat() if r_bt else None, r_gn)
                if p:
                    st.session_state.current_patient, st.session_state.dni_not_found = p, None
                    st.toast(f"Paciente {p['full_name']} registrado", icon="✅")
                    st.rerun()


def section_resumen(patient):
    token = client.token
    with st.spinner("Cargando estudios…"):
        studies = api(cached_studies, patient["id"], token, client) or []
    valid = [s for s in studies if s.get("medical_validation") != "Anulado"]
    cur = [s for s in valid if C.is_current(s.get("ai_prediction"))]
    legacy = len(valid) - len(cur)
    if not cur:
        st.info("Este paciente aún no tiene estudios con el modelo actual. Use **Nuevo ECG** para registrar uno.",
                icon="📭")
        if legacy:
            st.caption(f"{legacy} estudio(s) del modelo anterior se ven en el Historial.")
        return
    last = cur[0]
    pend = sum(1 for s in cur if (s.get("medical_validation") or "Pendiente") == "Pendiente")
    k1, k2, k3, k4 = st.columns(4)
    with k1, st.container(border=True):
        st.metric("Estudios", len(cur))
    with k2, st.container(border=True):
        st.metric("Último resultado", C.class_label(last.get("ai_prediction")))
    with k3, st.container(border=True):
        st.metric("Fecha del último", C.fmt_dt(last.get("study_date"), with_time=False))
    with k4, st.container(border=True):
        st.metric("Por validar", pend, help="Estudios con validación médica pendiente.")

    a, b = st.columns([1.7, 1])
    with a, st.container(border=True):
        kicker("Línea de tiempo de resultados")
        rows = [dict(fecha=C.parse_dt(s.get("study_date")), pred=s.get("ai_prediction"),
                     conf=s.get("ai_confidence"), sqi=s.get("sqi_score")) for s in cur]
        st.plotly_chart(U.fig_timeline(rows), config=U.PLOT_CONFIG, key="res_timeline")
    with b, st.container(border=True):
        kicker("Distribución")
        counts = {}
        for s in cur:
            k = C.norm_pred(s.get("ai_prediction"))
            counts[k] = counts.get(k, 0) + 1
        st.plotly_chart(U.fig_donut(counts, "estudios"), config=U.PLOT_CONFIG, key="res_donut")

    with st.container(border=True):
        kicker("Frecuencia cardíaca estimada · últimos 8 estudios")
        items = tuple((s["id"], s.get("study_date"), s.get("ai_prediction")) for s in cur
                      if C.norm_pred(s.get("ai_prediction")) != "NO_APTA")[:8]
        if not items:
            st.caption("Sin estudios con señal apta.")
        else:
            with st.spinner("Calculando…"):
                pts = cached_hr_points(items, token, client)
            if len(pts) >= 1:
                st.plotly_chart(U.fig_hr_trend(pts), config=U.PLOT_CONFIG, key="res_hr")
                st.caption("Franja verde: 60–100 lpm. Rombo rojo: ritmo irregular. Estimación referencial.")
            else:
                st.caption("No fue posible estimar la frecuencia en las señales guardadas.")
    if legacy:
        st.caption(f"No se incluyen {legacy} estudio(s) del modelo anterior (ver Historial).")


def _study_rows(studies):
    out = []
    for s in studies:
        task = C.task_of(s)
        cur = C.is_current(s.get("ai_prediction"))
        val = s.get("medical_validation") or "Pendiente"
        conf = s.get("ai_confidence")
        out.append({"Fecha": C.fmt_dt(s.get("study_date")),
                    "Análisis": C.TASK_INFO.get(task, {}).get("label", "—") if cur else "Modelo anterior",
                    "Resultado": C.class_label(s.get("ai_prediction")),
                    "Confianza": "—" if (C.norm_pred(s.get("ai_prediction")) == "NO_APTA" or conf is None)
                    else f"{conf:.0%}",
                    "Calidad": C.sqi_label(s.get("sqi_score")),
                    "Validación": f"{C.VALIDATION_ICON.get(val, '⚪')} {val}"})
    return pd.DataFrame(out)


def section_historial(patient):
    token = client.token
    studies = api(cached_studies, patient["id"], token, client) or []
    if not studies:
        st.info("Sin estudios registrados.", icon="📭")
        return
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.2, 1.4, 1.2, 1])
        an_opts = ["Isquemia", "Arritmias", "Modelo anterior"]
        f_an = f1.multiselect("Análisis", an_opts, default=["Isquemia", "Arritmias"], key="h_an")
        res_opts = sorted({C.class_label(s.get("ai_prediction")) for s in studies})
        f_res = f2.multiselect("Resultado", res_opts, placeholder="Todos", key="h_res")
        val_opts = C.VALIDATIONS + ["Anulado"]
        f_val = f3.multiselect("Validación", val_opts, placeholder="Todas (sin anulados)", key="h_val")
        f_days = f4.selectbox("Periodo", ["Todo", "Últimos 30 días", "Últimos 90 días", "Último año"], key="h_days")
    now = pd.Timestamp.now(tz=C.TZ)
    limit = {"Últimos 30 días": 30, "Últimos 90 días": 90, "Último año": 365}.get(f_days)
    sel = []
    for s in studies:
        cur = C.is_current(s.get("ai_prediction"))
        an = (C.TASK_INFO.get(C.task_of(s), {}).get("label") if cur else "Modelo anterior")
        val = s.get("medical_validation") or "Pendiente"
        if f_an and an not in f_an:
            continue
        if f_res and C.class_label(s.get("ai_prediction")) not in f_res:
            continue
        if f_val and val not in f_val:
            continue
        if not f_val and val == "Anulado":
            continue
        d = C.parse_dt(s.get("study_date"))
        if limit and d is not None and (now - pd.Timestamp(d)).days > limit:
            continue
        sel.append(s)
    if not sel:
        st.info("Ningún estudio coincide con los filtros.")
        return
    st.caption(f"{len(sel)} estudio(s). Seleccione una fila para ver el detalle.")
    ev = st.dataframe(_study_rows(sel), hide_index=True, on_select="rerun", selection_mode="single-row",
                      key="h_table", width="stretch", height=min(420, 38 + 35 * len(sel)))
    rows = list(getattr(getattr(ev, "selection", None), "rows", []) or [])
    if not rows or rows[0] >= len(sel):
        return
    study_detail(patient, sel[rows[0]])


def study_detail(patient, s):
    sid = s["id"]
    pred = s.get("ai_prediction")
    cur = C.is_current(pred)
    task = C.task_of(s)
    st.divider()
    st.markdown(f"#### {C.class_label(pred)} · {C.fmt_dt(s.get('study_date'))}")
    if not cur:
        st.caption("Estudio del modelo anterior: se muestra tal como se guardó; sus clases ya no se usan.")
    pseudo = dict(prediction=pred, confidence=s.get("ai_confidence") or 0, sqi=s.get("sqi_score"), task=task,
                  sqi_detail=None)
    if cur:
        result_banner(pseudo)
    sig = None
    if s.get("signal_file_path"):
        with st.spinner("Cargando señal…"):
            sig = api(cached_signal, sid, client.token, client)
    sal = s.get("saliency_data")
    if isinstance(sal, str):
        try:
            sal = json.loads(sal)
        except Exception:
            sal = None
    if C.norm_pred(pred) == "NO_APTA" or (sal is not None and not np.any(np.asarray(sal, dtype=float))):
        sal = None
    if sig is not None:
        sig = np.asarray(sig, dtype=np.float64)
        if sig.ndim == 2 and sig.shape[0] == 12:
            ep = C.partes_of(s.get("xai_partes")) if C.norm_pred(pred) != "NO_APTA" else None
            st.plotly_chart(U.fig_ecg12(sig, C.FS_MODEL, sal, partes=ep), config=U.PLOT_CONFIG, key=f"h_{sid}_ecg")
            st.caption(ecg12_caption(sal is not None, ep, saved=True))
            if ep:
                partes_block(ep, f"h_{sid}")
        else:
            rhythm_viewer(f"h_{sid}", sig.reshape(-1), C.FS_MODEL, sal, None)
            st.caption("Señal guardada a 250 Hz. El conteo de latidos de este estudio está en sus notas.")
    elif s.get("signal_file_path"):
        st.caption("No se pudo cargar la señal guardada.")

    a, b = st.columns([1.3, 1])
    with a:
        if s.get("llm_explanation"):
            with st.container(border=True):
                kicker("Interpretación asistida")
                st.markdown(s["llm_explanation"])
        else:
            explanation_block(pseudo, f"h_{sid}", saved_study_id=sid)
    with b:
        with st.container(border=True):
            kicker("Validación médica")
            val = s.get("medical_validation") or "Pendiente"
            if val == "Anulado":
                st.markdown(f"⚫ **Anulado** — {esc(s.get('void_reason') or '')}")
            else:
                with st.form(f"val_{sid}"):
                    nv = st.radio("Estado", C.VALIDATIONS, horizontal=True,
                                  index=C.VALIDATIONS.index(val) if val in C.VALIDATIONS else 0)
                    nn = st.text_area("Notas clínicas", value=s.get("medical_notes") or "", height=110)
                    ok = st.form_submit_button("Guardar cambios", type="primary")
                if ok and api(client.update_validation, sid, nv, nn) is not None:
                    refresh_patient_data()
                    st.toast("Validación guardada", icon="✅")
                    st.rerun()
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Preparar PDF", icon=":material/picture_as_pdf:", key=f"pdf_{sid}", width="stretch"):
                with st.spinner("Generando reporte…"):
                    try:
                        from report_pdf import build_report
                        hr = (C.hr_from_signal(C.rhythm_lead(sig), C.FS_MODEL)
                              if sig is not None and C.norm_pred(pred) != "NO_APTA" else None)
                        st.session_state[f"pdf_bytes_{sid}"] = build_report(patient, s, sig, hr)
                    except Exception as e:
                        st.error(f"No se pudo generar el PDF: {e}")
            if st.session_state.get(f"pdf_bytes_{sid}"):
                st.download_button("Descargar PDF", st.session_state[f"pdf_bytes_{sid}"], icon=":material/download:",
                                   file_name=f"ECG_{patient.get('dni')}_{sid[:8]}.pdf", mime="application/pdf",
                                   key=f"dl_{sid}", width="stretch")
        with c2:
            if (s.get("medical_validation") or "") != "Anulado":
                with st.popover("Anular estudio", icon=":material/delete:", width="stretch"):
                    st.caption("El estudio no se borra: queda marcado como anulado.")
                    motivo = st.selectbox("Motivo", ["Paciente equivocado", "Archivo incorrecto", "Error de carga",
                                                     "Otro"], key=f"mot_{sid}")
                    det = st.text_input("Detalle (opcional)", key=f"det_{sid}")
                    if st.button("Confirmar anulación", type="primary", key=f"void_{sid}"):
                        if api(client.void_study, sid, f"{motivo}: {det}" if det else motivo) is not None:
                            refresh_patient_data()
                            st.toast("Estudio anulado", icon="⚫")
                            st.rerun()


def section_nuevo(patient):
    p = "ne"
    st.markdown('<div class="qm-step">Paso 1 · Cargar el ECG</div>', unsafe_allow_html=True)
    data = signal_input(p)
    if not data:
        return
    res = current_result(p, data)
    if not res:
        analyze_button(p, data)
        return
    st.markdown('<div class="qm-step">Paso 2 · Revisar el resultado</div>', unsafe_allow_html=True)
    thr = (backend_health(BACKEND_URL) or {}).get("models", {}).get("isquemia_umbral", 0.56)
    render_result(res, data["sig"], data["fs"], data["names"], f"{p}_res_view", threshold=thr)
    explanation_block(res, f"{p}_res")

    st.markdown('<div class="qm-step" style="margin-top:1rem">Paso 3 · Validar y guardar en la historia</div>',
                unsafe_allow_html=True)
    with st.form(f"{p}_save"):
        c1, c2 = st.columns([1, 2])
        val = c1.radio("Validación médica", C.VALIDATIONS, index=0)
        notes = c2.text_area("Notas clínicas", value=C.auto_note(res), height=110,
                             help="El conteo de latidos se agrega automáticamente para que quede en el historial.")
        ok = st.form_submit_button("Guardar en la historia del paciente", type="primary", icon=":material/save:")
    if ok:
        with st.spinner("Guardando… el servidor registra la señal y su análisis."):
            saved = api(client.save_analyzed_study, patient["id"], data["sig"], data["task"], data["fs"], val, notes)
        if saved:
            if st.session_state.get(f"{p}_res_explanation"):
                api(client.explain_saved, saved["study_id"])
            refresh_patient_data()
            _reset_analysis(p)
            for k in [k for k in st.session_state.keys() if k.startswith(f"{p}_")]:
                del st.session_state[k]
            st.session_state["_goto_section"] = "Historial"
            st.toast("Estudio guardado en la historia del paciente", icon="✅")
            st.rerun()


def show_clinical():
    st.markdown("### Pacientes")
    patient = st.session_state.current_patient
    if not patient:
        patient_search()
        return
    studies = api(cached_studies, patient["id"], client.token, client) or []
    h1, h2 = st.columns([5, 1])
    with h1:
        patient_header(patient, len([s for s in studies if s.get("medical_validation") != "Anulado"]))
    with h2:
        st.write("")
        if st.button("Cambiar paciente", icon=":material/arrow_back:", width="stretch"):
            for k in [k for k in st.session_state.keys() if k.startswith(("ne_", "h_", "pdf_bytes_"))]:
                del st.session_state[k]
            st.session_state.current_patient, st.session_state.dni_not_found = None, None
            st.session_state.pt_section = "Resumen"
            st.rerun()
    if st.session_state.get("_goto_section"):
        st.session_state.pt_section = st.session_state.pop("_goto_section")
    sec = st.segmented_control("Sección", ["Resumen", "Historial", "Nuevo ECG"], key="pt_section",
                               required=True, label_visibility="collapsed") or "Resumen"
    st.write("")
    if sec == "Resumen":
        section_resumen(patient)
    elif sec == "Historial":
        section_historial(patient)
    else:
        section_nuevo(patient)


# =====================================================================================
# ENTORNO DE PRUEBAS
# =====================================================================================
def lab_sandbox():
    st.markdown('<div class="qm-note">🧪 <b>Sandbox:</b> analice cualquier ECG sin paciente. '
                '<b>No se guarda nada</b> en la base de datos.</div>', unsafe_allow_html=True)
    st.write("")
    p = "sb"
    data = signal_input(p, allow_examples=True)
    if not data:
        return
    res = current_result(p, data)
    if not res:
        analyze_button(p, data)
        return
    ref = None
    if data.get("meta"):
        m = data["meta"]
        ref = f"Origen: {m.get('origen', '—')}. Referencia (anotación de cardiólogos): {m.get('referencia', '—')}. " \
              "No representa el desempeño global del modelo (ver Acerca del modelo)."
    thr = (backend_health(BACKEND_URL) or {}).get("models", {}).get("isquemia_umbral", 0.56)
    render_result(res, data["sig"], data["fs"], data["names"], f"{p}_res_view", reference=ref, threshold=thr)
    explanation_block(res, f"{p}_res")
    if st.button("Analizar otra señal", icon=":material/refresh:"):
        _reset_analysis(p)
        st.rerun()


def lab_about():
    info = load_model_info()
    h = backend_health(BACKEND_URL)
    live = (h or {}).get("models", {})
    st.markdown(f"**Versión de modelos:** `{live.get('version') or info.get('version', '—')}`"
                + (" · confirmada por el servidor" if live else " · servidor no disponible ahora"))
    for m in info.get("modelos", []):
        with st.container(border=True):
            st.markdown(f"#### {m['nombre']}")
            c1, c2 = st.columns([1.2, 1])
            with c1:
                st.markdown(f"**Función:** {m.get('funcion', '')}")
                st.markdown(f"**Arquitectura:** {m.get('arquitectura', '')}")
                st.markdown(f"**Entrada:** {m.get('entrada', '')}")
                st.markdown(f"**Salida:** {m.get('salida', '')}")
                if m.get("regla"):
                    st.markdown(f"**Regla de decisión:** {m['regla']}")
            with c2:
                st.metric("Parámetros", m.get("parametros_texto", f"{m.get('parametros', 0):,}"))
            for tabla in m.get("metricas", []):
                kicker(tabla["titulo"])
                st.dataframe(pd.DataFrame(tabla["filas"]), hide_index=True, width="stretch")
                if tabla.get("nota"):
                    st.caption(tabla["nota"])
    xai = info.get("xai")
    if xai:
        with st.container(border=True):
            st.markdown("#### Explicabilidad (XAI)")
            for m in xai.get("metodos", []):
                st.markdown(f"- **{m.get('tarea', '')} · {m.get('metodo', '')}:** {m.get('como', '')}")
            if xai.get("validacion"):
                kicker("Validación de las explicaciones (notebook 07)")
                st.dataframe(pd.DataFrame(xai["validacion"]), hide_index=True, width="stretch")
            if xai.get("nota"):
                st.caption(xai["nota"])
    with st.container(border=True):
        st.markdown("#### Alcance y limitaciones")
        for item in info.get("limitaciones", []):
            st.markdown(f"- {item}")
    st.caption(DISCLAIMER)


def lab_guide():
    st.markdown("""
#### Cómo leer los resultados

**1. El resultado principal**
- **Isquemia:** *Normal* o *Isquemia*. Se analiza con las 12 derivaciones (primeros 10 s).
- **Arritmias:** se clasifica **cada latido** como N (normal), S (supraventricular), V (ventricular) o F (fusión).
  El resultado principal es la clase anormal (S o V) más frecuente; si no hay, es N.

**2. Confianza**
Indica qué tan seguro está el modelo **en este caso**. No es la exactitud del modelo.
Alta (≥ 85 %), moderada (65–85 %), baja (< 65 %): con confianza baja, revise el trazado con más cuidado.

**3. Calidad de señal (SQI)**
Un segundo modelo revisa si la señal sirve: *Buena*, *Intermedia* o *Mala*.
- Si la calidad es mala, el sistema **no da diagnóstico** y muestra **“Señal no apta: repetir la toma”**.
- En arritmias, los tramos de mala calidad se excluyen y se indica cuántos latidos se descartaron.

**4. Explicación por partes (isquemia)**
El sistema reemplaza, una por una, 16 partes del ECG (4 grupos de derivaciones — inferior, lateral, anterior y aVR —
× onda P, QRS, ST y onda T) por la misma parte de un latido normal y mide cuánto cambia la probabilidad de isquemia.
- **Resultado Isquemia:** muestra qué parte **sostiene** el resultado y qué P(isquemia) quedaría si esa parte fuera
  normal (si baja del umbral, el resultado cambiaría). En el trazado, esas partes aparecen **sombreadas**.
- **Resultado Normal cerca del umbral** (P ≥ 0.25): muestra qué parte **acerca** el ECG a isquemia: revísela.
- **Normal claro:** ninguna parte acerca el ECG a isquemia.

Es la explicación más fiel del sistema (notebook 07: Shapley y ablación). Indica en qué se basó el modelo,
no dónde está la lesión.

**5. Mapa de saliencia (franja de colores)**
Ubica en el tiempo **dónde miró el modelo**: rojo = más influencia. Es menos fiel que la explicación por partes y tiende
a resaltar el QRS. En arritmias se calcula con el promedio de los 3 modelos (más estable).

**Limitación importante:** el modelo de isquemia reconoce sobre todo la **onda T** y las **ondas Q** (infarto establecido
o alteración ST-T) y es **poco sensible a la elevación aguda del ST**. Un resultado Normal **no descarta** un infarto
agudo con elevación del ST: ante dolor torácico, revise el ST usted mismo.

**6. Clase F (fusión)**
Es la clase menos fiable del modelo. Por eso **nunca define el resultado principal** y aparece como advertencia:
confirme visualmente esos latidos.

**7. Frecuencia cardíaca**
Estimación referencial a partir de los latidos detectados. No reemplaza la medición del equipo.

**8. Interpretación asistida**
Texto en lenguaje clínico generado por IA (o por reglas si la IA no está disponible), que usa la explicación por
partes. Es un borrador de apoyo: la decisión final es siempre del médico.
""")
    st.caption(DISCLAIMER)


def lab_gallery():
    imgs = sorted(glob.glob(os.path.join(XAI_DIR, "*.png")))
    if not imgs:
        st.info("La galería se actualizará con las figuras XAI de los modelos finales (notebook 07). "
                "Las figuras del modelo anterior se retiraron porque ya no corresponden.", icon="🖼️")
        return
    dpath = os.path.join(ASSETS_DIR, "xai_descriptions.json")
    desc = json.load(open(dpath, encoding="utf-8")) if os.path.exists(dpath) else {}
    desc = {k: (v if isinstance(v, dict) else {"descripcion": str(v)}) for k, v in desc.items()}
    imgs.sort(key=lambda p: (desc.get(os.path.basename(p), {}).get("orden", 999), os.path.basename(p)))
    secciones = list(dict.fromkeys(desc.get(os.path.basename(p), {}).get("seccion", "Otras") for p in imgs))
    if len(secciones) > 1:
        sec = st.segmented_control("Tema", secciones, key="gal_sec", required=True,
                                   label_visibility="collapsed") or secciones[0]
        imgs = [p for p in imgs if desc.get(os.path.basename(p), {}).get("seccion", "Otras") == sec]
    st.caption("Figuras del notebook 07 (validación de las explicaciones). Muestran en qué se basa el modelo; "
               "no sustituyen la lectura del trazado.")
    cols = st.columns(2)
    for i, img in enumerate(imgs):
        name = os.path.basename(img)
        d = desc.get(name) or {}
        with cols[i % 2], st.container(border=True):
            st.markdown(f"**{d.get('titulo') or name.replace('.png', '').replace('_', ' ').capitalize()}**")
            st.image(img, width="stretch")
            st.caption(d.get("descripcion", ""))


def show_lab():
    st.markdown("### Entorno de pruebas")
    sec = st.segmented_control("Sección", ["Sandbox", "Acerca del modelo", "Cómo leer los resultados", "Galería XAI"],
                               key="lab_section", required=True, label_visibility="collapsed") or "Sandbox"
    st.write("")
    {"Sandbox": lab_sandbox, "Acerca del modelo": lab_about,
     "Cómo leer los resultados": lab_guide, "Galería XAI": lab_gallery}[sec]()


# =====================================================================================
# ROUTER
# =====================================================================================
if not st.session_state.logged_in:
    show_login()
else:
    doctor = st.session_state.doctor or {}
    with st.sidebar:
        st.markdown('<div class="qm-brand">🫀 Q-MTL-XAI <span>Clínico</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="qm-sub">Dr(a). {esc(doctor.get("full_name", ""))}</div>', unsafe_allow_html=True)
        st.write("")
        st.radio("Navegación", ["Pacientes", "Entorno de pruebas"], key="nav_mode", label_visibility="collapsed",
                 format_func=lambda m: {"Pacientes": "🩺  Pacientes", "Entorno de pruebas": "🧪  Entorno de pruebas"}[m])
        st.divider()
        pill, _ = backend_pill()
        st.markdown(pill, unsafe_allow_html=True)
        st.write("")
        if st.button("Cerrar sesión", icon=":material/logout:", width="stretch"):
            expire_session("Sesión cerrada.")
        st.divider()
        st.markdown(f'<div class="qm-disclaimer">{DISCLAIMER}<br><br>Q-MTL-XAI {APP_VERSION} · modelos '
                    f'{C.MODEL_VERSION}</div>', unsafe_allow_html=True)
    if st.session_state.nav_mode == "Pacientes":
        show_clinical()
    else:
        show_lab()
