
"""Lógica clínica del dashboard, sin Streamlit: clases, lectura de archivos, validación,
frecuencia cardíaca y utilidades de visualización. Todo aquí se puede probar con numpy."""
import io
import os
import tempfile
from datetime import datetime, date, timezone

import numpy as np

try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("America/Lima")
except Exception:                                   # pragma: no cover
    TZ = timezone.utc

MODEL_VERSION = "final_2026-12"
FS_MODEL = 250                                      # frecuencia interna de los modelos y de las señales guardadas

# ---------------------------------------------------------------- clases
CLASS_INFO = {
    "NORM":    dict(label="Normal",                    short="NORM", color="#2E7D32", bg="#E8F5E9",
                    desc="Sin hallazgos isquémicos en el trazado analizado."),
    "ISQ":     dict(label="Isquemia",                  short="ISQ",  color="#C62828", bg="#FFEBEE",
                    desc="Patrón compatible con isquemia (infarto o cambios ST-T)."),
    "N":       dict(label="Normal (N)",                short="N",    color="#2E7D32", bg="#E8F5E9",
                    desc="Latidos de origen sinusal o equivalentes."),
    "S":       dict(label="Supraventricular (S)",      short="S",    color="#6A1B9A", bg="#F3E5F5",
                    desc="Latidos prematuros de origen supraventricular."),
    "V":       dict(label="Ventricular (V)",           short="V",    color="#D84315", bg="#FBE9E7",
                    desc="Latidos prematuros de origen ventricular."),
    "F":       dict(label="Fusión (F)",                short="F",    color="#B7791F", bg="#FFF8E1",
                    desc="Latidos de fusión. Clase de baja fiabilidad en este modelo."),
    "NO_APTA": dict(label="Señal no apta",             short="—",    color="#546E7A", bg="#ECEFF1",
                    desc="La calidad de la señal no permite un resultado confiable: repetir la toma."),
}
ARR_CLASSES = ["N", "S", "V", "F"]
ISQ_CLASSES = ["NORM", "ISQ"]
LEGACY_COLOR, LEGACY_BG = "#90A4AE", "#F5F7F8"

SQI_INFO = {
    "Good": dict(label="Buena",      color="#2E7D32", desc="Señal limpia."),
    "Fair": dict(label="Intermedia", color="#B7791F", desc="Algún artefacto: revisar el trazado."),
    "Poor": dict(label="Mala",       color="#C62828", desc="Calidad insuficiente."),
}

TASK_INFO = {
    "isquemia": dict(label="Isquemia", leads="12 derivaciones", icon="🫀"),
    "arritmia": dict(label="Arritmias", leads="1 derivación (MLII)", icon="💓"),
}

LEADS_12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
VALIDATIONS = ["Pendiente", "Confirmado", "Dudoso", "Descartado"]
VALIDATION_ICON = {"Pendiente": "🔵", "Confirmado": "🟢", "Dudoso": "🟡", "Descartado": "🔴", "Anulado": "⚫"}

ISQ_MIN_S = 10
ARR_MIN_S, ARR_MAX_S = 10, 300


def norm_pred(pred):
    return str(pred or "").strip().upper()


def is_current(pred):
    """True si la predicción pertenece al modelo final (los estudios viejos usan otras clases)."""
    return norm_pred(pred) in CLASS_INFO


def class_label(pred):
    p = norm_pred(pred)
    return CLASS_INFO[p]["label"] if p in CLASS_INFO else f"{pred} (modelo anterior)"


def class_color(pred):
    p = norm_pred(pred)
    return CLASS_INFO[p]["color"] if p in CLASS_INFO else LEGACY_COLOR


def class_bg(pred):
    p = norm_pred(pred)
    return CLASS_INFO[p]["bg"] if p in CLASS_INFO else LEGACY_BG


def task_of(study):
    """Tarea de un estudio guardado (usa la columna 'task' o la deduce de la clase)."""
    t = str(study.get("task") or "").lower()
    if t in TASK_INFO:
        return t
    p = norm_pred(study.get("ai_prediction"))
    if p in ISQ_CLASSES:
        return "isquemia"
    if p in ARR_CLASSES:
        return "arritmia"
    return None


def sqi_label(sqi):
    return SQI_INFO.get(sqi, {}).get("label", sqi or "—")


def confidence_band(conf):
    if conf is None:
        return "—"
    return "alta" if conf >= 0.85 else "moderada" if conf >= 0.65 else "baja"


# ---------------------------------------------------------------- fechas
def parse_dt(s):
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.astimezone(TZ)
    except Exception:
        return None


def fmt_dt(s, with_time=True):
    d = parse_dt(s)
    if d is None:
        return str(s or "—")[:16]
    return d.strftime("%d/%m/%Y %H:%M" if with_time else "%d/%m/%Y")


def age_from_birth(birth):
    try:
        b = date.fromisoformat(str(birth)[:10])
    except Exception:
        return None
    t = date.today()
    return t.year - b.year - ((t.month, t.day) < (b.month, b.day))


# ---------------------------------------------------------------- lectura de archivos
class SignalFileError(ValueError):
    pass


def _as_leads(arr):
    """Lleva cualquier arreglo a forma (derivaciones, muestras)."""
    a = np.asarray(arr, dtype=np.float64)
    a = np.squeeze(a)
    if a.ndim == 1:
        return a[None, :]
    if a.ndim != 2:
        raise SignalFileError(f"Se esperaba una señal de 1 o 2 dimensiones; el archivo tiene forma {a.shape}.")
    r, c = a.shape
    if r > c:                                         # (muestras, derivaciones)
        a = a.T
    return a


def _read_text(raw):
    txt = raw.decode("utf-8", errors="ignore")
    lines = [l for l in txt.splitlines() if l.strip()]
    if not lines:
        raise SignalFileError("El archivo de texto está vacío.")
    sep = ";" if lines[0].count(";") > lines[0].count(",") else ","
    rows, header = [], None
    for i, l in enumerate(lines):
        parts = [p.strip() for p in (l.split(sep) if sep in l else l.split())]
        try:
            rows.append([float(p) for p in parts if p != ""])
        except ValueError:
            if i == 0:
                header = parts                         # primera fila con nombres de derivaciones
                continue
            raise SignalFileError(f"Línea {i + 1} con valores no numéricos.")
    width = {len(r) for r in rows}
    if len(width) != 1:
        raise SignalFileError("Las filas del archivo no tienen el mismo número de columnas.")
    return np.asarray(rows, dtype=np.float64), header


def _read_wfdb(files):
    """files: dict nombre -> bytes con un .hea y su .dat. Devuelve (señal, fs, nombres)."""
    try:
        import wfdb
    except Exception:
        raise SignalFileError("Para leer archivos WFDB (.hea + .dat) falta el paquete 'wfdb'.")
    heads = [n for n in files if n.lower().endswith(".hea")]
    if len(heads) != 1:
        raise SignalFileError("Suba un solo archivo .hea junto con su archivo .dat.")
    rec_name = os.path.splitext(heads[0])[0]
    with tempfile.TemporaryDirectory() as d:
        for n, b in files.items():
            with open(os.path.join(d, os.path.basename(n)), "wb") as fh:
                fh.write(b)
        try:
            rec = wfdb.rdrecord(os.path.join(d, os.path.basename(rec_name)))
        except Exception as e:
            raise SignalFileError(f"No se pudo leer el registro WFDB: {e}")
    if rec.p_signal is None:
        raise SignalFileError("El registro WFDB no trae la señal en unidades físicas.")
    units = [str(u).lower() for u in (rec.units or [])]
    sig = rec.p_signal.T.astype(np.float64)
    for i, u in enumerate(units):
        if u in ("uv", "µv", "microvolt"):
            sig[i] = sig[i] / 1000.0
    return sig, float(rec.fs), list(rec.sig_name or [])


def load_signal_files(files):
    """files: dict nombre -> bytes. Devuelve dict(signal (L, n), fs o None, names, source)."""
    if not files:
        raise SignalFileError("No se recibió ningún archivo.")
    names = list(files)
    exts = {os.path.splitext(n)[1].lower() for n in names}
    if ".hea" in exts:
        sig, fs, leads = _read_wfdb(files)
        return dict(signal=sig, fs=fs, names=leads, source="WFDB")
    if len(names) > 1:
        raise SignalFileError("Suba un solo archivo (.npy, .csv o .txt), o un par .hea + .dat.")
    n, raw = names[0], files[names[0]]
    ext = os.path.splitext(n)[1].lower()
    if ext == ".npy":
        try:
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
        except Exception as e:
            raise SignalFileError(f"No se pudo leer el .npy: {e}")
        sig, header = _as_leads(arr), None
    elif ext in (".csv", ".txt"):
        arr, header = _read_text(raw)
        sig = _as_leads(arr)
    elif ext == ".dat":
        raise SignalFileError("Un archivo .dat necesita su archivo .hea: súbalos juntos.")
    else:
        raise SignalFileError(f"Formato '{ext}' no admitido. Use .npy, .csv, .txt o WFDB (.hea + .dat).")
    leads = header if header and len(header) == sig.shape[0] else []
    return dict(signal=sig, fs=None, names=leads, source=ext[1:].upper())


def default_lead_names(n):
    if n == 12:
        return list(LEADS_12)
    if n == 1:
        return ["MLII"]
    return [f"Derivación {i + 1}" for i in range(n)]


def pick_mlii(names):
    for i, n in enumerate(names or []):
        if str(n).upper().replace(" ", "") in ("MLII", "II", "ML2"):
            return i
    return 0


def detect_task(n_leads):
    if n_leads == 1:
        return "arritmia"
    if n_leads == 12:
        return "isquemia"
    return None


def suggest_fs(n_leads):
    return 500 if n_leads == 12 else 360


def looks_microvolts(sig):
    a = np.asarray(sig)
    a = a[np.isfinite(a)]
    return a.size > 0 and float(np.percentile(np.abs(a), 99.5)) > 20.0


def check_signal(sig, fs, task):
    """Validación previa al envío. Devuelve (errores, avisos) en lenguaje clínico."""
    errors, notes = [], []
    sig = np.asarray(sig, dtype=np.float64)
    if not fs or fs <= 0:
        return ["Indique la frecuencia de muestreo."], notes
    if not np.isfinite(sig).all():
        errors.append("La señal tiene valores vacíos o no numéricos (NaN).")
        return errors, notes
    dur = sig.shape[-1] / fs
    if task == "isquemia":
        if dur < ISQ_MIN_S - 0.05:
            errors.append(f"Isquemia necesita al menos {ISQ_MIN_S} s de señal; el archivo dura {dur:.1f} s.")
        elif dur > ISQ_MIN_S + 0.5:
            notes.append(f"Se analizan los primeros {ISQ_MIN_S} s de los {dur:.0f} s del archivo.")
    elif task == "arritmia":
        if dur < ARR_MIN_S - 0.05:
            errors.append(f"Arritmias necesita al menos {ARR_MIN_S} s (recomendado 1 a 5 min); "
                          f"el archivo dura {dur:.1f} s.")
        elif dur > ARR_MAX_S:
            notes.append(f"Se analizan los primeros {ARR_MAX_S // 60} min de los {dur / 60:.1f} min del archivo.")
    rng = float(np.ptp(sig)) if sig.size else 0.0
    if rng < 0.05:
        errors.append("La señal es plana o casi plana: revise la conexión de los electrodos.")
    elif float(sig.min()) >= -0.01 and float(sig.max()) <= 1.01:
        errors.append("La señal parece normalizada a [0, 1]. Se necesita la señal original en mV.")
    return errors, notes


def to_payload(sig, task, decimals=4):
    """Señal lista para JSON: 1D para arritmia, 12 filas para isquemia; redondeada (mV)."""
    a = np.round(np.asarray(sig, dtype=np.float64), decimals)
    if task == "arritmia":
        return a.reshape(-1).tolist()
    return a.tolist()


def duration_s(sig, fs):
    return np.asarray(sig).shape[-1] / float(fs)


# ---------------------------------------------------------------- frecuencia cardíaca
def hr_from_beats(beats, min_beats=3):
    """Frecuencia a partir de los latidos del backend (t en s). Devuelve (lpm, ritmo) o (None, None)."""
    if not beats or len(beats) < min_beats:
        return None, None
    t = np.sort(np.asarray([b["t"] for b in beats], dtype=float))
    rr = np.diff(t)
    rr = rr[(rr > 0.25) & (rr < 2.0)]               # descarta saltos por latidos excluidos
    if len(rr) < 2:
        return None, None
    bpm = int(round(60.0 / float(np.median(rr))))
    cv = float(np.std(rr) / np.mean(rr))
    return bpm, ("Regular" if cv < 0.12 else "Irregular")


def hr_from_signal(x, fs):
    """Estimación simple: filtro 5-15 Hz, energía y picos. Devuelve (lpm, ritmo) o (None, None)."""
    from scipy.signal import butter, filtfilt, find_peaks
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(x) < 3 * fs or not np.isfinite(x).all():
        return None, None
    try:
        b, a = butter(2, [5 / (fs / 2), min(15 / (fs / 2), 0.99)], btype="band")
        e = filtfilt(b, a, x) ** 2
    except Exception:
        return None, None
    hi = float(np.percentile(e, 99.5))
    if hi <= 0:
        return None, None
    peaks, _ = find_peaks(e, distance=int(0.3 * fs), height=0.25 * hi)
    if len(peaks) < 3:
        return None, None
    rr = np.diff(peaks) / fs
    rr = rr[(rr > 0.25) & (rr < 2.0)]
    if len(rr) < 2:
        return None, None
    bpm = int(round(60.0 / float(np.median(rr))))
    cv = float(np.std(rr) / np.mean(rr))
    return bpm, ("Regular" if cv < 0.12 else "Irregular")


def rhythm_lead(sig, names=None):
    """Derivación para ritmo y frecuencia: II si hay 12, si no la única."""
    a = np.asarray(sig)
    if a.ndim == 1:
        return a
    if a.shape[0] == 12:
        return a[1]
    return a[pick_mlii(names)] if names else a[0]


# ---------------------------------------------------------------- visualización
def minmax_downsample(y, max_points=4000):
    """Reduce puntos solo para dibujar, conservando mínimos y máximos (los picos del QRS se ven igual).
    Devuelve (índices, valores)."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(y)
    if n <= max_points:
        return np.arange(n), y
    buckets = max_points // 2
    edges = np.linspace(0, n, buckets + 1).astype(int)
    idx = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = y[a:b]
        i1, i2 = a + int(np.argmin(seg)), a + int(np.argmax(seg))
        idx.extend(sorted((i1, i2)))
    idx = np.asarray(idx, dtype=int)
    return idx, y[idx]


def window_bounds(total_s, start_s, width_s):
    start = max(0.0, min(float(start_s), max(0.0, total_s - width_s)))
    return start, min(total_s, start + width_s)


# ---------------------------------------------------------------- resúmenes de resultado
def abnormal_beats(beats, limit=200):
    out = [b for b in (beats or []) if b.get("clase") != "N"]
    return out[:limit]


def auto_note(result):
    """Texto que se agrega a las notas al guardar (el historial no guarda el conteo de latidos)."""
    if not result:
        return ""
    if norm_pred(result.get("prediction")) == "NO_APTA":
        msg = (result.get("sqi_detail") or {}).get("mensaje", "")
        return f"[Sistema] Señal no apta. {msg}".strip()
    if result.get("task") == "arritmia" and result.get("summary"):
        s = result["summary"]
        c = s.get("conteo", {})
        txt = (f"[Sistema] Conteo de latidos: N {c.get('N', 0)}, S {c.get('S', 0)}, V {c.get('V', 0)}, "
               f"F {c.get('F', 0)} ({s.get('latidos_analizados', 0)} latidos, {s.get('duracion_s', 0)} s).")
        exc = (result.get("sqi_detail") or {}).get("latidos_excluidos", 0)
        if exc:
            txt += f" {exc} latidos excluidos por mala calidad."
        return txt
    if result.get("task") == "isquemia":
        p = result.get("probabilities") or {}
        txt = f"[Sistema] P(isquemia) = {p.get('ISQ', 0):.2f} (umbral 0.56)."
        ep = partes_of(result.get("explicacion_partes"))
        if ep and ep.get("frase"):
            txt += f" Explicación por partes: {ep['frase']}"
        return txt
    return ""


# ---------------------------------------------------------------- explicación por partes (isquemia, backend v4.4)
AVISO_ST = ("El modelo reconoce sobre todo la onda T y las ondas Q (infarto establecido o alteración ST-T) y es poco "
            "sensible a la elevación aguda del ST: un resultado normal no descarta un infarto agudo con elevación del ST.")
SENTIDO_INFO = {
    "sostiene_isquemia": dict(label="Qué sostiene el resultado de isquemia", color="#C62828", bg="#FFEBEE"),
    "acerca_a_isquemia": dict(label="Normal, pero cerca del umbral", color="#B7791F", bg="#FFF8E1"),
    "normal_claro":      dict(label="Normal claro", color="#2E7D32", bg="#E8F5E9"),
}
GRUPOS_ORDEN = ["inferior", "lateral", "anterior", "aVR"]
SEGS_ORDEN = ["P", "QRS", "ST", "T"]
GRUPO_LABEL = {"inferior": "Inferior (II, III, aVF)", "lateral": "Lateral (I, aVL, V5, V6)",
               "anterior": "Anterior (V1–V4)", "aVR": "aVR"}
SEG_LABEL = {"P": "Onda P", "QRS": "QRS", "ST": "ST", "T": "Onda T"}


def partes_of(obj):
    """explicacion_partes del backend (dict o texto JSON guardado en Supabase). None si no hay o no está disponible."""
    if isinstance(obj, str):
        try:
            import json
            obj = json.loads(obj)
        except Exception:
            return None
    if not isinstance(obj, dict) or not obj.get("disponible"):
        return None
    return obj


def _logit(p):
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return float(np.log(p / (1 - p)))


def partes_grid(partes):
    """Matriz grupos × segmentos con cuánto EMPUJA cada parte hacia isquemia (log-odds):
    logit(P original) − logit(P si esa parte fuera normal). Positivo = esa parte acerca a isquemia.
    Devuelve (grupos, segmentos, Z, P_si_normal) o None."""
    ep = partes_of(partes)
    if not ep or not ep.get("p_si_normal"):
        return None
    p0 = ep.get("p_original")
    if p0 is None:
        return None
    pairs = {}
    for k, v in ep["p_si_normal"].items():
        g, _, sgm = str(k).partition(" · ")
        pairs[(g.strip(), sgm.strip())] = float(v)
    grupos = [g for g in GRUPOS_ORDEN if any(k[0] == g for k in pairs)] + \
             sorted({k[0] for k in pairs} - set(GRUPOS_ORDEN))
    segs = [x for x in SEGS_ORDEN if any(k[1] == x for k in pairs)]
    Z = np.full((len(grupos), len(segs)), np.nan)
    P = np.full((len(grupos), len(segs)), np.nan)
    for i, g in enumerate(grupos):
        for j, x in enumerate(segs):
            if (g, x) in pairs:
                P[i, j] = pairs[(g, x)]
                Z[i, j] = _logit(p0) - _logit(pairs[(g, x)])
    return grupos, segs, Z, P


def partes_shading(partes, k=3):
    """Zonas a sombrear en el trazado: para las k partes principales, derivaciones y ventanas (s) de cada latido."""
    ep = partes_of(partes)
    if not ep or not ep.get("top"):
        return []
    dl = ep.get("delimitacion") or {}
    segs_ms, r_s = dl.get("segmentos_ms") or {}, dl.get("r_s") or []
    out = []
    for rank, t in enumerate(ep["top"][:k]):
        a_b = segs_ms.get(t.get("segmento"))
        if not a_b or not r_s:
            continue
        a, b = a_b[0] / 1000.0, a_b[1] / 1000.0
        out.append(dict(rank=rank, leads=list(t.get("derivaciones") or []), segmento=t.get("segmento"),
                        grupo=t.get("grupo"), ventanas=[(r + a, r + b) for r in r_s]))
    return out


def resample(sig, fs, fs_new=FS_MODEL):
    """Remuestreo lineal (solo para pruebas y figuras; el análisis lo hace el backend)."""
    a = np.asarray(sig, dtype=np.float64)
    if float(fs) == float(fs_new):
        return a
    t_old = np.arange(a.shape[-1]) / fs
    t_new = np.arange(0, t_old[-1], 1 / fs_new)
    flat = a.reshape(-1, a.shape[-1])
    out = np.stack([np.interp(t_new, t_old, r) for r in flat])
    return out.reshape(a.shape[:-1] + (len(t_new),))
