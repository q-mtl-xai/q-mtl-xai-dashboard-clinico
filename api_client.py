
"""Cliente del backend clínico: una sola conexión reutilizada, errores en español y modo automático."""
import requests

from clinical import to_payload


class APIError(Exception):
    """Error del backend con un mensaje que se puede mostrar al médico."""
    def __init__(self, message, status=None):
        super().__init__(message)
        self.message = message
        self.status = status


class SessionExpired(APIError):
    pass


_FRIENDLY = {
    502: "El servidor se está reiniciando. Espere unos segundos y vuelva a intentar.",
    503: "El servidor está despertando o ocupado. Espere unos segundos y vuelva a intentar.",
    504: "El servidor tardó demasiado en responder. Vuelva a intentar.",
}


class APIClient:
    def __init__(self, base_url, timeout=180):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.token = None
        self._s = requests.Session()                 # mantiene la conexión abierta entre llamadas
        self._s.headers.update({"Accept-Encoding": "gzip, deflate"})

    # ------------------------------------------------------------ base
    def _headers(self):
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _call(self, method, path, timeout=None, auth=True, **kw):
        try:
            r = self._s.request(method, f"{self.base_url}{path}", headers=self._headers() if auth else {},
                                timeout=timeout or self.timeout, **kw)
        except requests.exceptions.Timeout:
            raise APIError("El servidor no respondió a tiempo. Si estuvo inactivo, puede tardar cerca de "
                           "un minuto en despertar: vuelva a intentar.")
        except requests.exceptions.ConnectionError:
            raise APIError("No se pudo conectar con el servidor. Revise su conexión a internet.")
        if r.status_code == 401 and auth and self.token:
            raise SessionExpired("Su sesión expiró. Vuelva a iniciar sesión.", 401)
        if r.status_code >= 400:
            detail = None
            try:
                detail = r.json().get("detail")
            except Exception:
                pass
            if isinstance(detail, list):                # errores de validación de FastAPI
                detail = "Datos enviados con formato incorrecto."
            raise APIError(detail or _FRIENDLY.get(r.status_code, f"Error del servidor ({r.status_code})."),
                           r.status_code)
        return r.json()

    # ------------------------------------------------------------ estado
    def health(self, timeout=8):
        return self._call("GET", "/health", timeout=timeout, auth=False)

    def wake(self, timeout=90):
        """Despierta el backend (Render gratuito se duerme tras 15 min sin uso)."""
        try:
            requests.get(f"{self.base_url}/health", timeout=timeout)
        except Exception:
            pass

    # ------------------------------------------------------------ autenticación
    def login(self, email, password):
        data = self._call("POST", "/auth/login", auth=False, timeout=120,
                          json={"email": email, "password": password})
        self.token = data["access_token"]
        return data

    def register(self, email, password, full_name, medical_license=None):
        data = self._call("POST", "/auth/register", auth=False, timeout=120,
                          json={"email": email, "password": password, "full_name": full_name,
                                "medical_license": medical_license})
        self.token = data["access_token"]
        return data

    def logout(self):
        self.token = None

    # ------------------------------------------------------------ pacientes y estudios
    def search_patient(self, dni):
        try:
            return self._call("GET", f"/patients/by-dni/{dni}")
        except APIError as e:
            if e.status == 404:
                return None
            raise

    def create_patient(self, dni, full_name, birth_date=None, gender=None):
        return self._call("POST", "/patients", json={"dni": dni, "full_name": full_name,
                                                      "birth_date": birth_date, "gender": gender})

    def list_studies(self, patient_id):
        return self._call("GET", f"/patients/{patient_id}/studies")["studies"]

    def get_study(self, study_id):
        return self._call("GET", f"/studies/{study_id}")

    def get_study_signal(self, study_id):
        return self._call("GET", f"/studies/{study_id}/signal")["signal"]

    # ------------------------------------------------------------ análisis
    def predict(self, signal, task, sampling_rate):
        """task: 'isquemia' o 'arritmia' (ya detectada por el dashboard). La señal viaja con su forma."""
        return self._call("POST", "/predict", json={"signal": to_payload(signal, task), "task": task,
                                                    "sampling_rate": int(round(sampling_rate))})

    def save_analyzed_study(self, patient_id, signal, task, sampling_rate, medical_validation, medical_notes):
        return self._call("POST", "/studies/analyze",
                          json={"patient_id": patient_id, "signal": to_payload(signal, task), "task": task,
                                "sampling_rate": int(round(sampling_rate)),
                                "medical_validation": medical_validation, "medical_notes": medical_notes})

    def explain(self, result):
        return self._call("POST", "/studies/explain",
                          json={"prediction": result["prediction"], "confidence": float(result["confidence"]),
                                "sqi": result["sqi"], "top_timesteps": list(result.get("top_timesteps") or []),
                                "task": result.get("task") or "isquemia",
                                "explicacion_partes": result.get("explicacion_partes"),     # backend v4.4
                                "summary": result.get("summary")})

    def explain_saved(self, study_id):
        return self._call("POST", f"/studies/{study_id}/explain")

    def update_validation(self, study_id, medical_validation, medical_notes):
        return self._call("PATCH", f"/studies/{study_id}",
                          json={"medical_validation": medical_validation, "medical_notes": medical_notes})

    def void_study(self, study_id, void_reason):
        return self._call("PATCH", f"/studies/{study_id}/void", json={"void_reason": void_reason})
