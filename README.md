# Q-MTL-XAI · Dashboard clínico v4.1

Interfaz para médicos del sistema Q-MTL-XAI (modelos finales `final_2026-12`).

- **Pacientes:** búsqueda por DNI, resumen, historial con validación médica y reporte PDF, y nuevo ECG.
- **Isquemia explicada por partes:** qué parte del ECG (grupo de derivaciones × P, QRS, ST, T) sostiene el resultado
  y qué probabilidad quedaría si esa parte fuera normal; se sombrea en el trazado (backend v4.4).
- **Entorno de pruebas:** sandbox con ejemplos ilustrativos (no guarda nada), ficha de los modelos, guía de lectura
  y galería XAI.

Tareas (se detectan por el número de derivaciones):
- 12 derivaciones → isquemia (ISQ / Normal), ≥ 10 s.
- 1 derivación (MLII) → arritmias por latido (N / S / V / F), 10 s a 5 min.

Formatos: `.npy`, `.csv`, `.txt` (en mV) o WFDB (`.hea` + `.dat`).

Backend: https://q-mtl-xai-backend-clinico.onrender.com

> Herramienta de apoyo a la decisión clínica. No reemplaza el juicio de un profesional de la salud.
