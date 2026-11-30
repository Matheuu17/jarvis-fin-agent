# Jarvis + KambIA — Equipo 07

**Problema y quién lo sufre.** Los pequeños importadores peruanos deben comprar dólares para pagar facturas sin saber si esperar reduce el costo. Jarvis compara pronósticos sobre datos históricos de cinco activos; KambIA traduce el pronóstico USD/PEN en una simulación de pagos. La voz y Groq ayudan a interpretar, pero no sustituyen la evaluación.

**Base y técnicas.** Último cierre (persistencia), regresión lineal y árbol de decisión. LSTM opcional, reentrenada bajo el mismo protocolo. Tres bloques cronológicos de prueba con entrenamiento creciente (60 % inicial), ventana de 20 sesiones, profundidad 4, semilla 7. Los escaladores solo ven entrenamiento. Las siguientes proyecciones se reentrenan con todo el histórico y quedan fuera de las métricas.

**Resultados de referencia USD/PEN.** Captura Yahoo Finance al 27/11/2026; 515 observaciones; 198 predicciones fuera de muestra. Tiempo local orientativo, incluye evaluación de tres bloques y puede variar por equipo; no incluye el ajuste final.

| Técnica | MAE (PEN/USD) | RMSE | Evaluación | Bloques / predicciones |
|---|---:|---:|---:|---:|
| Último cierre | 0.04697 | 0.06073 | 0.14 ms | 3 / 198 |
| Regresión lineal | 0.04074 | 0.04943 | 16.61 ms | 3 / 198 |
| Árbol de decisión | 0.04371 | 0.05400 | 3.69 ms | 3 / 198 |
| LSTM | 0.04340 | 0.05111 | 9171.38 ms | 3 / 198 |

No se garantiza que gane la misma técnica con otro período. Modificar parámetros mirando la prueba es exploración. El simulador usa cierres y un costo proporcional fijo: no son cotizaciones bancarias ejecutables ni asesoría de inversión. El [manifiesto](data/manifest.json) registra fuente, fechas y SHA-256 de cada captura.

**Ejecutar (Python 3.12).**

```bash
python3.12 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements-neural.txt  # requirements.txt omite la LSTM
python app.py
```

Abrir http://127.0.0.1:5057. Comparación y resumen local funcionan sin claves. Para conversación generativa, copiar `.env.example` a `.env` y configurar `GROQ_API_KEY`. Nunca subir la clave. Dictado sujeto al soporte y permiso del navegador. Pruebas: instalar `requirements-dev.txt` y ejecutar `python -m pytest -q`. Notebook: `main.ipynb`. Actualizar capturas: `python scripts/actualizar_datos.py` y reiniciar el servidor.

**Demo pública:** pendiente de despliegue; `Procfile` preparado para Gunicorn. La URL local no reemplaza el enlace público de la rúbrica.

**IA y roles.** Matías Alcalá: repositorio y versión inicial de Jarvis/LSTM ([commit original](https://github.com/Matheuu17/jarvis-fin-agent/commit/caabcbdaae6f3cd694968adff5ce28f8a1f7db01)). Omar Jean Piere Morales: esta revisión con asistencia de OpenAI Codex (evaluación, simulador, interfaz, pruebas y documentación), pendiente de revisión humana del equipo. Fabián Maquen: completar con su aporte y commits reales en esta versión; no se le atribuyen cambios aún no realizados. El equipo debe comprender todo el código que presente. [Guion y pendientes](docs/REVISION_ENTREGA.md).
