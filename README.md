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
python -m pip install -r requirements.txt
python app.py
```

Abre http://127.0.0.1:5057. Desde la barra superior puedes entrar a **Orbe**, **Mercados** o **KambIA**. En el Orbe se conversa por texto o voz y se ven los gráficos de los activos consultados. Pulsa el orbe para dictar o activa «Jarvis» para usar esa palabra de activación. El micrófono requiere permiso y un navegador compatible. Puedes silenciar la respuesta hablada. En **Mercados** se comparan y descargan los resultados en CSV. En **KambIA** se simulan facturas en USD.

Prueba «¿Compro dólares o espero?» o «¿Compro euros con dólares?». Jarvis responde primero con la decisión que habría tomado en la simulación histórica y el motivo. Los pares disponibles son dólar/sol y euro/dólar.

Las comparaciones y el chat en modo local funcionan sin claves. Para conversación generativa, copia `.env.example` a `.env` y configura `GROQ_API_KEY`. `GROQ_MODEL` permite cambiar el modelo. El valor por defecto es `openai/gpt-oss-120b`. Si Groq falla, se usa el modo local. Mantén la clave fuera del repositorio.

Instala `requirements-neural.txt` para habilitar PyTorch y la LSTM. Las pruebas se ejecutan con `python -m pip install -r requirements-dev.txt` y `python -m pytest -q`. El notebook está en `main.ipynb`. Para actualizar las capturas, ejecuta `python scripts/actualizar_datos.py` y reinicia el servidor.

**Vercel.** Esta integración se preparó en una rama local. El [enlace público](https://jarvis-fin-agent.vercel.app) pasó de HTTP 500 a HTTP 404 (`DEPLOYMENT_NOT_FOUND`) durante la revisión del 30/11/2026. Flask arranca desde `app.py` con `requirements.txt` y puede funcionar sin Groq ni PyTorch. Si se despliega esta rama, comprueba primero `/api/config` y el chat en modo local. Para usar Groq, configura la clave del lado del servidor y verifica una consulta que llame a la herramienta. LSTM se prueba en local con el extra neural.

**IA y roles.** Matías Alcalá: repositorio y versión inicial de Jarvis/LSTM ([commit original](https://github.com/Matheuu17/jarvis-fin-agent/commit/caabcbdaae6f3cd694968adff5ce28f8a1f7db01)). Omar Jean Piere Morales: esta revisión con asistencia de OpenAI Codex (evaluación, simulador, interfaz, pruebas y documentación), pendiente de revisión humana del equipo. Fabián Maquen: completar con su aporte y commits reales en esta versión; no se le atribuyen cambios aún no realizados. El equipo debe comprender todo el código que presente. [Guion y pendientes](docs/REVISION_ENTREGA.md).
