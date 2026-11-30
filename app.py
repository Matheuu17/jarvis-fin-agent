"""Jarvis: experiments work offline; Groq is an optional explanation layer."""

import csv
import io
import json
import logging
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request

from lab import ASSETS, experiment, invoice_experiment, neural_available
from predictor import analizar_activo

load_dotenv(Path(__file__).with_name(".env"))
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024
logger = logging.getLogger(__name__)
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Envía un objeto JSON válido.")
    return data


def options(data):
    return {
        "asset": data.get("asset", "IXIC"),
        "window": data.get("window", 20),
        "depth": data.get("depth", 4),
        "include_lstm": data.get("include_lstm", False),
    }


@app.errorhandler(ValueError)
def invalid(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(413)
def large(error):
    return jsonify(error="La consulta es demasiado larga."), 413


@app.get("/")
def index():
    return render_template("orbe.html")


@app.get("/mercados")
@app.get("/kambia")
def dashboard():
    mode = "kambia" if request.path == "/kambia" else "market"
    return render_template("index.html", mode=mode)


@app.get("/api/config")
def config():
    return jsonify(
        assets=ASSETS,
        groq_available=bool(os.getenv("GROQ_API_KEY", "").strip()),
        default_asset="IXIC",
        neural_available=neural_available(),
    )


@app.post("/api/experiment")
def run():
    return jsonify(experiment(**options(body())))


@app.post("/api/invoices")
def invoices():
    data = body()
    opts = options(data)
    opts["asset"] = "USDPEN"
    amount = data.get("amount", 10000)
    spread = data.get("spread_pct", 0.1)
    if (
        isinstance(amount, bool)
        or not isinstance(amount, (int, float))
        or isinstance(spread, bool)
        or not isinstance(spread, (int, float))
    ):
        raise ValueError("Monto y costo de cambio deben ser números.")
    return jsonify(
        invoice_experiment(experiment(**opts), amount, data.get("deadline", 10), spread)
    )


@app.post("/api/export")
def export():
    r = experiment(**options(body()))
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(
        [
            "activo",
            "fecha_corte",
            "ventana",
            "profundidad",
            "tecnica",
            "mae",
            "rmse",
            "mejora_vs_base_pct",
            "evaluacion_ms",
            "predicciones_prueba",
        ]
    )
    for row in r["rows"]:
        writer.writerow(
            [
                r["asset"],
                r["as_of"],
                r["window"],
                r["depth"],
                row["name"],
                row["mae"],
                row["rmse"],
                row["improvement_pct"],
                row["evaluation_ms"],
                r["test_n"],
            ]
        )
    return Response(
        out.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=jarvis-{r['asset']}.csv"
        },
    )


TOOL = {
    "type": "function",
    "function": {
        "name": "consultar_modelo_financiero",
        "description": "Consulta proyección experimental y validación temporal de un activo en una captura histórica.",
        "parameters": {
            "type": "object",
            "properties": {
                "activo_id": {"type": "string", "enum": list(ASSETS)},
                "method": {
                    "type": "string",
                    "enum": ["base", "linear", "tree", "lstm"],
                },
            },
            "required": ["activo_id"],
        },
    },
}
SYSTEM = """Eres Jarvis, asistente educativo del laboratorio financiero del Equipo 07. Responde en español en 3 frases. Usa consultar_modelo_financiero para cifras y proyecciones. Para una consulta de KambIA sobre una factura en dólares o si conviene comprar dólares o esperar, consulta USDPEN y explica la decisión experimental de la herramienta al corte histórico. No inventes cifras ni afirmes que son datos en vivo. Di la fecha de los datos y la técnica cuando analices un activo. No des recomendaciones de inversión: explica el experimento, errores y límites. El modo base puede ganar. Groq explica resultados: no es una segunda técnica de pronóstico evaluada. Ante una consulta ajena al laboratorio, explica brevemente tu alcance."""


def offline_reply(message, asset, method, window=20, depth=4):
    aliases = {
        "IXIC": r"nasdaq|ixic",
        "GSPC": r"s&p|sp500|gspc",
        "DJI": r"dow|dji",
        "EURUSD": r"euro|eurusd",
        "USDPEN": r"kamb[ií]a|soles|d[oó]lar\s*/?\s*sol|usd\s*/\s*pen|usdpen|per[uú]|factura",
    }
    ids = [key for key, p in aliases.items() if re.search(p, message, re.I)]
    decision = re.search(r"\b(?:compr\w*|esper\w*|pag\w*)\b", message, re.I)
    if not ids and decision and re.search(r"\b(?:d[oó]lar(?:es)?|usd)\b", message, re.I):
        ids = ["USDPEN"]
    text = message.lower().strip(" \t\n.,¡!¿?")
    market_query = re.search(
        r"compar|pron[oó]stic|predic|proye|cierre|analiz|an[aá]lisis|cotiz|"
        r"\b(?:[aá]rbol|regresi[oó]n|lstm|mae|rmse|activo|t[eé]cnica)\b",
        text,
    )
    if not ids and (market_query or (decision and asset == "USDPEN")):
        ids = [asset]
    assets = [
        analizar_activo(key, method=method, window=window, depth=depth) for key in ids
    ]
    if assets:
        reply = " ".join(
            f"{a['activo']}: cierre {a['ultimo_cierre']:.{a['decimales']}f}, "
            f"proyección {a['proyeccion']:.{a['decimales']}f} con {a['tecnica']}. "
            f"Datos al {a['fecha_datos']}; MAE de prueba {a['mae_prueba']:.4f}."
            + (
                f" KambIA al corte histórico: {a['decision_kambia']}."
                if "decision_kambia" in a
                else ""
            )
            for a in assets
        )
        reply += " Es una proyección experimental, no una recomendación de inversión."
    else:
        greeting = re.fullmatch(
            r"(?:hola|buenas(?: tardes| noches)?|buenos d[ií]as)(?:[ ,]+jarvis)?",
            text,
        )
        reply = ("¡Hola! " if greeting else "") + (
            "Puedo comparar activos y explicar decisiones de KambIA con datos históricos. "
            "Prueba «Compara Nasdaq y S&P 500» o «¿Compro dólares o espero?»."
        )
    return {
        "reply": reply,
        "tool_used": bool(assets),
        "activos_consultados": [a["activo"] for a in assets],
        "market_data": assets,
        "mode": "local",
        "notice": "Modo local. La conversación generativa requiere configurar Groq.",
    }


@app.post("/api/chat")
def chat():
    data = body()
    message = data.get("message", "")
    asset = data.get("asset", "IXIC")
    method = data.get("method", "linear")
    window = data.get("window", 20)
    depth = data.get("depth", 4)
    if not isinstance(message, str) or not message.strip() or len(message) > 2000:
        raise ValueError("Escribe una consulta de 1 a 2000 caracteres.")
    if (
        not isinstance(asset, str)
        or asset not in ASSETS
        or method not in ("base", "linear", "tree", "lstm")
    ):
        raise ValueError("Selecciona un activo y una técnica disponibles.")
    if (
        type(window) is not int
        or window not in (5, 10, 20, 29)
        or type(depth) is not int
        or not 2 <= depth <= 8
    ):
        raise ValueError("Ventana o profundidad no válida.")
    if not isinstance(data.get("history", []), list):
        raise ValueError("El historial debe ser una lista.")
    if method == "lstm" and not neural_available():
        raise ValueError("LSTM requiere el extra neural (PyTorch).")
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        return jsonify(offline_reply(message, asset, method, window, depth))
    try:
        from groq import Groq

        client = Groq(api_key=key, timeout=20, max_retries=0)
        messages = [
            {
                "role": "system",
                "content": SYSTEM
                + f" Activo seleccionado: {asset}; técnica seleccionada: {method}.",
            }
        ]
        history = data.get("history", [])
        for item in history[-6:]:
            if (
                isinstance(item, dict)
                and item.get("role") in ("user", "assistant")
                and isinstance(item.get("content"), str)
            ):
                messages.append(
                    {"role": item["role"], "content": item["content"][:2000]}
                )
        messages.append({"role": "user", "content": message})
        collected = {}
        for _ in range(3):
            response = client.chat.completions.create(
                model=os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL,
                messages=messages,
                tools=[TOOL],
                tool_choice="auto",
                temperature=0.2,
                max_completion_tokens=2048,
            )
            msg = response.choices[0].message
            if not msg.tool_calls:
                if not msg.content:
                    raise RuntimeError("Groq devolvió una respuesta vacía.")
                return jsonify(
                    reply=msg.content,
                    tool_used=bool(collected),
                    market_data=list(collected.values()),
                    activos_consultados=[a["activo"] for a in collected.values()],
                    mode="groq",
                )
            messages.append(
                msg.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True)
            )
            if len(msg.tool_calls) > 5:
                raise RuntimeError("Demasiadas consultas")
            for tc in msg.tool_calls:
                if tc.function.name != "consultar_modelo_financiero":
                    result = {"error": "Herramienta no disponible."}
                else:
                    args = json.loads(tc.function.arguments)
                    try:
                        result = analizar_activo(
                            args.get("activo_id", asset),
                            method=args.get("method", method),
                            window=window,
                            depth=depth,
                        )
                    except ValueError as error:
                        result = {"error": str(error)}
                    else:
                        collected[result["activo_id"]] = result
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )
        raise RuntimeError("Límite de consultas alcanzado")
    except Exception as error:
        logger.warning(
            "Groq no disponible (%s). Se utiliza el modo local.",
            type(error).__name__,
        )
        result = offline_reply(message, asset, method, window, depth)
        result["notice"] = "Groq no respondió. El modo local sigue disponible."
        return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5057")), debug=False)
