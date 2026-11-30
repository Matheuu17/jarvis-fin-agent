"""Jarvis: experiments work offline; Groq is an optional explanation layer."""

import csv
import io
import json
import logging
import os
import re
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request

from lab import ASSETS, experiment, invoice_experiment, load_series, neural_available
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
SYSTEM = """Eres Jarvis, asistente del laboratorio financiero del Equipo 07.
Habla en español natural. Empieza por la respuesta y usa una o dos frases,
hasta 45 palabras. Evita presentaciones y advertencias de rutina. Menciona la
técnica o el MAE cuando ayuden a contestar.
La única fuente de precios son los cierres históricos de Yahoo Finance,
descargados con yfinance. Usa consultar_modelo_financiero para cifras. Conserva
su fecha, valor y unidad. Los índices se expresan en puntos. Distingue cierre y
proyección. KambIA simula decisiones al corte histórico. Evita presentar una
simulación como un consejo sobre operaciones actuales. Ante una pregunta ajena
al laboratorio, indica en una frase qué puedes consultar."""

ASSET_ALIASES = {
    "IXIC": r"nasdaq|ixic",
    "GSPC": r"s&p|sp\s*500|gspc",
    "DJI": r"dow|dji",
    "EURUSD": r"euro|eurusd",
    "USDPEN": r"kamb[ií]a|soles|d[oó]lar\s*/?\s*sol|usd\s*/\s*pen|usdpen|per[uú]|factura",
}
MARKET_DECISION = r"\b(?:compr\w*|esper\w*|pag\w*)\b"
MARKET_FACT = r"compar|pron[oó]stic|predic|proye|cierre|analiz|an[aá]lisis|cotiz|precio|\bmae\b"
MONTHS = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
    "septiembre", "octubre", "noviembre", "diciembre",
)


def display_date(value):
    day = date.fromisoformat(value)
    return f"{day.day} de {MONTHS[day.month - 1]} de {day.year}"


def quick_reply(message, asset):
    text = message.lower().strip(" \t\n.,¡!¿?")
    if re.fullmatch(
        r"(?:hola|buenas(?: tardes| noches)?|buenos d[ií]as)(?:[ ,]+jarvis)?", text
    ):
        return "¡Hola! ¿Qué activo quieres revisar?"
    if re.fullmatch(r"(?:muchas )?gracias(?:[ ,]+jarvis)?", text):
        return "¡De nada!"
    live = re.search(
        r"tiempo real|en vivo|ahora mismo|en este momento|cotizaci[oó]n actual",
        text,
    )
    spot_now = re.search(
        r"a cu[aá]nto|cu[aá]nto vale|precio|cotiza|tipo de cambio|c[oó]mo (?:va|est[aá])",
        text,
    ) and re.search(r"\b(?:hoy|ahora)\b", text)
    if re.fullmatch(r"(?:el )?d[oó]lar(?:/sol)? hoy", text):
        spot_now = True
    market_topic = re.search(
        r"d[oó]lar|mercado|cotiz|precio|" + "|".join(ASSET_ALIASES.values()), text
    )
    asks_live = (live and market_topic) or spot_now
    asks_source = re.search(
        r"de d[oó]nde (?:salen|vienen|sacas|obtienes|provienen)|\bfuentes?\b|yfinance|yahoo finance|bloomberg",
        text,
    )
    if not (asks_live or asks_source):
        return None
    ids = mentioned_assets(message)
    cutoff = display_date(load_series(ids[0] if ids else asset)[2]["last_date"])
    if asks_live:
        return f"Solo tengo cierres históricos de Yahoo Finance. La última captura llega al {cutoff}."
    return f"Los cierres vienen de Yahoo Finance, descargados con yfinance. La captura llega al {cutoff}."


def mentioned_assets(message):
    ids = [key for key, pattern in ASSET_ALIASES.items() if re.search(pattern, message, re.I)]
    dollars = re.search(r"\bd[oó]lar\b", message, re.I) or (
        re.search(MARKET_DECISION, message, re.I)
        and re.search(r"\b(?:d[oó]lares|usd)\b", message, re.I)
    )
    if dollars and "USDPEN" not in ids and "EURUSD" not in ids:
        ids.append("USDPEN")
    return ids


def market_value(asset, key):
    value = f"{asset[key]:,.{asset['decimales']}f}"
    if asset["unidad"] == "PEN por USD":
        return f"S/ {value} por dólar"
    return f"{value} {asset['unidad']}"


def market_reply(message, assets):
    if len(assets) > 2:
        return "Ya consulté los activos que pediste. Sus cierres y proyecciones quedaron en los resultados."
    if re.search(r"\bmae\b|error absoluto medio", message, re.I):
        return " ".join(
            f"{a['tecnica']} tuvo un MAE de {market_value(a, 'mae_prueba')} "
            f"en {a['activo']}, con datos al {display_date(a['fecha_datos'])}."
            for a in assets
        )
    if len(assets) == 2:
        first, second = assets
        if first["fecha_datos"] == second["fecha_datos"]:
            cutoff = display_date(first["fecha_datos"])
            reply = (
                f"Al {cutoff}, {first['activo']} cerró en {market_value(first, 'ultimo_cierre')} "
                f"y {second['activo']} en {market_value(second, 'ultimo_cierre')}."
            )
            if re.search(r"compar|proye|pron[oó]stic|predic", message, re.I):
                reply += (
                    f" Para la siguiente sesión se estimaba {first['variacion_pct']:+.2f} % "
                    f"y {second['variacion_pct']:+.2f} %, respectivamente."
                )
            return reply
        return " ".join(
            f"{a['activo']} cerró en {market_value(a, 'ultimo_cierre')} el {display_date(a['fecha_datos'])}."
            for a in assets
        )
    (asset,) = assets
    cutoff = display_date(asset["fecha_datos"])
    close = market_value(asset, "ultimo_cierre")
    forecast = market_value(asset, "proyeccion")
    if "decision_kambia" in asset and re.search(MARKET_DECISION, message, re.I):
        action = "habría esperado" if asset["decision_kambia"] == "Esperar" else "habría comprado"
        return f"Al {cutoff}, KambIA {action}. El cierre fue {close} y la proyección para la siguiente sesión era {forecast}."
    closing = f"{asset['activo']} cerró en {close} el {cutoff}."
    if re.search(r"cierre|precio", message, re.I) and not re.search(r"proye|predic|pron[oó]stic", message, re.I):
        return closing
    return f"{closing} Para la siguiente sesión, la estimación era de {forecast}."


def local_response(reply, assets=()):
    return {
        "reply": reply,
        "tool_used": bool(assets),
        "activos_consultados": [a["activo"] for a in assets],
        "market_data": list(assets),
        "mode": "local",
        "notice": "Modo local.",
    }


def offline_reply(message, asset, method, window=20, depth=4):
    ids = mentioned_assets(message)
    decision = re.search(MARKET_DECISION, message, re.I)
    market_query = re.search(
        MARKET_FACT + r"|\b(?:[aá]rbol|regresi[oó]n|lstm|mae|rmse|activo|t[eé]cnica)\b",
        message,
        re.I,
    )
    if not ids and (market_query or (decision and asset == "USDPEN")):
        ids = [asset]
    assets = [
        analizar_activo(key, method=method, window=window, depth=depth) for key in ids
    ]
    reply = market_reply(message, assets) if assets else (
        "Puedo comparar activos o simular cuándo comprar dólares para una factura. ¿Qué quieres revisar?"
    )
    return local_response(reply, assets)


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
    if reply := quick_reply(message, asset):
        return jsonify(local_response(reply))

    ids = mentioned_assets(message)
    explanation = re.search(r"por qu[eé]|explica|qu[eé] significa|qu[eé] es", message, re.I)
    if ids and not explanation and (
        re.search(MARKET_FACT, message, re.I)
        or ("USDPEN" in ids and re.search(MARKET_DECISION, message, re.I))
    ):
        return jsonify(offline_reply(message, asset, method, window, depth))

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
                reply = (msg.content or "").strip()
                if not reply:
                    raise RuntimeError("Groq devolvió una respuesta vacía.")
                if len(reply.split()) > 48:
                    if collected:
                        assets = list(collected.values())
                        return jsonify(local_response(market_reply(message, assets), assets))
                    return jsonify(offline_reply(message, asset, method, window, depth))
                return jsonify(
                    reply=reply,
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
