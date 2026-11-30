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

from lab import ASSETS, buy_now, experiment, invoice_experiment, load_series, neural_available
from predictor import analizar_activo

load_dotenv(Path(__file__).with_name(".env"))
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024
CHAT_HISTORY_LIMIT = 12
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
    return render_template(
        "orbe.html", mode="orb", history_limit=CHAT_HISTORY_LIMIT,
        chat_max_bytes=app.config["MAX_CONTENT_LENGTH"],
    )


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
Habla como en una conversación. Contesta primero lo que te preguntaron, en
una o dos frases de hasta 35 palabras en total. Si falta el par de monedas,
pregunta con qué moneda va a pagar. Da cifras detalladas o nombres de técnicas
solo si te los piden.
La única fuente de precios son los cierres históricos de Yahoo Finance,
descargados con yfinance. Usa consultar_modelo_financiero para cifras. Conserva
su fecha, valor y unidad. Los índices se expresan en puntos. Distingue cierre y
proyección. KambIA simula decisiones al corte histórico. Si preguntan si
comprar, contesta comprar o esperar según la simulación con los datos del corte.
Recuerda la conversación: frases como «y compro o no», «con lo que tienes» o
«y el euro» se refieren al activo y al tema anteriores. Nunca repitas tu
respuesta anterior; cambia la forma de decirlo. Aclara solo una vez por
conversación que no es cotización en vivo ni recomendación. Ante una pregunta
ajena al laboratorio, indica en una frase qué puedes consultar."""

ASSET_ALIASES = {
    "IXIC": r"nasdaq|ixic",
    "GSPC": r"s&p|sp\s*500|gspc",
    "DJI": r"dow|dji",
    "EURUSD": r"euro|eurusd",
    "USDPEN": r"kamb[ií]a|soles|d[oó]lar\s*/?\s*sol|usd\s*/\s*pen|usdpen|per[uú]|factura",
}
# El reconocimiento de voz suele escribir mal los nombres de los índices
# (Nard Dak, Nardaq, ese pe 500, Dau Jones); se corrigen antes de interpretar.
SPEECH_FIXES = (
    (re.compile(r"\bna[rsz]{1,2}d?\s*-?\s*d?[aá](?:ck|q|k|c)\b", re.I), "Nasdaq"),
    (re.compile(r"\b(?:ese\s*pe|es\s*pe|s\s*and\s*p|standard\s*(?:and|&)\s*poor'?s?)(?=\s*500|\b)", re.I), "S&P"),
    (re.compile(r"\b(?:dau|dow)\s*y?jones\b|\bdau\b", re.I), "Dow Jones"),
)


def normalize_speech(message):
    for pattern, name in SPEECH_FIXES:
        message = pattern.sub(name, message)
    return message


MARKET_DECISION = r"\b(?:compr\w*|esper\w*|pag\w*)\b"
PURCHASE_INTENT = r"\b(?:compr\w*|esper(?:o|ar|amos|aría)|cambiar|pag(?:o|ar|aría))\b"
MARKET_FACT = r"compar|pron[oó]stic|predic|proye|cierre|analiz|an[aá]lisis|cotiz|precio|\bmae\b"
CURRENCY = re.compile(
    r"\b(?:(?P<USD>d[oó]lares?|usd)|(?P<EUR>euros?|eur)|(?P<PEN>soles|sol|pen))\b",
    re.I,
)
UNSUPPORTED_CURRENCY = re.compile(
    r"\b(?:d[oó]lares?\s+(?:canadienses?|australianos?|neozelandeses?)"
    r"|pesos?|libras?|yen(?:es)?|yuan(?:es)?|francos?|bol[ií]vares?"
    r"|reales|real brasileño|mxn|ars|clp|cop|gbp|jpy|cny|cnh|cad|aud|nzd|chf|brl|bitcoin|btc)\b",
    re.I,
)
CURRENCY_LABEL = {
    "USD": ("dólares", "dólar"),
    "EUR": ("euros", "euro"),
    "PEN": ("soles", "sol"),
}
CURRENCY_PAIRS = {
    ("USD", "PEN"): ("USDPEN", False),
    ("PEN", "USD"): ("USDPEN", True),
    ("EUR", "USD"): ("EURUSD", False),
    ("USD", "EUR"): ("EURUSD", True),
}
MONTHS = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
    "septiembre", "octubre", "noviembre", "diciembre",
)


def display_date(value):
    day = date.fromisoformat(value)
    return f"{day.day} de {MONTHS[day.month - 1]} de {day.year}"


WEEKDAYS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
TECH_PHRASE = {
    "base": "la referencia base",
    "linear": "la regresión",
    "tree": "el árbol de decisión",
    "lstm": "la LSTM",
}
RECOMMEND = (
    r"\b(?:recomiend\w*|recomendar\w*|conviene|convendr\w*|invert\w*|invierto"
    r"|sugier\w*|suger\w*|vale la pena|qu[eé] har[ií]as)\b"
)
DECIDED = re.compile(r"compraría|esperaría|habría comprado|habría esperado", re.I)
DISCLAIMER = re.compile(r"cotizaci[oó]n (?:en vivo|actual)", re.I)


def short_date(value):
    day = date.fromisoformat(value)
    return f"{WEEKDAYS[day.weekday()]} {day.day}"


def turns(history):
    return [
        (item["role"], item["content"][:2000]) for item in history
        if isinstance(item, dict) and item.get("role") in ("user", "assistant")
        and isinstance(item.get("content"), str)
    ]


def last_reply(history):
    return next((text for role, text in reversed(turns(history)) if role == "assistant"), "")


def said_disclaimer(history):
    return any(role == "assistant" and DISCLAIMER.search(text) for role, text in turns(history))


def context_asset(message, history, last_asset=None):
    """Asset under discussion: the message, then the newest turn, then the frontend hint."""
    ids = mentioned_assets(message)
    if ids:
        return ids[0] if len(ids) == 1 else None
    for _, text in reversed(turns(history)):
        if ids := mentioned_assets(text):
            if len(ids) == 1:
                return ids[0]
            break
    return last_asset if last_asset in ASSETS else None


def decision_topic(history):
    recent = turns(history)[-4:]
    return any(
        (role == "user" and re.search(PURCHASE_INTENT + "|" + RECOMMEND, text, re.I))
        or (role == "assistant" and DECIDED.search(text))
        for role, text in recent
    )


def pick(options, history, topic="", rotate=True):
    """Rotate phrasings per asset and never repeat the previous assistant reply."""
    said = rotate and sum(
        1 for role, text in turns(history)
        if role == "assistant" and DECIDED.search(text) and topic.lower() in text.lower()
    )
    previous = last_reply(history).strip()
    for step in range(len(options)):
        option = options[(said + step) % len(options)]
        if option.strip() != previous:
            return option
    return options[0]


def index_decision(asset, message, history, explain=False):
    close, forecast = asset["ultimo_cierre"], asset["proyeccion"]
    buy = buy_now(forecast, close)
    pct = asset["variacion_pct"]
    amount = f"{abs(pct):.1f}".replace(".", ",")
    flat = amount == "0,0"
    move = "casi no se mueve" if flat else f"{'sube' if pct > 0 else 'baja'} {amount} %"
    moving = "casi quieto" if flat else f"{'subiendo' if pct > 0 else 'bajando'} {amount} %"
    name, day = asset["activo"], short_date(asset["fecha_datos"])
    tech = TECH_PHRASE.get(asset["tecnica_id"], "el modelo")
    verb, action = ("compraría", "comprar") if buy else ("esperaría", "esperar")
    if explain:
        options = [
            f"Porque con los cierres hasta el {day}, {tech} estima {market_value(asset, 'proyeccion')} "
            f"frente a {market_value(asset, 'ultimo_cierre')}. Por eso {verb}.",
            f"El modelo ve al {name} {moving} para la siguiente sesión, y con esa señal la regla es {action}.",
        ]
    else:
        options = [
            f"Con los datos del {day}, {tech} proyecta que el {name} {move}, así que en la simulación {verb}.",
            f"{'Sí, compraría' if buy else 'No, por ahora esperaría'}. Al cierre del {day}, "
            f"el modelo ve al {name} {moving} en la siguiente sesión.",
            f"Mi respuesta sigue igual, {verb}. El {name} {move} según el corte del {day}. Si quieres, lo comparo con otro índice.",
        ]
    reply = pick(options, history, name, rotate=not explain)
    if not said_disclaimer(history):
        reply += " Ojo, no es cotización en vivo ni recomendación."
    asset["decision_compra"] = {"accion": "Comprar" if buy else "Esperar", "moneda": name}
    result = local_response(reply, [asset])
    result["_index_decision"] = True
    return result


def asset_switch(message, history):
    """Short follow-ups like 'y el euro?' keep the topic (buy or wait) of the conversation."""
    text = message.strip(" \t\n.,¡!¿?")
    ids = mentioned_assets(text)
    if (
        len(ids) != 1 or len(text.split()) > 4
        or re.search(PURCHASE_INTENT + "|" + MARKET_FACT, text, re.I)
        or not decision_topic(history)
    ):
        return None
    return ids[0]


def currency_purchase(message, history, method, window, depth, context=None):
    text = message.strip(" \t\n.,¡!¿?")
    if re.match(r"^(?:a cu[aá]nto|cu[aá]nto (?:cuesta|sale|pagar[ií]a)|precio)\b", text, re.I):
        return None
    explain = re.fullmatch(r"(?:y\s+)?por qu[eé]", text, re.I)
    previous = [
        item["content"][:2000] for item in history
        if isinstance(item, dict) and item.get("role") == "user"
        and isinstance(item.get("content"), str)
    ]
    if explain and previous:
        text = previous[-1].strip(" \t\n.,¡!¿?")
        if re.match(r"^(?:con|en|pagando en) ", text, re.I) and len(previous) > 1:
            text = f"{previous[-2]} {text}"
    elif re.match(r"^(?:con|en|pagando en) ", text, re.I) and previous:
        if re.search(PURCHASE_INTENT, previous[-1], re.I):
            text = f"{previous[-1].rstrip('?! ')} {text}"
    if not re.search(PURCHASE_INTENT, text, re.I) and not (
        context and (re.search(RECOMMEND, text, re.I) or (explain and decision_topic(history)))
    ):
        return None
    if UNSUPPORTED_CURRENCY.search(text):
        return local_response("Tengo datos para dólar/sol y euro/dólar. ¿Te sirve alguno de esos pares?")

    tokens = list(CURRENCY.finditer(text))
    if not tokens and previous and not mentioned_assets(text) and not re.search(r"moneda|divisa", text, re.I):
        recent = previous[-1]
        if re.match(r"^(?:con|en|pagando en) ", recent, re.I) and len(previous) > 1:
            recent = f"{previous[-2]} {recent}"
        tokens = list(CURRENCY.finditer(recent))
        if tokens:
            text = recent
    if not tokens:
        ids = mentioned_assets(message)
        remembered = False
        if not ids and not re.search(r"moneda|divisa", message, re.I):
            ids = next(
                (ids for turn in reversed(previous) if (ids := mentioned_assets(turn))), []
            )
            if not ids and context:
                ids = [context]
            remembered = bool(ids)
        if len(ids) == 1 and ASSETS[ids[0]]["unit"] == "puntos":
            index = analizar_activo(ids[0], method=method, window=window, depth=depth)
            return index_decision(index, message, history, explain=bool(explain))
        if re.search(r"\bfacturas?\b|kamb[ií]a", text, re.I) or (remembered and ids == ["USDPEN"]):
            target, payment = "USD", "PEN"
        elif remembered and ids == ["EURUSD"]:
            target, payment = "EUR", "USD"
        elif mentioned_assets(text) or not re.search(r"moneda|compr|esper", text, re.I):
            return None
        else:
            return local_response("¿Qué moneda quieres comprar y con cuál vas a pagar?")
    else:
        if len({token.lastgroup for token in tokens}) > 2:
            return local_response("¿Qué moneda quieres comprar y con cuál vas a pagar?")
        if len(tokens) > 1 and re.fullmatch(
            r"\s+o\s+", text[tokens[0].end():tokens[1].start()], re.I
        ):
            return local_response("¿Con cuál de esas monedas quieres empezar y con qué vas a pagar?")
        buy_prefix = re.search(r"\bcompr\w*\s+(?:(?:el|los|la|unos|más)\s+)?", text, re.I)
        purchase = CURRENCY.match(text, buy_prefix.end()) if buy_prefix else None
        target = (purchase or tokens[0]).lastgroup
        pay_prefix = re.search(r"\b(?:con|pagando en|usando)\s+", text, re.I)
        funds = CURRENCY.match(text, pay_prefix.end()) if pay_prefix else None
        payment = funds.lastgroup if funds else next(
            (token.lastgroup for token in tokens if token.lastgroup != target), None
        )
        if payment == target:
            return local_response("Ya estás usando esa moneda. ¿Qué moneda quieres recibir a cambio?")
        if not purchase and payment and re.search(r"\bcambiar\b", text, re.I) and re.fullmatch(
            r"\s+(?:a|por)\s+(?:(?:el|los|la|unos)\s+)?",
            text[tokens[0].end():tokens[1].start()],
            re.I,
        ):
            target, payment = payment, target
        if payment is None and target == "EUR" and context == "EURUSD" and not CURRENCY.search(message):
            payment = "USD"
        if payment is None and target != "USD":
            return local_response(f"¿Con qué moneda vas a comprar {CURRENCY_LABEL[target][0]}?")
        payment = payment or "PEN"

    pair = CURRENCY_PAIRS.get((target, payment))
    if not pair:
        return local_response(
            f"Me faltan datos para comprar {CURRENCY_LABEL[target][0]} con {CURRENCY_LABEL[payment][0]}. "
            "Puedo revisar dólar/sol o euro/dólar."
        )
    asset_id, inverse = pair
    asset = analizar_activo(asset_id, method=method, window=window, depth=depth)
    close, forecast = asset["ultimo_cierre"], asset["proyeccion"]
    if inverse:
        close, forecast = forecast, close
    buy = buy_now(forecast, close)
    action = "comprado" if buy else "esperado para comprar"
    movement = "subiera" if forecast > close else "bajara"
    reason = (
        "Se esperaba que el tipo de cambio siguiera igual."
        if forecast == close
        else f"Se esperaba que el {CURRENCY_LABEL[target][1]} {movement} frente al {CURRENCY_LABEL[payment][1]}."
    )
    cutoff = display_date(asset["fecha_datos"])
    options = [
        f"Habría {action} {CURRENCY_LABEL[target][0]} en la simulación del {cutoff}. {reason}",
        f"{'Sí, compraría' if buy else 'No, por ahora esperaría'}. Con los datos del "
        f"{short_date(asset['fecha_datos'])}, {reason[0].lower()}{reason[1:]}",
        f"Sigo en lo mismo, {'compraría' if buy else 'esperaría para comprar'} "
        f"{CURRENCY_LABEL[target][0]}. {reason}",
    ]
    if explain:
        options = [f"{reason} Era la estimación para la siguiente sesión al {cutoff}."]
    reply = pick(options, history, CURRENCY_LABEL[target][1]) if any(DECIDED.search(t) for r, t in turns(history) if r == "assistant") else options[0]
    if explain and reply.strip() == last_reply(history).strip():
        reply = f"La regla compara la proyección con el último cierre del {cutoff}. {reason}"
    if re.search(
        r"\b(?:hoy|ahora|mañana|esta semana|este mes)\b", message, re.I
    ) and not said_disclaimer(history):
        reply += " Para decidir hoy, hace falta una cotización actual."
    asset["decision_compra"] = {
        "accion": "Comprar" if buy else "Esperar",
        "moneda": CURRENCY_LABEL[target][0],
    }
    return local_response(reply, [asset])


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
        "Puedo comparar activos o ayudarte a revisar cuándo comprar una moneda. ¿Qué quieres consultar?"
    )
    return local_response(reply, assets)


@app.post("/api/chat")
def chat():
    data = body()
    message = data.get("message", "")
    if isinstance(message, str):
        message = normalize_speech(message)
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
    history = data.get("history", [])
    if not isinstance(history, list):
        raise ValueError("El historial debe ser una lista.")
    history = history[-CHAT_HISTORY_LIMIT:]
    if data.get("disclaimed") is True and not said_disclaimer(history):
        history = [{"role": "assistant", "content": "Aclarado: no es cotización en vivo ni recomendación."}] + history
    if method == "lstm" and not neural_available():
        raise ValueError("LSTM requiere el extra neural (PyTorch).")
    last_asset = data.get("last_asset")
    if not isinstance(last_asset, str) or last_asset not in ASSETS:
        last_asset = None
    context = context_asset(message, history, last_asset)
    focus = context or asset
    key = os.getenv("GROQ_API_KEY", "").strip()

    switch = asset_switch(message, history)
    if switch and ASSETS[switch]["unit"] == "puntos":
        index = analizar_activo(switch, method=method, window=window, depth=depth)
        purchase = index_decision(index, message, history)
    elif switch:
        pair = "¿Compro dólares con soles?" if switch == "USDPEN" else "¿Compro euros con dólares?"
        purchase = currency_purchase(pair, history, method, window, depth)
    else:
        purchase = currency_purchase(message, history, method, window, depth, context)
    preset = None
    if purchase:
        if not (purchase.pop("_index_decision", False) and key):
            return jsonify(purchase)
        preset = purchase
    elif reply := quick_reply(message, focus):
        return jsonify(local_response(reply))
    else:
        ids = mentioned_assets(message)
        explanation = re.search(r"por qu[eé]|explica|qu[eé] significa|qu[eé] es", message, re.I)
        if ids and not explanation and re.search(MARKET_FACT, message, re.I):
            return jsonify(offline_reply(message, focus, method, window, depth))

    if not key:
        return jsonify(offline_reply(message, focus, method, window, depth))
    try:
        from groq import Groq

        client = Groq(api_key=key, timeout=20, max_retries=0)
        system = SYSTEM + f" Activo en conversación: {focus}; técnica seleccionada: {method}."
        if preset:
            (facts,) = preset["market_data"]
            system += (
                f" El usuario sigue hablando de {facts['activo']}. Datos del "
                f"{short_date(facts['fecha_datos'])} de la captura: {facts['tecnica']} proyecta "
                f"{facts['variacion_pct']:+.2f} % para la siguiente sesión y la regla de la "
                f"simulación dice {facts['decision_compra']['accion'].lower()}. Responde directo "
                "con comprar o esperar y esa cifra, sin repetir tu respuesta anterior."
                + (
                    " Ya aclaraste que no es cotización en vivo; no lo repitas."
                    if said_disclaimer(history)
                    else " Aclara una sola vez que no es cotización en vivo ni recomendación."
                )
            )
        messages = [{"role": "system", "content": system}]
        messages.extend({"role": role, "content": text} for role, text in turns(history))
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
                if preset and (
                    len(reply.split()) > 38
                    or reply == last_reply(history).strip()
                    or not re.search(r"compr|esper", reply, re.I)
                ):
                    return jsonify(preset)
                if len(reply.split()) > 38:
                    if collected:
                        assets = list(collected.values())
                        return jsonify(local_response(market_reply(message, assets), assets))
                    return jsonify(offline_reply(message, focus, method, window, depth))
                assets = list(collected.values()) or (preset["market_data"] if preset else [])
                return jsonify(
                    reply=reply,
                    tool_used=bool(assets),
                    market_data=assets,
                    activos_consultados=[a["activo"] for a in assets],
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
                            args.get("activo_id", focus),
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
        result = preset or offline_reply(message, focus, method, window, depth)
        result["notice"] = "Groq no respondió. El modo local sigue disponible."
        return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5057")), debug=False)
