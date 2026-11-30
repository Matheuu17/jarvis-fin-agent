import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from app import app, display_date
from lab import experiment, folds, invoice_experiment, load_series, sequences, snapshot_sha256


def test_features_precede_targets():
    x, y = sequences(np.arange(80.0), 10)
    assert np.all(x[:, -1] + 1 == y)
    for train, test in folds(len(y)):
        assert train[-1] < test[0]
    indices = np.concatenate([test for _, test in folds(len(y))])
    assert len(np.unique(indices)) == len(indices)


def test_snapshot_hash_is_line_ending_independent():
    content = b"date,close\n2026-11-27,123.45\n"
    windows_content = content.replace(b"\n", b"\r\n")
    assert snapshot_sha256(windows_content) == snapshot_sha256(content)


def test_metrics_agree_with_published_predictions():
    r = experiment("USDPEN", 10, 4)
    assert len(r["points"]) == r["test_n"]
    for row in r["rows"]:
        residual = np.array([p["actual"] - p[row["id"]] for p in r["points"]])
        assert row["mae"] == pytest.approx(abs(residual).mean())
        assert row["rmse"] == pytest.approx(np.sqrt((residual**2).mean()))
    for fold in r["folds"]:
        assert fold["train_end"] < fold["test_start"]
    assert r["winner"] == min(r["rows"], key=lambda row: row["mae"])["id"]


def test_future_changes_cannot_modify_earlier_predictions():
    from lab import model_for

    values = 100 + np.sin(np.arange(240) / 8) + np.arange(240) * 0.1
    changed = values.copy()
    changed[200:] += 1000
    x, y = sequences(values, 10)
    xc, yc = sequences(changed, 10)
    for key in ["linear", "tree"]:
        m = model_for(key, 4).fit(x[:150], y[:150])
        mc = model_for(key, 4).fit(xc[:150], yc[:150])
        np.testing.assert_allclose(m.predict(x[150:180]), mc.predict(xc[150:180]))


def test_invoice_base_and_deadlines():
    r = experiment("USDPEN", 10, 4)
    inv = invoice_experiment(r, 10000, 10, 0.1)
    assert inv["count"] > 5
    for row in inv["rows"]:
        assert row["wins"] + row["losses"] + row["ties"] == inv["count"]
    assert inv["rows"][0]["mean_savings_pen"] == 0
    for i in inv["invoices"]:
        assert i["decisions"]["base"]["date"] == i["start"]
        for decision in i["decisions"].values():
            assert i["start"] <= decision["date"] <= i["due"]
    for first, second in zip(inv["invoices"], inv["invoices"][1:]):
        assert first["due"] < second["start"]


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"asset": []},
        {"asset": "OTHER"},
        {"window": -1},
        {"depth": True},
        {"include_lstm": "false"},
    ],
)
def test_api_rejects_invalid_input(payload):
    client = app.test_client()
    assert client.post("/api/experiment", json=payload).status_code == 400


@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": 23},
        {"message": "a" * 2001},
        {"message": "hola", "asset": "missing"},
    ],
)
def test_chat_rejects_invalid_input(payload):
    assert app.test_client().post("/api/chat", json=payload).status_code == 400


def test_chat_without_key_returns_every_asset(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    response = app.test_client().post(
        "/api/chat", json={"message": "Compara Nasdaq y S&P 500"}
    )
    assert response.status_code == 200
    r = response.json
    assert {x["activo_id"] for x in r["market_data"]} == {"IXIC", "GSPC"}
    assert r["mode"] == "local"


def test_csv_matches_configuration():
    r = app.test_client().post(
        "/api/export", json={"asset": "USDPEN", "window": 10, "depth": 2}
    )
    assert r.status_code == 200
    text = r.get_data(as_text=True)
    assert "USDPEN" in text and "Regresión lineal" in text
    assert ",10,2," in text


def test_stored_snapshot_integrity():
    from lab import ASSETS, load_series

    for key in ASSETS:
        dates, values, meta = load_series(key)
        assert len(dates) == len(values) == meta["rows"]
        assert dates[-1] == meta["last_date"]


def test_chat_uses_selected_experiment(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    response = app.test_client().post(
        "/api/chat",
        json={"message": "Nasdaq", "window": 5, "depth": 2, "method": "tree"},
    )
    r = experiment("IXIC", 5, 2)
    tree = next(row for row in r["rows"] if row["id"] == "tree")
    assert response.status_code == 200
    assert response.json["market_data"][0]["proyeccion"] == tree["next_close"]
    assert response.json["market_data"][0]["mae_prueba"] == tree["mae"]


@pytest.mark.parametrize(
    ("path", "content"),
    [
        ("/", b'id="orb-form"'),
        ("/mercados", b'data-mode="market"'),
        ("/kambia", b'data-mode="kambia"'),
    ],
)
def test_workspace_routes(path, content):
    response = app.test_client().get(path)
    assert response.status_code == 200
    assert content in response.data
    assert all(
        link in response.data
        for link in (b'href="/"', b'href="/mercados"', b'href="/kambia"')
    )
    assert b'class="site-nav"' in response.data
    assert f'href="{path}" aria-current="page"'.encode() in response.data
    assert (b'id="orb-form"' in response.data) == (path == "/")
    assert b'Conversa con Jarvis' not in response.data


@pytest.mark.parametrize(
    ("message", "expected"),
    [("¡Hola, Jarvis!", "¡Hola!"), ("¿Qué puedes hacer?", "Puedo comparar activos")],
)
def test_local_small_talk_avoids_market_calculation(monkeypatch, message, expected):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    response = app.test_client().post("/api/chat", json={"message": message})
    assert response.status_code == 200
    assert response.json["tool_used"] is False
    assert response.json["market_data"] == []
    assert response.json["reply"].startswith(expected)


def test_chat_kambia_uses_evaluated_projection(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    response = app.test_client().post(
        "/api/chat", json={"message": "¿Compro dólares o espero?"}
    )
    r = experiment("USDPEN")
    linear = next(row for row in r["rows"] if row["id"] == "linear")
    expected = "Comprar hoy" if linear["next_close"] >= r["last_close"] else "Esperar"
    assert response.status_code == 200
    (asset,) = response.json["market_data"]
    assert asset["activo_id"] == "USDPEN"
    assert asset["tecnica_id"] == "linear"
    assert asset["decision_kambia"] == expected
    assert response.json["reply"].startswith(
        "Habría esperado" if expected == "Esperar" else "Habría comprado"
    )


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/experiment", {"include_lstm": True}),
        ("/api/invoices", {"include_lstm": True}),
        ("/api/export", {"include_lstm": True}),
        ("/api/chat", {"message": "Nasdaq", "method": "lstm"}),
    ],
)
def test_neural_without_pytorch_returns_clear_error(monkeypatch, path, payload):
    monkeypatch.setattr("app.neural_available", lambda: False)
    monkeypatch.setattr("lab.neural_available", lambda: False)
    response = app.test_client().post(path, json=payload)
    assert response.status_code == 400
    assert "PyTorch" in response.json["error"]


def test_chat_falls_back_when_groq_fails(monkeypatch):
    def unavailable(**kwargs):
        raise RuntimeError("Servicio simulado en prueba")

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr("groq.Groq", unavailable)
    response = app.test_client().post(
        "/api/chat", json={"message": "¿Por qué se mueven distinto Nasdaq y S&P 500?"}
    )
    assert response.status_code == 200
    assert response.json["mode"] == "local"
    assert len(response.json["market_data"]) == 2
    assert "Groq no respondió" in response.json["notice"]


def test_groq_can_explain_the_kambia_tool_result(monkeypatch):
    from groq.types.chat import ChatCompletionMessage

    def complete(**kwargs):
        assert kwargs["model"] == "openai/gpt-oss-120b"
        last = kwargs["messages"][-1]
        if last["role"] == "tool":
            result = json.loads(last["content"])
            assert result["activo_id"] == "USDPEN"
            assert "reasoning" not in kwargs["messages"][-2]
            message = ChatCompletionMessage(
                role="assistant", content=result["decision_kambia"]
            )
        else:
            message = ChatCompletionMessage(
                role="assistant",
                reasoning="Este campo no pertenece al historial que se reenvía.",
                tool_calls=[
                    {
                        "id": "call_kambia",
                        "type": "function",
                        "function": {
                            "name": "consultar_modelo_financiero",
                            "arguments": '{"activo_id":"USDPEN"}',
                        },
                    }
                ],
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setattr(
        "groq.Groq",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=complete))
        ),
    )
    response = app.test_client().post(
        "/api/chat", json={"message": "¿Cómo funciona la regresión para KambIA?"}
    )
    assert response.status_code == 200
    assert response.json["mode"] == "groq"
    assert response.json["reply"] == response.json["market_data"][0]["decision_kambia"]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("¿A cuánto está el dólar ahora mismo en el mercado?", "Solo tengo cierres históricos"),
        ("¿A cuánto está el dólar hoy?", "Solo tengo cierres históricos"),
        ("Dólar hoy", "Solo tengo cierres históricos"),
        ("¿De dónde salen tus datos?", "descargados con yfinance"),
        ("¿Usas Bloomberg?", "Yahoo Finance"),
    ],
)
def test_source_and_live_questions_are_grounded_before_groq(monkeypatch, message, expected):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    response = app.test_client().post("/api/chat", json={"message": message})
    assert response.status_code == 200
    assert expected in response.json["reply"]
    asset = "USDPEN" if "dólar" in message.lower() else "IXIC"
    assert display_date(load_series(asset)[2]["last_date"]) in response.json["reply"]
    assert response.json["market_data"] == []
    assert response.json["mode"] == "local"


def test_direct_comparison_keeps_real_units_and_short_text(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    response = app.test_client().post(
        "/api/chat", json={"message": "Compara Nasdaq y S&P 500"}
    )
    assert response.status_code == 200
    assert response.json["mode"] == "local"
    assert len(response.json["reply"].split()) <= 48
    assert response.json["reply"].count("puntos") == 2
    assert "USD" not in response.json["reply"]
    assert {a["activo_id"] for a in response.json["market_data"]} == {"IXIC", "GSPC"}


def test_historical_dollar_close_uses_usdpen_not_the_selected_index(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    response = app.test_client().post(
        "/api/chat", json={"message": "¿Cuál fue el último cierre del dólar?"}
    )
    (asset,) = response.json["market_data"]
    assert asset["activo_id"] == "USDPEN"
    assert f"S/ {asset['ultimo_cierre']:.4f} por dólar" in response.json["reply"]
    assert "estimación" not in response.json["reply"]


def test_chat_only_mentions_mae_when_requested(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    response = app.test_client().post(
        "/api/chat", json={"message": "¿Cuál fue el MAE para el Nasdaq?"}
    )
    (asset,) = response.json["market_data"]
    assert f"MAE de {asset['mae_prueba']:.2f} puntos" in response.json["reply"]


def test_groq_long_answer_has_a_short_fallback(monkeypatch):
    reply = SimpleNamespace(content="palabra " * 60, tool_calls=None)
    completion = SimpleNamespace(choices=[SimpleNamespace(message=reply)])
    completions = SimpleNamespace(create=lambda **kwargs: completion)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        "groq.Groq", lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=completions))
    )
    response = app.test_client().post(
        "/api/chat", json={"message": "¿Qué puedes hacer?"}
    )
    assert response.status_code == 200
    assert response.json["mode"] == "local"
    assert len(response.json["reply"].split()) <= 48


@pytest.mark.parametrize(
    ("message", "asset_id", "currency", "inverse"),
    [
        ("¿Compro dólares o espero?", "USDPEN", "dólares", False),
        ("¿Debería comprar dólares hoy o esperar?", "USDPEN", "dólares", False),
        ("¿Compro euros con dólares?", "EURUSD", "euros", False),
        ("¿Compro dólares con euros?", "EURUSD", "dólares", True),
        ("¿Mejor cambiar dólares a soles?", "USDPEN", "soles", True),
    ],
)
def test_currency_purchase_answers_before_statistics(
    monkeypatch, message, asset_id, currency, inverse
):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    r = app.test_client().post("/api/chat", json={"message": message})
    assert r.status_code == 200
    (asset,) = r.json["market_data"]
    assert asset["activo_id"] == asset_id
    close, forecast = asset["ultimo_cierre"], asset["proyeccion"]
    if inverse:
        close, forecast = forecast, close
    expected = "Comprar" if forecast >= close else "Esperar"
    assert asset["decision_compra"] == {"accion": expected, "moneda": currency}
    assert r.json["reply"].startswith(
        "Habría comprado" if expected == "Comprar" else "Habría esperado"
    )
    assert f"{asset['ultimo_cierre']:.4f}" not in r.json["reply"]
    assert len(r.json["reply"].split()) <= 38
    if "hoy" in message:
        assert "cotización actual" in r.json["reply"]


def test_currency_purchase_asks_for_the_missing_currency_and_uses_the_reply(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = app.test_client()
    message = "¿Compro euros o espero?"
    first = client.post("/api/chat", json={"message": message}).json
    assert first["market_data"] == []
    assert first["reply"] == "¿Con qué moneda vas a comprar euros?"
    history = [
        {"role": "user", "content": message},
        {"role": "assistant", "content": first["reply"]},
    ]
    second = client.post(
        "/api/chat", json={"message": "Con dólares", "history": history}
    ).json
    assert second["market_data"][0]["activo_id"] == "EURUSD"
    assert second["market_data"][0]["decision_compra"]["moneda"] == "euros"
    why = client.post(
        "/api/chat",
        json={"message": "¿Y por qué?", "history": history + [{"role": "user", "content": "Con dólares"}]},
    ).json
    assert why["reply"].startswith("Se esperaba que el euro")


@pytest.mark.parametrize("message", ["¿Compro euros con soles?", "¿Compro dólares canadienses?"])
def test_currency_purchase_with_unsupported_pair_never_substitutes_another(monkeypatch, message):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    r = app.test_client().post("/api/chat", json={"message": message})
    assert r.status_code == 200
    assert r.json["market_data"] == []
    assert "dólar/sol" in r.json["reply"]
    assert "euro/dólar" in r.json["reply"]


def test_currency_purchase_with_same_currency_asks_what_to_receive():
    r = app.test_client().post(
        "/api/chat", json={"message": "¿Compro dólares con dólares?"}
    )
    assert r.status_code == 200
    assert r.json["market_data"] == []
    assert "¿Qué moneda quieres recibir" in r.json["reply"]


@pytest.mark.parametrize(("extra_messages", "keeps_nasdaq"), [(10, True), (12, False)])
def test_purchase_followup_uses_at_most_twelve_messages(extra_messages, keeps_nasdaq):
    history = [{"role": "user", "content": "¿Debería comprar Nasdaq ahora o esperar?"}]
    history.extend({"role": "assistant", "content": "Seguimos."} for _ in range(extra_messages))
    r = app.test_client().post(
        "/api/chat",
        json={"message": "Con los datos, ¿me sugieres comprar o esperarías?", "history": history},
    )
    assert r.status_code == 200
    if keeps_nasdaq:
        assert r.json["market_data"][0]["activo_id"] == "IXIC"
        assert "Nasdaq" in r.json["reply"]
    else:
        assert r.json["market_data"] == []
        assert "¿Qué moneda" in r.json["reply"]


NASDAQ_TALK = [
    "¿Cómo va el Nasdaq Composite?",
    "Y compro o no",
    "Con la cotización que tienes lo compraría",
    "Ya pero puedo comprarla o no qué me recomiendas",
]


def talk(messages, **extra):
    """Plays the conversation like orbe.js: user and assistant turns plus the last asset."""
    client, history, last_asset, replies = app.test_client(), [], None, []
    for message in messages:
        payload = {"message": message, "history": history[-12:], **extra}
        if last_asset:
            payload["last_asset"] = last_asset
        data = client.post("/api/chat", json=payload).json
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": data["reply"]}]
        if len(data["market_data"]) == 1:
            last_asset = data["market_data"][0]["activo_id"]
        replies.append(data)
    return replies


def test_orbe_remembers_the_asset_and_answers_directly_without_repeating(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    replies = talk(NASDAQ_TALK)
    texts = [r["reply"] for r in replies]
    nasdaq = replies[0]["market_data"][0]
    expected = "compraría" if nasdaq["proyeccion"] >= nasdaq["ultimo_cierre"] else "esperaría"
    for previous, current in zip(texts, texts[1:]):
        assert current != previous
    for r in replies[1:]:
        assert r["market_data"][0]["activo_id"] == "IXIC"
        assert "Nasdaq" in r["reply"]
        assert expected in r["reply"].lower()
        assert r["market_data"][0]["decision_compra"]["accion"] in ("Comprar", "Esperar")
        assert len(r["reply"].split()) <= 38
    assert "viernes 27" in texts[1]
    assert sum("no es cotización en vivo ni recomendación" in t for t in texts) == 1


def test_orbe_keeps_the_topic_when_switching_asset(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    *_, euro = talk(NASDAQ_TALK[:2] + ["¿Y el euro?"])
    (asset,) = euro["market_data"]
    assert asset["activo_id"] == "EURUSD"
    assert asset["decision_compra"]["moneda"] == "euros"
    assert re.search(r"compr|esper", euro["reply"], re.I)


def test_orbe_remembers_the_asset_from_the_frontend_hint(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    r = app.test_client().post(
        "/api/chat", json={"message": "¿Qué me recomiendas?", "last_asset": "DJI"}
    ).json
    assert r["market_data"][0]["activo_id"] == "DJI"
    assert re.search(r"compraría|esperaría", r["reply"])


def test_groq_receives_history_for_purchase_followups(monkeypatch):
    from groq.types.chat import ChatCompletionMessage

    seen = []

    def complete(**kwargs):
        seen.append(kwargs["messages"])
        facts = kwargs["messages"][0]["content"]
        action = "esperaría" if "dice esperar" in facts else "compraría"
        message = ChatCompletionMessage(
            role="assistant", content=f"Con el corte del viernes 27, {action} el Nasdaq. Turno {len(seen)}."
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr("groq.Groq", lambda **kwargs: client)
    history = [
        {"role": "user", "content": "¿Cómo va el Nasdaq Composite?"},
        {"role": "assistant", "content": "Nasdaq Composite cerró en 20,000 puntos."},
    ]
    r = app.test_client().post("/api/chat", json={"message": "Y compro o no", "history": history}).json
    assert r["mode"] == "groq"
    assert r["market_data"][0]["activo_id"] == "IXIC"
    roles = [m["role"] for m in seen[-1]]
    assert roles == ["system", "user", "assistant", "user"]
    assert "Nasdaq Composite" in seen[-1][0]["content"]


def test_speech_misspellings_resolve_to_assets():
    from app import mentioned_assets, normalize_speech

    for heard in ("Qué tal sobre el Nard Dak", "me refería a Nardaq", "y el nasdak", "nas dak", "Nasdaq"):
        assert mentioned_assets(normalize_speech(heard)) == ["IXIC"], heard
    assert mentioned_assets(normalize_speech("cómo va el ese pe 500")) == ["GSPC"]
    assert mentioned_assets(normalize_speech("y el dau jones")) == ["DJI"]
    assert normalize_speech("compro dólares o espero") == "compro dólares o espero"
