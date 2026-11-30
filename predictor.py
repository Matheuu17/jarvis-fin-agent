"""Stable interface for Jarvis tools, backed by the same evaluated experiment."""

from lab import ASSETS, buy_now, experiment

ACTIVOS_INFO = ASSETS


def analizar_activo(
    activo_id="IXIC", umbral_pct=0.25, method="linear", window=20, depth=4
):
    if not isinstance(activo_id, str) or activo_id not in ASSETS:
        raise ValueError("Activo no disponible.")
    if not isinstance(umbral_pct, (int, float)) or not 0 <= umbral_pct <= 10:
        raise ValueError("Umbral fuera de rango.")
    if method not in ("base", "linear", "tree", "lstm"):
        raise ValueError("Técnica no disponible.")
    r = experiment(activo_id, window=window, depth=depth, include_lstm=method == "lstm")
    row = next(x for x in r["rows"] if x["id"] == method)
    variation = row["variation_pct"]
    result = {
        "activo_id": activo_id,
        "activo": r["name"],
        "ticker": r["ticker"],
        "ultimo_cierre": r["last_close"],
        "proyeccion": row["next_close"],
        "variacion_pct": variation,
        "senal": "ALZA"
        if variation > umbral_pct
        else "BAJA"
        if variation < -umbral_pct
        else "ESTABLE",
        "decimales": r["decimals"],
        "unidad": r["unit"],
        "fecha_datos": r["as_of"],
        "tecnica": row["name"],
        "tecnica_id": method,
        "mae_prueba": row["mae"],
        "mejor_tecnica_prueba": next(
            x["name"] for x in r["rows"] if x["id"] == r["winner"]
        ),
        "nota": "Proyección experimental a partir de una captura histórica; no es una cotización en vivo ni una recomendación de inversión.",
    }
    if activo_id == "USDPEN":
        result["decision_kambia"] = (
            "Comprar hoy" if buy_now(row["next_close"], r["last_close"]) else "Esperar"
        )
    return result
