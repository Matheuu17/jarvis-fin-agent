"""Reproducible chronological experiments. No remote calls or pickles at inference."""

import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "IXIC": {
        "name": "Nasdaq Composite",
        "ticker": "^IXIC",
        "unit": "puntos",
        "decimals": 2,
    },
    "GSPC": {"name": "S&P 500", "ticker": "^GSPC", "unit": "puntos", "decimals": 2},
    "DJI": {"name": "Dow Jones", "ticker": "^DJI", "unit": "puntos", "decimals": 2},
    "EURUSD": {
        "name": "Euro / dólar",
        "ticker": "EURUSD=X",
        "unit": "USD por EUR",
        "decimals": 4,
    },
    "USDPEN": {
        "name": "Dólar / sol",
        "ticker": "PEN=X",
        "unit": "PEN por USD",
        "decimals": 4,
    },
}
METHODS = {
    "base": "Último cierre",
    "linear": "Regresión lineal",
    "tree": "Árbol de decisión",
    "lstm": "LSTM",
}
LOCK = RLock()


@lru_cache(maxsize=5)
def load_series(asset):
    if not isinstance(asset, str) or asset not in ASSETS:
        raise ValueError("Selecciona un activo disponible.")
    p = ROOT / "data" / f"{asset}.csv"
    if not p.exists():
        raise ValueError(
            "No hay datos para este activo. Ejecuta scripts/actualizar_datos.py."
        )
    df = pd.read_csv(p)
    if not {"date", "close"} <= set(df):
        raise ValueError("El archivo de datos no tiene fecha y cierre.")
    dates = pd.to_datetime(df.date, errors="raise")
    values = pd.to_numeric(df.close, errors="raise").to_numpy(dtype=float)
    if len(values) < 160 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("El histórico contiene datos insuficientes o inválidos.")
    if not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError("Las fechas deben estar ordenadas y no repetirse.")
    meta = json.loads((ROOT / "data/manifest.json").read_text())[asset]
    if snapshot_sha256(p.read_bytes()) != meta["sha256"]:
        raise ValueError(
            "El histórico cambió: actualiza su manifiesto antes de evaluar."
        )
    return df.date.astype(str).tolist(), values, meta


def sequences(values, window):
    """X[i] ends strictly before y[i]; no future values in the feature window."""
    return np.array(
        [values[i - window : i] for i in range(window, len(values))]
    ), values[window:].copy()


def folds(n):
    edges = np.linspace(int(n * 0.60), n, 4, dtype=int)
    return [
        (np.arange(end), np.arange(end, next_end))
        for end, next_end in zip(edges[:-1], edges[1:])
    ]


def snapshot_sha256(content: bytes) -> str:
    normalized = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def neural_available():
    return importlib.util.find_spec("torch") is not None


class NeuralModel:
    def __init__(self):
        try:
            import torch
            from torch import nn
        except (ImportError, OSError) as error:
            raise ValueError(
                "LSTM requiere una instalación funcional de PyTorch."
            ) from error

        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.torch = torch

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(1, 32, 2, batch_first=True)
                self.fc = nn.Linear(32, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])

        self.net = Net()
        self.sx = StandardScaler()
        self.sy = StandardScaler()

    def fit(self, x, y):
        t = self.torch
        xx = t.tensor(self.sx.fit_transform(x), dtype=t.float32).unsqueeze(-1)
        yy = t.tensor(self.sy.fit_transform(y.reshape(-1, 1)), dtype=t.float32)
        optimizer = t.optim.Adam(self.net.parameters(), lr=0.005)
        self.net.train()
        for _ in range(40):
            optimizer.zero_grad()
            loss = t.nn.functional.mse_loss(self.net(xx), yy)
            loss.backward()
            optimizer.step()
        self.net.eval()
        return self

    def predict(self, x):
        t = self.torch
        with t.no_grad():
            y = self.net(
                t.tensor(self.sx.transform(x), dtype=t.float32).unsqueeze(-1)
            ).numpy()
        return self.sy.inverse_transform(y).ravel()


def model_for(key, depth):
    if key == "linear":
        return make_pipeline(StandardScaler(), LinearRegression())
    if key == "tree":
        return DecisionTreeRegressor(
            max_depth=depth, min_samples_leaf=8, random_state=7
        )
    if key == "lstm":
        return NeuralModel()
    raise ValueError("Técnica no disponible.")


def metrics(y, p, previous):
    residual = y - p
    return {
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "direction_accuracy": float(
            (np.sign(y - previous) == np.sign(p - previous)).mean() * 100
        ),
    }


def experiment(asset="IXIC", window=20, depth=4, include_lstm=False):
    if not isinstance(asset, str) or asset not in ASSETS:
        raise ValueError("Activo no disponible.")
    if type(window) is not int or window not in (5, 10, 20, 29):
        raise ValueError("La ventana debe ser 5, 10, 20 o 29 sesiones.")
    if type(depth) is not int or not 2 <= depth <= 8:
        raise ValueError("La profundidad debe estar entre 2 y 8.")
    if type(include_lstm) is not bool:
        raise ValueError("La opción LSTM debe ser verdadera o falsa.")
    if include_lstm and not neural_available():
        raise ValueError("LSTM requiere el extra neural (PyTorch).")
    with LOCK:
        return _experiment(asset, window, depth, include_lstm)


@lru_cache(maxsize=24)
def _experiment(asset, window, depth, include_lstm):
    dates, values, meta = load_series(asset)
    x, y = sequences(values, window)
    parts = folds(len(y))
    test_idx = np.concatenate([b for _, b in parts])
    methods = ["base", "linear", "tree"] + (["lstm"] if include_lstm else [])
    rows = []
    predictions = {}
    fold_details = []
    for train, test in parts:
        fold_details.append(
            {
                "train_start": dates[window],
                "train_end": dates[window + train[-1]],
                "test_start": dates[window + test[0]],
                "test_end": dates[window + test[-1]],
                "train_n": len(train),
                "test_n": len(test),
            }
        )
    for key in methods:
        chunks = []
        scores = []
        start = perf_counter()
        for train, test in parts:
            pred = (
                x[test, -1]
                if key == "base"
                else model_for(key, depth).fit(x[train], y[train]).predict(x[test])
            )
            if not np.isfinite(pred).all():
                raise ValueError("La técnica produjo valores no finitos.")
            chunks.extend(pred.tolist())
            scores.append(metrics(y[test], pred, x[test, -1]))
        eval_ms = (perf_counter() - start) * 1000
        p = np.array(chunks)
        predictions[key] = p
        score = metrics(y[test_idx], p, x[test_idx, -1])
        start = perf_counter()
        next_value = (
            float(values[-1])
            if key == "base"
            else float(
                model_for(key, depth)
                .fit(x, y)
                .predict(values[-window:].reshape(1, -1))[0]
            )
        )
        rows.append(
            {
                "id": key,
                "name": METHODS[key],
                **score,
                "evaluation_ms": eval_ms,
                "refit_ms": (perf_counter() - start) * 1000,
                "folds": scores,
                "next_close": next_value,
                "variation_pct": (next_value / values[-1] - 1) * 100,
            }
        )
    base_mae = rows[0]["mae"]
    for row in rows:
        row["improvement_pct"] = (1 - row["mae"] / base_mae) * 100 if base_mae else None
    winner = min(rows, key=lambda row: row["mae"])["id"]
    # Raw points are returned, not decorative data or smoothed predictions.
    points = [
        {
            "date": dates[window + i],
            "actual": float(y[i]),
            **{key: float(predictions[key][j]) for key in methods},
        }
        for j, i in enumerate(test_idx)
    ]
    return {
        "asset": asset,
        **ASSETS[asset],
        "source": meta,
        "window": window,
        "depth": depth,
        "seed": 7,
        "n": len(values),
        "test_n": len(test_idx),
        "folds": fold_details,
        "rows": rows,
        "winner": winner,
        "last_close": float(values[-1]),
        "as_of": dates[-1],
        "test_start": points[0]["date"],
        "points": points,
        "history": [{"date": d, "close": float(v)} for d, v in zip(dates, values)],
        "protocol": "Tres bloques cronológicos con entrenamiento creciente. Cada cierre se predice usando únicamente cierres anteriores. Los parámetros se fijan antes de evaluar. La siguiente proyección se reentrena con todo el histórico y no cuenta como resultado de prueba.",
    }


def buy_now(forecast, close):
    return forecast >= close


def invoice_experiment(result, amount=10000, deadline=10, spread_pct=0.1):
    if result["asset"] != "USDPEN":
        raise ValueError("El simulador de facturas usa dólar/sol.")
    if not np.isfinite(amount) or not 100 <= amount <= 1_000_000:
        raise ValueError("El monto debe estar entre US$ 100 y US$ 1 000 000.")
    if type(deadline) is not int or not 2 <= deadline <= 20:
        raise ValueError("El plazo debe estar entre 2 y 20 sesiones.")
    if not np.isfinite(spread_pct) or not 0 <= spread_pct <= 5:
        raise ValueError("El costo de cambio debe estar entre 0 y 5 %.")
    history = result["history"]
    start = (
        next(i for i, p in enumerate(history) if p["date"] == result["test_start"]) - 1
    )
    methods = [r["id"] for r in result["rows"]]
    pred = {p["date"]: p for p in result["points"]}
    invoices = []
    for a in range(start, len(history) - deadline + 1, deadline):
        end = a + deadline - 1
        first = history[a]
        cost_base = amount * first["close"] * (1 + spread_pct / 100)
        decisions = {}
        for key in methods:
            buy = a
            if key != "base":
                buy = end
                for j in range(a, end):
                    forecast = pred[history[j + 1]["date"]][key]
                    if buy_now(forecast, history[j]["close"]):
                        buy = j
                        break
            cost = amount * history[buy]["close"] * (1 + spread_pct / 100)
            decisions[key] = {
                "date": history[buy]["date"],
                "cost_pen": cost,
                "savings_pen": cost_base - cost,
                "wait_sessions": buy - a,
            }
        invoices.append(
            {
                "start": first["date"],
                "due": history[end]["date"],
                "decisions": decisions,
            }
        )
    rows = []
    for key in methods:
        vals = [i["decisions"][key] for i in invoices]
        s = np.array([v["savings_pen"] for v in vals])
        rows.append(
            {
                "id": key,
                "name": METHODS[key],
                "mean_cost_pen": float(np.mean([v["cost_pen"] for v in vals])),
                "mean_savings_pen": float(s.mean()),
                "worst_savings_pen": float(s.min()),
                "wins": int((s > 1e-8).sum()),
                "losses": int((s < -1e-8).sum()),
                "ties": int((abs(s) <= 1e-8).sum()),
            }
        )
    return {
        "amount": amount,
        "deadline": deadline,
        "spread_pct": spread_pct,
        "count": len(invoices),
        "rows": rows,
        "invoices": invoices,
        "rule": "Base: comprar al recibir la factura. Técnicas: comprar si el próximo cierre pronosticado es mayor o igual al cierre conocido; si no, esperar hasta el vencimiento. Facturas sin solapamiento; plazo en sesiones disponibles, no días calendario. La simulación usa cierres históricos, no cotizaciones ejecutables.",
    }
