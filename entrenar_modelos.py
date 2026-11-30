"""Evaluate fresh models with exactly the application's protocol; save a report."""

import argparse
import json
from pathlib import Path

from lab import experiment

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", default="IXIC")
    parser.add_argument("--lstm", action="store_true")
    parser.add_argument("--output", default="evaluacion.json")
    args = parser.parse_args()
    result = experiment(args.asset, include_lstm=args.lstm)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(
        f"Reporte reproducible guardado en {args.output}; las métricas corresponden a los modelos evaluados."
    )
