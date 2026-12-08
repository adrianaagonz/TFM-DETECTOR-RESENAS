"""
Puntúa una reseña con el modelo final de la entrega 3 y escribe la salida que consumirá el frontal.

Uso (desde la raíz del repositorio, después de `python src/train_models.py`):
    python src/predict.py "Texto de la reseña..." --negocio "Nombre del hotel"
"""
import argparse
import json
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_models import MODELS, product_output  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("texto", help="texto de la reseña (en inglés, como el corpus de entrenamiento)")
ap.add_argument("--negocio", default="", help="nombre del negocio reseñado, para sustituirlo por 'hotelname'")
args = ap.parse_args()
model = joblib.load(MODELS / "modelo_final.joblib")
print(json.dumps(product_output(model, "manual", args.texto, args.negocio), indent=2, ensure_ascii=False))
