"""
Prepara los datos del prototipo del frontal (entrega 4).

Escribe en docs/mockup/:
- modelo_web.js: el modelo final (vocabulario TF-IDF, idf y pesos de la regresión logística)
  para que el prototipo puntúe en el navegador, sin servidor, igual que src/predict.py.
- demo_resenas.js: la ficha de demostración, con las reseñas de un hotel del corpus puntuadas
  por un modelo que no ha visto ese hotel (igual que en la validación de la entrega 3). El nombre
  real del hotel se sustituye por uno ficticio, "Lakeview", y solo se usan reseñas sin marca de
  posibles datos personales (pii_flag = 0).

Uso (desde la raíz del repositorio, después de `python src/train_models.py`):
    python src/export_web.py
"""
import json
import re
import sys
from pathlib import Path

import joblib
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import HOTEL_WORDS  # noqa: E402
from train_models import BANDS, FINAL, MODELS, ROOT, band_of, build_models, explain, load_gold  # noqa: E402

OUT = ROOT / "docs" / "mockup"
DEMO_HOTEL = "hilton"          # hotel del corpus que se usa como ficha de demostración
DEMO_NAME = "Lakeview"         # nombre ficticio que se muestra en su lugar


def export_model() -> None:
    model = joblib.load(MODELS / "modelo_final.joblib")
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    terms = vec.get_feature_names_out()
    data = {
        "vocabulario": {t: [round(float(i), 5), round(float(w), 5)]
                        for t, i, w in zip(terms, vec.idf_, clf.coef_[0])},
        "intercepto": round(float(clf.intercept_[0]), 6),
        "nombres_hotel": HOTEL_WORDS,
        "bandas": BANDS,
        "aviso": "Semejanza con reseñas etiquetadas como engañosas en un corpus académico de hoteles. "
                 "No demuestra fraude: sirve para priorizar una revisión humana.",
    }
    (OUT / "modelo_web.js").write_text("window.MODELO = " + json.dumps(data, ensure_ascii=False) + ";\n",
                                       encoding="utf-8")
    print(f"[web] modelo_web.js: {len(terms):,} términos")


def export_demo() -> None:
    g, cols = load_gold()
    pipe = clone(build_models(cols["entrada_numerica"])[FINAL][1]).set_params(clf__C=10)
    fold = g.loc[g["hotel"] == DEMO_HOTEL, "group_fold"].iloc[0]
    train = g[g["group_fold"] != fold]
    model = pipe.fit(train[["text"]], train["is_fake"])       # no ha visto el hotel de la demo
    demo = g[(g["hotel"] == DEMO_HOTEL) & (g["pii_flag"] == 0)].copy()
    demo["score"] = (100 * model.predict_proba(demo[["text"]])[:, 1]).round().astype(int)
    rows = []
    for _, r in demo.sort_values("score", ascending=False).iterrows():
        rows.append({"id": r["review_id"],
                     "texto": re.sub(HOTEL_WORDS, DEMO_NAME, r["text"], flags=re.I),
                     "puntuacion": int(r["score"]),
                     "banda": band_of(r["score"]),
                     "palabras": int(r["n_words"]),
                     "senales": explain(model, r["text"], k=4)})
    (OUT / "demo_resenas.js").write_text(
        "window.DEMO = " + json.dumps({"negocio": f"Hotel {DEMO_NAME} Chicago", "resenas": rows},
                                      ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"[web] demo_resenas.js: {len(rows)} reseñas, "
          f"bandas {demo['score'].map(band_of).value_counts().to_dict()}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    export_model()
    export_demo()
