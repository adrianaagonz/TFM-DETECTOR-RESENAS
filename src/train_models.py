"""
Entrega 3 · Experimentos de Machine Learning sobre la capa Gold de la entrega 2.

Uso (desde la raíz del repositorio, después de `python src/pipeline.py`):
    python src/train_models.py

Qué hace:
  1. Lee data/gold/reviews_gold.csv y data/gold/model_columns.json (solo usa las columnas
     de entrada permitidas; el resto sirve para particionar o analizar).
  2. Compara una referencia trivial, un baseline interpretable con las 11 señales lingüísticas
     y varias alternativas sobre el texto (TF-IDF + Naive Bayes, regresión logística, SVM).
  3. Evalúa con validación cruzada anidada por hotel: en cada vuelta se prueban 4 hoteles que
     el modelo no ha visto, y los hiperparámetros se eligen solo con los hoteles de
     entrenamiento. Todas las métricas son fuera de entrenamiento.
  4. Comprueba el modelo elegido en las particiones fijas de la entrega 2 (split_hotel y
     split_random), hace un análisis de errores y guarda el modelo final y un ejemplo de la
     salida que consumirá el frontal.

Salidas: results/ (tablas, figuras y ejemplo de salida) y models/modelo_final.joblib.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import mask_business, masked_text_col, text_col  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "gold"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figuras"
MODELS = ROOT / "models"
SEED = 42
N_BOOT = 1000
FINAL = "tfidf_lr_sin_hotel"     # modelo elegido (ver docs/entregas/03_machine_learning.md)
BANDS = [(0, 40, "baja"), (40, 70, "media"), (70, 101, "alta")]   # fijadas antes de evaluar

BLUE, GREY, TEXT = "#257de0", "#b5b5b5", "#191919"


# --------------------------------------------------------------------------- datos
def load_gold() -> tuple[pd.DataFrame, dict]:
    gold_path, cols_path = GOLD / "reviews_gold.csv", GOLD / "model_columns.json"
    if not gold_path.exists():
        sys.exit("No encuentro data/gold/reviews_gold.csv: ejecuta antes `python src/pipeline.py`.")
    g = pd.read_csv(gold_path)
    cols = json.loads(cols_path.read_text())
    # Comprobaciones de continuidad con la entrega 2: si fallan, el script se detiene.
    assert "fake_type" not in cols["entrada_texto"] + cols["entrada_numerica"], "fuga de etiqueta"
    assert g["text"].str.lower().is_unique, "hay textos repetidos en Gold"
    assert (g.groupby("hotel")["group_fold"].nunique() == 1).all(), "un hotel está en dos folds"
    return g, cols


# --------------------------------------------------------------------------- modelos
def build_models(numeric: list[str]) -> dict[str, tuple[str, Pipeline, dict]]:
    """nombre -> (descripción, pipeline, rejilla de hiperparámetros). Todo el preprocesado
    (vocabulario TF-IDF, escalado) va dentro del pipeline, así que se ajusta solo con los
    datos de entrenamiento de cada vuelta."""
    tfidf = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    pick_text = FunctionTransformer(text_col)
    signals = ColumnTransformer([("num", StandardScaler(), numeric)])
    c_grid = [0.1, 0.3, 1, 3, 10, 30, 100]
    return {
        "mayoritaria": ("Referencia trivial: siempre la clase más frecuente",
                        Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]), {}),
        "senales_lr": ("Baseline: 11 señales lingüísticas + regresión logística",
                       Pipeline([("sig", signals), ("clf", LogisticRegression(max_iter=2000))]),
                       {"clf__C": c_grid}),
        "tfidf_nb": ("TF-IDF (palabras y bigramas) + Naive Bayes",
                     Pipeline([("txt", pick_text), ("tfidf", TfidfVectorizer(**tfidf)),
                               ("clf", MultinomialNB())]),
                     {"clf__alpha": [0.1, 0.3, 1.0, 3.0]}),
        "tfidf_lr": ("TF-IDF (palabras y bigramas) + regresión logística",
                     Pipeline([("txt", pick_text), ("tfidf", TfidfVectorizer(**tfidf)),
                               ("clf", LogisticRegression(max_iter=4000))]),
                     {"clf__C": c_grid}),
        "tfidf_lr_sin_hotel": ("TF-IDF + regresión logística, con el nombre del hotel sustituido por 'hotelname'",
                               Pipeline([("txt", FunctionTransformer(masked_text_col)),
                                         ("tfidf", TfidfVectorizer(**tfidf)),
                                         ("clf", LogisticRegression(max_iter=4000))]),
                               {"clf__C": c_grid}),
        "tfidf_svm": ("TF-IDF (palabras y bigramas) + SVM lineal",
                      Pipeline([("txt", pick_text), ("tfidf", TfidfVectorizer(**tfidf)),
                                ("clf", LinearSVC())]),
                      {"clf__C": [0.03, 0.1, 0.3, 1, 3]}),
        "tfidf_senales_lr": ("TF-IDF + 11 señales + regresión logística",
                             Pipeline([("feat", ColumnTransformer([
                                 ("tfidf", TfidfVectorizer(**tfidf), "text"),
                                 ("num", StandardScaler(), numeric)])),
                                 ("clf", LogisticRegression(max_iter=4000))]),
                             {"clf__C": c_grid}),
    }


def scores_of(model, X) -> np.ndarray:
    """Puntuación continua: probabilidad si el modelo la da; si no (SVM), la distancia al margen."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def fit_tuned(pipe, grid, X, y, groups):
    """Ajusta el pipeline eligiendo hiperparámetros con validación cruzada interna por hotel."""
    if not grid:
        return clone(pipe).fit(X, y), {}
    n_inner = min(4, groups.nunique())
    gs = GridSearchCV(clone(pipe), grid, scoring="roc_auc", cv=GroupKFold(n_splits=n_inner),
                      n_jobs=-1, refit=True)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_


def nested_cv(pipe, grid, g: pd.DataFrame, y: np.ndarray):
    """Validación cruzada anidada. Vuelta externa: group_fold de la entrega 2 (5 grupos de 4
    hoteles). Devuelve puntuaciones y predicciones fuera de entrenamiento para las 1.594 filas."""
    score = np.zeros(len(g))
    pred = np.zeros(len(g), dtype=int)
    per_fold, params = [], []
    for k in sorted(g["group_fold"].unique()):
        te = (g["group_fold"] == k).to_numpy()
        model, best = fit_tuned(pipe, grid, g[~te], y[~te], g.loc[~te, "hotel"])
        score[te] = scores_of(model, g[te])
        pred[te] = model.predict(g[te])
        per_fold.append(metrics(y[te], pred[te], score[te]))
        params.append(best)
    return score, pred, pd.DataFrame(per_fold), params


# --------------------------------------------------------------------------- métricas
def metrics(y, pred, score, is_proba=True) -> dict:
    m = {"accuracy": accuracy_score(y, pred),
         "precision": precision_score(y, pred, zero_division=0),
         "recall": recall_score(y, pred, zero_division=0),
         "f1": f1_score(y, pred, zero_division=0),
         "roc_auc": roc_auc_score(y, score) if len(set(y)) > 1 else np.nan}
    if is_proba and score.min() >= 0 and score.max() <= 1:
        m["brier"] = brier_score_loss(y, score)
    return m


def bootstrap_ci(y, pred, score, rng) -> dict:
    """IC 95 % por bootstrap de las reseñas (1.000 remuestreos)."""
    n, f1s, aucs = len(y), [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        f1s.append(f1_score(y[i], pred[i], zero_division=0))
        aucs.append(roc_auc_score(y[i], score[i]) if len(set(y[i])) > 1 else np.nan)
    q = lambda a: np.nanpercentile(a, [2.5, 97.5]).round(3).tolist()
    return {"f1_ic95": q(f1s), "roc_auc_ic95": q(aucs)}


def mcnemar(y, pred_a, pred_b) -> float:
    """Prueba exacta de McNemar: ¿aciertan A y B en reseñas distintas más de lo esperable por azar?"""
    a_ok, b_ok = pred_a == y, pred_b == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    return 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue


def band_of(score_0_100: float) -> str:
    return next(name for lo, hi, name in BANDS if lo <= score_0_100 < hi)


# --------------------------------------------------------------------------- figuras
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_comparison(table: pd.DataFrame):
    t = table.sort_values("roc_auc")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = [BLUE if n == FINAL else GREY for n in t.index]
    ax.barh(t.index, t["roc_auc"], color=colors, height=0.6)
    lo = t["roc_auc"] - t["roc_auc_ic95"].map(lambda x: x[0])
    hi = t["roc_auc_ic95"].map(lambda x: x[1]) - t["roc_auc"]
    ax.errorbar(t["roc_auc"], t.index, xerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    for i, v in enumerate(t["roc_auc"]):
        ax.text(v + 0.03, i, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0.4, 1.05)
    ax.axvline(0.5, color=GREY, linewidth=1, linestyle="--")
    ax.set_xlabel("ROC-AUC fuera de entrenamiento (CV por hotel, IC 95 %)", color=TEXT, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGS / "comparacion_modelos.png", dpi=150)
    plt.close(fig)


def fig_confusion(cm: np.ndarray):
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    labels = ["veraz (0)", "engañosa (1)"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicción", color=TEXT)
    ax.set_ylabel("Etiqueta del corpus", color=TEXT)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else TEXT)
    fig.tight_layout()
    fig.savefig(FIGS / "matriz_confusion.png", dpi=150)
    plt.close(fig)


def fig_calibration(y, p):
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    df = pd.DataFrame({"b": idx, "y": y, "p": p}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1)
    ax.plot(df["p"], df["y"], color=BLUE, linewidth=2, marker="o", markersize=6)
    ax.set_xlabel("Puntuación media del modelo", color=TEXT, fontsize=9)
    ax.set_ylabel("Proporción real de engañosas", color=TEXT, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    style(ax)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIGS / "calibracion.png", dpi=150)
    plt.close(fig)


def fig_terms(terms: pd.DataFrame):
    t = pd.concat([terms.head(12), terms.tail(12)]).sort_values("peso")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    colors = [BLUE if w > 0 else GREY for w in t["peso"]]
    ax.barh(t["termino"], t["peso"], color=colors, height=0.65)
    ax.axvline(0, color=TEXT, linewidth=0.8)
    ax.set_xlabel("Peso en el modelo (positivo = más semejanza con reseñas engañosas)", color=TEXT, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGS / "terminos_mas_influyentes.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- explicación
def explain(model: Pipeline, text: str, k: int = 3) -> dict:
    """Términos de la reseña que más empujan la puntuación en cada sentido (contribución = tf-idf · peso)."""
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform(model.named_steps["txt"].transform(pd.DataFrame({"text": [text]})))
    contrib = x.multiply(clf.coef_[0]).tocsr()
    vocab = vec.get_feature_names_out()
    order = np.argsort(contrib.data)
    item = lambda i: {"termino": vocab[contrib.indices[i]], "contribucion": round(float(contrib.data[i]), 3)}
    return {"suben_la_puntuacion": [item(i) for i in order[::-1][:k] if contrib.data[i] > 0],
            "bajan_la_puntuacion": [item(i) for i in order[:k] if contrib.data[i] < 0]}


def product_output(model: Pipeline, review_id: str, text: str, business_name: str = "") -> dict:
    """Salida que consumirá el frontal para una reseña."""
    text = mask_business(text, business_name)
    p = float(model.predict_proba(pd.DataFrame({"text": [text]}))[0, 1])
    s = int(round(100 * p))
    return {"review_id": review_id,
            "puntuacion_semejanza": s,
            "banda": band_of(s),
            "senales_principales": explain(model, text),  # palabras de la reseña
            "modelo": "TF-IDF + regresión logística (entrega 3)",
            "aviso": "Semejanza con reseñas etiquetadas como engañosas en un corpus académico de hoteles. "
                     "No demuestra fraude: sirve para priorizar una revisión humana."}


# --------------------------------------------------------------------------- main
def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    g, cols = load_gold()
    numeric = cols["entrada_numerica"]
    y = g[cols["objetivo"]].to_numpy()
    print(f"[datos] Gold: {len(g):,} reseñas, {int(y.sum())} engañosas, {len(y) - int(y.sum())} veraces, "
          f"{g['hotel'].nunique()} hoteles · scikit-learn {sklearn.__version__}")

    # 1) Comparación con validación cruzada anidada por hotel ------------------------------
    models = build_models(numeric)
    rows, oof, fold_tables, chosen_params = {}, {}, [], {}
    for name, (desc, pipe, grid) in models.items():
        score, pred, per_fold, params = nested_cv(pipe, grid, g, y)
        oof[name] = (score, pred)
        is_proba = name != "tfidf_svm"
        m = metrics(y, pred, score, is_proba)
        m.update(bootstrap_ci(y, pred, score, rng))
        m["roc_auc_sd_folds"] = per_fold["roc_auc"].std()
        m["f1_sd_folds"] = per_fold["f1"].std()
        m["descripcion"] = desc
        rows[name] = m
        chosen_params[name] = params
        per_fold.insert(0, "modelo", name)
        per_fold.insert(1, "group_fold", sorted(g["group_fold"].unique()))
        fold_tables.append(per_fold)
        print(f"[cv] {name:18s} AUC={m['roc_auc']:.3f} F1={m['f1']:.3f} acc={m['accuracy']:.3f}")

    table = pd.DataFrame(rows).T
    base_pred = oof["senales_lr"][1]
    table["p_mcnemar_vs_baseline"] = [mcnemar(y, base_pred, oof[n][1]) for n in table.index]
    table["p_mcnemar_vs_elegido"] = [mcnemar(y, oof[FINAL][1], oof[n][1]) for n in table.index]
    # Diferencia de AUC frente al baseline, con bootstrap emparejado (mismas reseñas en cada remuestreo).
    diffs = {n: [] for n in table.index}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        b = roc_auc_score(y[i], oof["senales_lr"][0][i])
        for n in table.index:
            diffs[n].append(roc_auc_score(y[i], oof[n][0][i]) - b)
    table["dif_auc_vs_baseline_ic95"] = [np.percentile(diffs[n], [2.5, 97.5]).round(3).tolist() for n in table.index]
    out_cols = ["descripcion", "accuracy", "precision", "recall", "f1", "f1_ic95", "f1_sd_folds",
                "roc_auc", "roc_auc_ic95", "roc_auc_sd_folds", "brier", "p_mcnemar_vs_baseline", "p_mcnemar_vs_elegido",
                "dif_auc_vs_baseline_ic95"]
    table = table[out_cols]
    num = ["accuracy", "precision", "recall", "f1", "f1_sd_folds", "roc_auc", "roc_auc_sd_folds", "brier",
           "p_mcnemar_vs_baseline", "p_mcnemar_vs_elegido"]
    table[num] = table[num].astype(float).round(4)   # 4 decimales: evita diferencias de redondeo entre equipos
    table.to_csv(RESULTS / "comparacion_modelos_cv.csv")
    pd.concat(fold_tables).round(4).to_csv(RESULTS / "metricas_por_fold.csv", index=False)
    (RESULTS / "hiperparametros_elegidos.json").write_text(json.dumps(chosen_params, indent=2, default=str))
    fig_comparison(table)

    desc, pipe, grid = models[FINAL]
    pd.DataFrame({n: metrics(y, oof[n][1], oof[n][0]) for n in ("tfidf_lr", FINAL)}).T.round(4).to_csv(
        RESULTS / "sensibilidad_nombre_hotel.csv")

    # 3) Curva de aprendizaje: ¿mejoraría con más datos? (misma CV por hotel) -----------------
    curve = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        aucs = []
        for k in sorted(g["group_fold"].unique()):
            te = (g["group_fold"] == k).to_numpy()
            tr_idx = np.flatnonzero(~te)
            sub = np.sort(np.random.default_rng(SEED + k).permutation(tr_idx)[:int(len(tr_idx) * frac)])
            model, _ = fit_tuned(pipe, grid, g.iloc[sub], y[sub], g.iloc[sub]["hotel"])
            aucs.append(roc_auc_score(y[te], scores_of(model, g[te])))
        curve.append({"fraccion_entrenamiento": frac, "n_aprox": int(len(g) * 0.8 * frac),
                      "roc_auc_medio": np.mean(aucs), "roc_auc_sd": np.std(aucs)})
    pd.DataFrame(curve).round(4).to_csv(RESULTS / "curva_aprendizaje.csv", index=False)

    # 4) Particiones fijas de la entrega 2 ---------------------------------------------------
    holdout = {}
    for split in ("split_hotel", "split_random"):
        for name in ("senales_lr", "tfidf_lr", FINAL):
            _, p, gr = models[name]
            tr = g[split].isin(["train", "val"]).to_numpy()
            te = (g[split] == "test").to_numpy()
            # Hiperparámetros con CV interna por hotel sobre train+val; test solo se usa una vez.
            model, _ = fit_tuned(p, gr, g[tr], y[tr], g.loc[tr, "hotel"])
            holdout[f"{split}:{name}"] = metrics(y[te], model.predict(g[te]), scores_of(model, g[te]))
    pd.DataFrame(holdout).T.round(4).to_csv(RESULTS / "particiones_fijas_test.csv")

    # 5) Análisis de errores del modelo elegido (predicciones fuera de entrenamiento) -------
    s, p = oof[FINAL]
    cm = confusion_matrix(y, p)
    fig_confusion(cm)
    fig_calibration(y, s)
    err = g[["review_id", "hotel", "polarity", "n_words", "pii_flag", "text"]].copy()
    err["y"], err["pred"], err["score"] = y, p, s
    err["acierto"] = (err["y"] == err["pred"]).astype(int)
    err["longitud"] = pd.qcut(err["n_words"], 3, labels=["corta", "media", "larga"])
    err["banda"] = (100 * err["score"]).round().astype(int).map(band_of)

    def group_metrics(col):
        return err.groupby(col, observed=True).apply(lambda d: pd.Series({
            "n": len(d), "accuracy": d["acierto"].mean(),
            "f1": f1_score(d["y"], d["pred"], zero_division=0),
            "roc_auc": roc_auc_score(d["y"], d["score"]) if d["y"].nunique() > 1 else np.nan}),
            include_groups=False).round(3)

    by_group = pd.concat({"polaridad": group_metrics("polarity"), "longitud": group_metrics("longitud"),
                          "hotel": group_metrics("hotel")})
    by_group.to_csv(RESULTS / "errores_por_grupo.csv")
    bands = err.groupby("banda").agg(n=("y", "size"), pct_engañosas=("y", "mean")).reindex(["baja", "media", "alta"])
    bands["pct_resenas"] = bands["n"] / len(err)
    bands.round(3).to_csv(RESULTS / "bandas_puntuacion.csv")

    # Errores más seguros (solo reseñas sin marca de datos personales, extracto corto).
    shown = err[err["pii_flag"] == 0]
    fp = shown[(shown["y"] == 0) & (shown["pred"] == 1)].nlargest(5, "score")
    fn = shown[(shown["y"] == 1) & (shown["pred"] == 0)].nsmallest(5, "score")
    ex = pd.concat([fp.assign(tipo="falso positivo"), fn.assign(tipo="falso negativo")])
    ex["extracto"] = ex["text"].str.slice(0, 220) + "…"
    ex[["tipo", "review_id", "hotel", "polarity", "score", "extracto"]].round(3).to_csv(
        RESULTS / "errores_ejemplos.csv", index=False)

    # 6) Modelo final: se entrena con todo Gold y se guarda con su salida de ejemplo --------
    final_model, final_params = fit_tuned(pipe, grid, g, y, g["hotel"])
    joblib.dump(final_model, MODELS / "modelo_final.joblib")
    vocab = final_model.named_steps["tfidf"].get_feature_names_out()
    coef = final_model.named_steps["clf"].coef_[0]
    terms = pd.DataFrame({"termino": vocab, "peso": coef}).sort_values("peso", ascending=False)
    pd.concat([terms.head(25), terms.tail(25)]).round(4).to_csv(RESULTS / "terminos_mas_influyentes.csv", index=False)
    fig_terms(terms)
    sample = g[g["pii_flag"] == 0].sample(2, random_state=SEED)
    example = [product_output(final_model, r.review_id, r.text) for r in sample.itertuples()]
    (RESULTS / "ejemplo_salida_producto.json").write_text(json.dumps(example, indent=2, ensure_ascii=False))

    summary = {
        "datos": {"filas": len(g), "engañosas": int(y.sum()), "hoteles": int(g["hotel"].nunique())},
        "validacion": "CV anidada por hotel: externa = group_fold (5 x 4 hoteles), interna = GroupKFold(4) por hotel",
        "modelo_elegido": FINAL, "hiperparametros_finales": final_params,
        "cv": table.loc[["mayoritaria", "senales_lr", "tfidf_lr", FINAL]].drop(columns="descripcion").to_dict(orient="index"),
        "matriz_confusion": {"vn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "vp": int(cm[1, 1])},
        "particiones_fijas": holdout, "bandas": BANDS,
        "versiones": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                      "pandas": pd.__version__, "numpy": np.__version__},
    }
    (RESULTS / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    print(f"[final] {FINAL} {final_params} guardado en models/modelo_final.joblib")
    print(f"[final] matriz de confusión (CV): {cm.tolist()}")


if __name__ == "__main__":
    main()
