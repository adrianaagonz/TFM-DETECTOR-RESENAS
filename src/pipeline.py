"""
Pipeline Bronze -> Silver -> Gold para el detector de reseñas manipuladas.

Uso:
    python src/pipeline.py            # ejecuta las tres capas
    python src/pipeline.py --sample   # además guarda data/sample/gold_sample.csv (200 filas)

Fuentes (descargar a mano en data/raw/, ver data/README.md):
  - PRINCIPAL  data/raw/op_spam_v1.4.zip, data/raw/op_spam_v1.4/  o  data/raw/deceptive-opinion.csv
               Deceptive Opinion Spam Corpus (Ott et al., 2011, 2013). Es la fuente con evidencia
               en esta entrega.
  - AMPLIACIÓN data/raw/fake_reviews_dataset.csv  (Salminen et al., 2022). Opcional.
El script usa lo que encuentre.

Qué predice el modelo: la SEMEJANZA de una reseña con las reseñas etiquetadas como engañosas
o generadas en estos corpus. No demuestra fraude ni confirma que una experiencia sea auténtica.
"""
from __future__ import annotations

import argparse
import itertools
import platform
import hashlib
import json
import re
import sys
import unicodedata
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, SILVER, GOLD, SAMPLE = (ROOT / "data" / d for d in ("raw", "silver", "gold", "sample"))
SEED = 42

SALMINEN_FILE = RAW / "fake_reviews_dataset.csv"
OTT_ZIP = RAW / "op_spam_v1.4.zip"           # descarga original de myleott.com
OTT_DIR = RAW / "op_spam_v1.4"               # la misma descarga, ya descomprimida
OTT_KAGGLE = RAW / "deceptive-opinion.csv"   # versión CSV del mismo corpus (Kaggle)

# --------------------------------------------------------------------------- columnas del modelo
TARGET = "is_fake"
# Únicas columnas que pueden entrar al modelo como variables de entrada.
MODEL_TEXT = ["text"]
MODEL_NUMERIC = ["n_chars", "n_words", "avg_word_len", "exclam_ratio", "upper_ratio",
                 "first_person_ratio", "positive_word_ratio", "negative_word_ratio",
                 "superlative_ratio", "affect_polarization", "type_token_ratio"]
# Columnas que NO entran al modelo, con el motivo.
EXCLUDED = {
    "review_id": "identificador, solo trazabilidad",
    "source": "fuente del corpus; se usa para evaluar por separado, no como entrada",
    "domain": "sector (hoteles o categoría de Amazon); partición por entidad y análisis",
    "hotel": "entidad reseñada; se usa para la partición por hotel",
    "polarity": "estratificación y análisis de sesgos",
    "rating": "solo existe en Salminen; en Ott está vacía y separaría las fuentes",
    "fake_type": "se deriva de is_fake: revelaría la respuesta (fuga de etiqueta)",
    "pii_flag": "control de privacidad, no es una señal del texto",
    "split_random": "partición, no es una variable",
    "split_hotel": "partición, no es una variable",
    "group_fold": "partición (validación cruzada por hotel), no es una variable",
}
# La columna 'source' del CSV de Kaggle (MTurk / TripAdvisor / Web) ni siquiera pasa a Silver:
# MTurk equivale a 'engañosa', así que también revelaría la respuesta.


# --------------------------------------------------------------------------- utilidades
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(t: str) -> str:
    """Normaliza unicode y espacios. Quita espacios antes de signos de puntuación,
    un artefacto de formato que puede delatar el origen del texto (fuga de etiqueta)."""
    t = unicodedata.normalize("NFKC", str(t))
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([.,!?;:])", r"\1", t)
    return t


def ott_row(rel_path: str, text: str) -> dict:
    """La etiqueta, la polaridad, el fold y el hotel salen de la ruta del fichero de Ott,
    p. ej. positive_polarity/deceptive_from_mturk/fold1/d_hilton_1.txt"""
    parts = rel_path.lower().split("/")
    m = re.match(r"^[dt]_(.+)_\d+\.txt$", parts[-1])
    return {
        "path": rel_path,
        "polarity": next((x for x in parts if x.endswith("_polarity")), ""),
        "origin": next((x for x in parts if x.startswith(("deceptive", "truthful"))), ""),
        "fold": next((x for x in parts if re.fullmatch(r"fold\d", x)), ""),
        "hotel": m.group(1) if m else "",
        "text": text,
    }


# --------------------------------------------------------------------------- BRONZE
def bronze() -> dict[str, pd.DataFrame]:
    """Lee las fuentes tal como llegan, sin transformar, y deja un manifiesto de trazabilidad
    con el hash SHA-256 de cada descarga (y de cada fichero de Ott si viene como zip o carpeta)."""
    out, manifest = {}, {"generado": datetime.now(timezone.utc).isoformat(),
                         "entorno": {"python": platform.python_version(), "pandas": pd.__version__,
                                     "numpy": np.__version__},
                         "ficheros": []}

    # --- Ott, descarga original (zip o carpeta). Tiene prioridad sobre el CSV de Kaggle.
    rows, file_hashes, ott_entry = [], [], None
    if OTT_ZIP.exists():
        with zipfile.ZipFile(OTT_ZIP) as z:
            for name in sorted(n for n in z.namelist() if n.lower().endswith(".txt")
                               and "/__macosx/" not in "/" + n.lower() and "readme" not in n.lower()):
                b = z.read(name)
                rel = name.split("op_spam_v1.4/", 1)[-1]
                file_hashes.append((rel, sha256_bytes(b)))
                rows.append(ott_row(rel, b.decode("utf-8", errors="replace")))
        ott_entry = {"fuente": "ott", "ruta": str(OTT_ZIP.relative_to(ROOT)), "sha256": sha256(OTT_ZIP)}
    elif OTT_DIR.exists():
        for p in sorted(OTT_DIR.rglob("*.txt")):
            if "readme" in p.name.lower():
                continue
            b = p.read_bytes()
            rel = p.relative_to(OTT_DIR).as_posix()
            file_hashes.append((rel, sha256_bytes(b)))
            rows.append(ott_row(rel, b.decode("utf-8", errors="replace")))
        ott_entry = {"fuente": "ott", "ruta": str(OTT_DIR.relative_to(ROOT))}
    if rows:
        out["ott"] = pd.DataFrame(rows)
        # Hash del conjunto: SHA-256 de la lista ordenada "ruta  hash" de todos los .txt.
        listing = "\n".join(f"{r}  {h}" for r, h in file_hashes)
        ott_entry.update({"sha256_conjunto_txt": sha256_bytes(listing.encode()),
                          "ficheros_txt": len(rows), "filas": len(rows)})
        manifest["ficheros"].append(ott_entry)
        RAW.mkdir(parents=True, exist_ok=True)
        (RAW / "ott_files_sha256.txt").write_text(listing + "\n")
    elif OTT_KAGGLE.exists():
        k = pd.read_csv(OTT_KAGGLE, dtype=str, keep_default_na=False)
        out["ott"] = pd.DataFrame({
            "path": "", "polarity": k["polarity"].str.strip().str.lower() + "_polarity",
            "origin": k["deceptive"].str.strip().str.lower(), "fold": "",
            "hotel": k["hotel"].str.strip().str.lower(), "text": k["text"]})
        manifest["ficheros"].append({"fuente": "ott", "ruta": str(OTT_KAGGLE.relative_to(ROOT)),
                                     "sha256": sha256(OTT_KAGGLE), "filas": len(k)})

    # --- Salminen (ampliación)
    if SALMINEN_FILE.exists():
        df = pd.read_csv(SALMINEN_FILE, dtype=str, keep_default_na=False)
        out["salminen"] = df
        manifest["ficheros"].append({"fuente": "salminen", "ruta": str(SALMINEN_FILE.relative_to(ROOT)),
                                     "sha256": sha256(SALMINEN_FILE), "filas": len(df)})

    if not out:
        sys.exit("No hay datos en data/raw/. Sigue las instrucciones de data/README.md.")

    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    for k, v in out.items():
        print(f"[bronze] {k}: {len(v):,} filas")
    return out


# --------------------------------------------------------------------------- SILVER
OTT_LABELS = {"deceptive": 1, "truthful": 0}       # únicas etiquetas válidas en Ott
SALMINEN_LABELS = {"CG": 1, "OR": 0}               # únicas etiquetas válidas en Salminen

# Posibles datos personales en el texto libre (personas citadas por su nombre, contactos).
PII_PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "url": r"(?:https?://|www\.)\S+",
    "telefono": r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}",
    "tratamiento_y_nombre": r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z][a-z]+",
    "nombre_presentado": r"\b(?:named|called|name was|name is)\s+[A-Z][a-z]+",
    "empleado_con_nombre": r"\b[A-Z][a-z]+\s+(?:at|from|in|on)\s+the\s+(?:front[ -]desk|concierge|reception|bell ?desk|valet|bar|restaurant)",
    "nombre_y_cargo": r"\b[A-Z][a-z]+,?\s+(?:the|our|my)\s+(?:[A-Za-z]+\s+){0,2}(?:doorman|door man|manager|supervisor|concierge|clerk|bellman|bellhop|valet|receptionist|agent|housekeeper|maid|waiter|waitress|server|bartender|designer|host|hostess|attendant|driver|representative|rep)\b",
    "nombre_entre_comillas": r"['\"][A-Z][a-z]+['\"]",
    "cargo_y_nombre": r"\b(?:[Cc]oncierge|[Mm]anager|[Mm]gr|[Cc]lerk|[Dd]oorman|[Bb]ellman|[Ss]upervisor|[Rr]eceptionist|[Aa]gent|[Hh]ousekeeper|[Ww]aiter|[Ww]aitress|[Bb]artender|[Hh]ost|[Hh]ostess|[Vv]alet|[Dd]river|[Rr]epresentative),?\s+[A-Z][a-z]+",
    "hablar_con_nombre": r"\b(?:spoke|talked|speak|talk|spoken|talking|speaking)\s+(?:with|to)\s+[A-Z][a-z]+",
    "agradecimiento_a_nombre": r"\b(?:especially|thanks to|thank you to|ask for|asked for|shout out to|kudos to)\s+[A-Z][a-z]+",
}
PII_RE = re.compile("|".join(f"(?:{p})" for p in PII_PATTERNS.values()))
# Reseñas que la búsqueda automática no detecta y que se marcaron en la revisión manual de la
# muestra publicada (nombran a empleados de una forma que los patrones no cubren).
MANUAL_PII_IDS: set[str] = {"712d79ef73b2588b", "b28fd2e02fa4729a"}


def map_label(series: pd.Series, mapping: dict[str, int]) -> pd.Series:
    """Etiqueta conocida -> 0/1. Cualquier otra cosa (vacía, mal escrita) -> NaN, y se rechaza.
    Nunca se asume 'veraz' por defecto."""
    return series.map(mapping).astype("Int64")


def fake_type(y: pd.Series, fake_name: str) -> np.ndarray:
    """Tipo de engaño, solo para evaluar por grupos. Vacío si la etiqueta es desconocida."""
    return np.select([y.eq(1).fillna(False).to_numpy(bool), y.eq(0).fillna(False).to_numpy(bool)],
                     [fake_name, "ninguno"], default="")


NEAR_DUP_THRESHOLD = 0.5   # parecido de Jaccard entre trigramas de palabras


def near_duplicates(texts: pd.Series, threshold: float = NEAR_DUP_THRESHOLD) -> set:
    """Devuelve los índices de reseñas casi duplicadas (la misma reseña con pequeños cambios),
    conservando la primera de cada pareja. Compara trigramas de palabras con un índice invertido
    para no tener que comparar todas las parejas."""
    idx = list(texts.index)
    shingles = []
    for t in texts:
        w = re.findall(r"[a-z0-9']+", t.lower())
        shingles.append(set(zip(w, w[1:], w[2:])))
    buckets = defaultdict(list)
    for i, sh in enumerate(shingles):
        for x in sh:
            buckets[x].append(i)
    shared = defaultdict(int)
    for ids in buckets.values():
        if len(ids) <= 50:                      # trigramas muy comunes no ayudan a distinguir
            for a, b in itertools.combinations(ids, 2):
                shared[(a, b)] += 1
    drop = set()                                # posiciones a eliminar
    for (a, b), c in sorted(shared.items()):
        union = len(shingles[a] | shingles[b])
        if union and c / union >= threshold and a not in drop:
            drop.add(b)
    return {idx[i] for i in drop}


def silver(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Esquema común, tipos, nulos, duplicados, etiquetas homogéneas y marca de datos personales."""
    frames = []

    if "ott" in raw:
        o = raw["ott"]
        origin = o["origin"].str.replace(r"_from_.*$", "", regex=True)   # deceptive_from_mturk -> deceptive
        y = map_label(origin, OTT_LABELS)
        frames.append(pd.DataFrame({
            "source": "ott_hotels",
            "domain": "hotels",
            "text": o["text"],
            "rating": np.nan,  # el corpus no trae puntuación
            "is_fake": y,
            "fake_type": fake_type(y, "escrita_por_humano_pagado"),
            "polarity": o["polarity"].str.replace("_polarity", "", regex=False).replace("", pd.NA),
            "hotel": o["hotel"].replace("", pd.NA),
            "fold": o["fold"].replace("", pd.NA),
        }))

    if "salminen" in raw:
        s = raw["salminen"].rename(columns={"text_": "text"})
        y = map_label(s["label"].str.strip().str.upper(), SALMINEN_LABELS)
        frames.append(pd.DataFrame({
            "source": "salminen_amazon",
            "domain": s["category"].str.replace(r"_5$", "", regex=True),
            "text": s["text"],
            "rating": pd.to_numeric(s["rating"], errors="coerce"),
            "is_fake": y,
            "fake_type": fake_type(y, "generada_por_maquina"),
            "polarity": pd.NA,
            "hotel": pd.NA,
            "fold": pd.NA,
        }))

    df = pd.concat(frames, ignore_index=True)
    report = {"filas_entrada": len(df)}

    unknown = df["is_fake"].isna()
    report["rechazadas_etiqueta_desconocida"] = int(unknown.sum())
    df = df[~unknown].copy()
    df["is_fake"] = df["is_fake"].astype(int)

    df["text"] = df["text"].map(normalize_text)
    short = df["text"].str.split().str.len() < 3
    report["rechazadas_texto_vacio_o_corto"] = int(short.sum())
    df = df[~short]

    df.loc[~df["rating"].between(1, 5), "rating"] = np.nan          # puntuación fuera de rango

    df["text_key"] = df["text"].str.lower()
    conflict = df.groupby("text_key")["is_fake"].transform("nunique") > 1
    report["rechazadas_mismo_texto_etiquetas_distintas"] = int(conflict.sum())
    df = df[~conflict]
    n = len(df)
    df = df.drop_duplicates(subset="text_key").drop(columns="text_key")
    report["rechazadas_duplicadas"] = n - len(df)
    near = near_duplicates(df["text"])
    report["rechazadas_casi_duplicadas"] = len(near)
    df = df.drop(index=list(near))

    df.insert(0, "review_id", [hashlib.md5(f"{s}|{t}".encode()).hexdigest()[:16]
                               for s, t in zip(df["source"], df["text"])])
    df["pii_flag"] = (df["text"].str.contains(PII_RE) | df["review_id"].isin(MANUAL_PII_IDS)).astype(int)
    report["marcadas_posibles_datos_personales"] = int(df["pii_flag"].sum())
    report["filas_salida"] = len(df)
    SILVER.mkdir(parents=True, exist_ok=True)
    df.to_csv(SILVER / "reviews_silver.csv", index=False)
    (SILVER / "silver_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("[silver] " + ", ".join(f"{k}={v:,}" for k, v in report.items()))
    return df


# --------------------------------------------------------------------------- GOLD
FIRST_PERSON = re.compile(r"\b(i|me|my|mine|we|our|us)\b", re.I)
# Léxicos mínimos e interpretables. Miden SEÑALES LINGÜÍSTICAS, no emociones reales del autor.
POSITIVE = re.compile(r"\b(great|amazing|excellent|perfect|love|loved|awesome|fantastic|wonderful|beautiful|comfortable)\b", re.I)
NEGATIVE = re.compile(r"\b(bad|terrible|awful|horrible|worst|dirty|rude|disappointed|disappointing|poor|never)\b", re.I)
SUPERLATIVE = re.compile(r"\b(best|worst|most|least|\w{3,}est)\b", re.I)


def split_random(g: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Escenario 1 (entidades conocidas): Ott con sus folds si los trae (1-3 train, 4 val, 5 test);
    si no, estratificada por fuente y etiqueta, 70/15/15. Un mismo hotel aparece en train y en test."""
    out = pd.Series("train", index=g.index)
    out[g["fold"] == "fold4"] = "val"
    out[g["fold"] == "fold5"] = "test"
    for _, idx in g[g["fold"].isna()].groupby(["source", "is_fake"]).groups.items():
        idx = rng.permutation(np.asarray(idx))
        n = len(idx)
        out[idx[int(n * .70):int(n * .85)]] = "val"
        out[idx[int(n * .85):]] = "test"
    return out


def split_by_entity(g: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Escenario 2 (entidades nuevas): cada hotel (Ott) o categoría (Salminen) va entero a un
    único conjunto, ~70/15/15 de las entidades de cada fuente. Así el test solo tiene hoteles
    que el modelo no ha visto. Se aplica después de deduplicar, así que no hay textos repetidos."""
    entity = g["hotel"].fillna(g["domain"]).astype(str)
    out = pd.Series("train", index=g.index)
    for _, sub in g.groupby("source"):
        ents = rng.permutation(sorted(entity[sub.index].unique()))
        n = len(ents)
        n_test = max(1, round(n * .15))
        n_val = max(1, round(n * .15))
        out[sub.index[entity[sub.index].isin(ents[:n_test])]] = "test"
        out[sub.index[entity[sub.index].isin(ents[n_test:n_test + n_val])]] = "val"
    return out


def group_folds(g: pd.DataFrame, rng: np.random.Generator, k: int = 5) -> pd.Series:
    """Validación cruzada por hotel: los hoteles se reparten en k grupos (4 hoteles por grupo en
    Ott). Con solo 3 hoteles en test, una única partición da una estimación con mucha varianza;
    rotar los 5 grupos usa los 20 hoteles como test una vez cada uno."""
    entity = g["hotel"].fillna(g["domain"]).astype(str)
    out = pd.Series(0, index=g.index)
    for _, sub in g.groupby("source"):
        ents = rng.permutation(sorted(entity[sub.index].unique()))
        for i, e in enumerate(ents):
            out[sub.index[entity[sub.index] == e]] = i % k + 1
    return out


def check_gold(g: pd.DataFrame) -> None:
    """Comprobaciones automáticas: si alguna falla, el script se detiene."""
    entity = g["hotel"].fillna(g["domain"])
    assert g["review_id"].is_unique, "review_id repetido"
    assert g["text"].str.lower().is_unique, "texto repetido"
    assert g[TARGET].isin([0, 1]).all(), "etiqueta fuera de 0/1"
    assert "fake_type" not in MODEL_TEXT + MODEL_NUMERIC, "fake_type no puede ser entrada"
    assert (entity.groupby(g["split_hotel"]).apply(set).pipe(
        lambda s: all(not (a & b) for a, b in itertools.combinations(s, 2)))), "hotel en dos conjuntos"
    assert (entity.groupby(entity).apply(lambda x: g.loc[x.index, "group_fold"].nunique()) == 1).all(), \
        "hotel en dos folds"
    assert not g[MODEL_NUMERIC].isna().any().any(), "señal numérica vacía"
    print("[checks] OK: ids y textos únicos, etiquetas 0/1, fake_type fuera, hoteles sin mezclar, sin nulos")


def gold(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila = una reseña única, etiquetada, con señales lingüísticas simples y dos particiones."""
    g = df.copy()
    words = g["text"].str.split()
    g["n_chars"] = g["text"].str.len()
    g["n_words"] = words.str.len()
    g["avg_word_len"] = (g["n_chars"] / g["n_words"]).round(3)
    g["exclam_ratio"] = (g["text"].str.count("!") / g["n_words"]).round(4)
    g["upper_ratio"] = (g["text"].str.count(r"[A-Z]") / g["n_chars"]).round(4)
    g["first_person_ratio"] = (g["text"].str.count(FIRST_PERSON) / g["n_words"]).round(4)
    g["positive_word_ratio"] = (g["text"].str.count(POSITIVE) / g["n_words"]).round(4)
    g["negative_word_ratio"] = (g["text"].str.count(NEGATIVE) / g["n_words"]).round(4)
    g["superlative_ratio"] = (g["text"].str.count(SUPERLATIVE) / g["n_words"]).round(4)
    g["affect_polarization"] = (g["positive_word_ratio"] - g["negative_word_ratio"]).abs().round(4)
    g["type_token_ratio"] = (words.map(lambda w: len(set(x.lower() for x in w))) / g["n_words"]).round(4)

    g["split_random"] = split_random(g, np.random.default_rng(SEED))
    g["split_hotel"] = split_by_entity(g, np.random.default_rng(SEED))
    g["group_fold"] = group_folds(g, np.random.default_rng(SEED))

    cols = (["review_id", "source", "domain", "hotel", "polarity", "rating", "pii_flag"]
            + MODEL_TEXT + MODEL_NUMERIC + [TARGET, "fake_type", "split_random", "split_hotel", "group_fold"])
    g = g[cols]
    assert set(cols) == set(MODEL_TEXT + MODEL_NUMERIC + [TARGET]) | set(EXCLUDED)
    check_gold(g)

    GOLD.mkdir(parents=True, exist_ok=True)
    g.to_csv(GOLD / "reviews_gold.csv", index=False)
    (GOLD / "model_columns.json").write_text(json.dumps({
        "objetivo": TARGET,
        "entrada_texto": MODEL_TEXT,
        "entrada_numerica": MODEL_NUMERIC,
        "excluidas": EXCLUDED,
        "evaluar_por": ["source", "fake_type", "polarity", "domain"],
        "particiones": {"split_random": "hoteles conocidos", "split_hotel": "hoteles nuevos",
                        "group_fold": "validación cruzada por hotel (5 grupos)"},
    }, indent=2, ensure_ascii=False))

    print(f"[gold] {len(g):,} filas, {g.shape[1]} columnas")
    for s in ("split_random", "split_hotel"):
        print(f"-- {s}")
        print(pd.crosstab([g["source"], g[s]], g[TARGET], margins=True).to_string())
    ent = g["hotel"].fillna(g["domain"])
    print("-- entidades por conjunto en split_hotel")
    print(ent.groupby(g["split_hotel"]).unique().map(sorted).to_string())
    print("-- entidades por group_fold")
    print(ent.groupby(g["group_fold"]).unique().map(sorted).to_string())
    return g


def write_sample(g: pd.DataFrame, n: int = 200) -> None:
    """Muestra publicable: solo filas sin posibles datos personales, equilibrada por fuente y clase."""
    ok = g[g["pii_flag"] == 0]
    groups = ok.groupby(["source", TARGET])
    per_group = max(1, n // groups.ngroups)
    sample = pd.concat(x.sample(min(len(x), per_group), random_state=SEED) for _, x in groups)
    SAMPLE.mkdir(parents=True, exist_ok=True)
    sample.to_csv(SAMPLE / "gold_sample.csv", index=False)
    print(f"[sample] data/sample/gold_sample.csv: {len(sample)} filas "
          f"(excluidas {int(g['pii_flag'].sum())} reseñas con posibles datos personales)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="guarda una muestra de 200 filas en data/sample/")
    args = ap.parse_args()
    g = gold(silver(bronze()))
    if args.sample:
        write_sample(g)
    outputs = {str(p.relative_to(ROOT)): sha256(p) for p in
               (GOLD / "reviews_gold.csv", SAMPLE / "gold_sample.csv") if p.exists()}
    (GOLD / "outputs_sha256.json").write_text(json.dumps(outputs, indent=2))
    for k, v in outputs.items():
        print(f"[sha256] {k}: {v}")


if __name__ == "__main__":
    main()
