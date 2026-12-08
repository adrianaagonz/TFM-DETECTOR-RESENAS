# Datos

Los datasets completos **no se suben** al repositorio. Para reproducir el flujo, descarga las fuentes en `data/raw/`:

| Fuente | Dónde | Qué dejar en `data/raw/` |
|---|---|---|
| Deceptive Opinion Spam Corpus (Ott et al.) · **principal** | Kaggle: `rtatman/deceptive-opinion-spam-corpus` | `deceptive-opinion.csv` |
| Descarga original del mismo corpus (opcional) | Se publicaba en <https://myleott.com/op-spam.html>; a 8 de diciembre de 2026 la página da error 404 | `op_spam_v1.4.zip` tal cual, si se consigue una copia |
| Fake Reviews Dataset (Salminen et al., 2022) · ampliación | <https://osf.io/tyue9/> (o su espejo en Kaggle) | `fake_reviews_dataset.csv` |

Con al menos una versión de Ott, ejecuta desde la raíz del repositorio:

```bash
pip install -r requirements.txt
python src/pipeline.py --sample
```

## Qué genera el script

| Fichero | Contenido | ¿Se sube? |
|---|---|---|
| `data/raw/manifest.json` | Fecha, ruta, número de filas y SHA-256 de cada descarga. Para el zip de Ott, además, un hash de conjunto de sus 1.600 `.txt`. | No |
| `data/raw/ott_files_sha256.txt` | Hash de cada `.txt` de la descarga original de Ott. | No |
| `data/silver/reviews_silver.csv` y `silver_report.json` | Capa Silver y recuento de filas rechazadas por motivo. | No |
| `data/gold/reviews_gold.csv` y `model_columns.json` | Capa Gold y lista de columnas de entrada, objetivo y excluidas. | No |
| `data/gold/outputs_sha256.json` | SHA-256 de Gold y de la muestra, para comprobar que una nueva ejecución da el mismo resultado. | No |
| `data/sample/gold_sample.csv` | Muestra de 200 filas de Gold. SHA-256: `77aa35584dc22227be0cb2af49921aeab6b8b9f372a61a694af5abb5bf0e053e` | Sí |

Hash de la versión de Kaggle usada en la entrega 2 (`deceptive-opinion.csv`):
`e98f9f9497fb9e056b7f5870b2fd551e706dcca8de3fd8269f9f1f0de71e3a77`

## Condiciones de la muestra (`data/sample/gold_sample.csv`)

- 200 reseñas del corpus de Ott (100 veraces y 100 engañosas, de los 20 hoteles), generadas con semilla 42.
- Licencia CC BY-NC-SA 3.0, la del corpus original: uso académico no comercial, citando a Ott et al.
- Solo incluye reseñas sin marca de posibles datos personales (`pii_flag = 0`) y he revisado a mano que no nombren a personas.
- Sirve para ver la estructura de Gold, no para entrenar ni evaluar.
- Si se detecta un dato personal, se retira la reseña y su `review_id` se añade a `MANUAL_PII_IDS` en `src/pipeline.py`.

## Citas

- Ott, M., Choi, Y., Cardie, C., & Hancock, J. T. (2011). *Finding Deceptive Opinion Spam by Any Stretch of the Imagination*. ACL.
- Ott, M., Cardie, C., & Hancock, J. T. (2013). *Negative Deceptive Opinion Spam*. NAACL.
- Salminen, J., Kandpal, C., Kamel, A. M., Jung, S., & Jansen, B. J. (2022). *Creating and detecting fake reviews of online products*. Journal of Retailing and Consumer Services, 64, 102771.
