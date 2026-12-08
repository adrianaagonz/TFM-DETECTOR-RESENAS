# Detector de Reseñas Manipuladas

**Proyecto final · Máster en Data Science & IA**
Adriana González Atencia · Tutor: Julio Valero

Modelo de NLP que mide cuánto se parece una reseña online a las reseñas etiquetadas como engañosas en corpus académicos, y explica qué señales lingüísticas pesan más en esa semejanza.

---

## El problema

Las reseñas falsas, tanto las escritas por personas pagadas como las generadas con IA, distorsionan la prueba social en la que confían los consumidores. También perjudican a los negocios legítimos y exponen a las empresas a sanciones: la FTC en EE. UU. y la normativa europea de consumo prohíben las reseñas fraudulentas. Las pymes de comercio electrónico y hostelería, y las plataformas de reputación online, no tienen herramientas accesibles para detectarlas.

## Pregunta y variable objetivo

> Dado el texto de una reseña, ¿cuánto se parece a las reseñas etiquetadas como engañosas en los corpus de referencia, y qué señales lingüísticas lo explican?

- **Variable objetivo:** `is_fake` (1 = etiquetada como engañosa, 0 = etiquetada como veraz en su corpus).
- **Alcance:** una puntuación alta no demuestra fraude, y una baja no confirma que la experiencia sea auténtica.
- **Tipo de problema:** clasificación binaria de texto, con interpretabilidad.
- **Qué mide:** el modelo mide *marcadores lingüísticos* (léxico de afecto, superlativos, primera persona, exclamaciones). No mide la emoción real ni la intención del autor.

## Datos

| Fuente | Rol | Contenido |
|---|---|---|
| [Deceptive Opinion Spam Corpus](https://www.kaggle.com/datasets/rtatman/deceptive-opinion-spam-corpus) (Ott et al., 2011, 2013) | Principal (resultados de la entrega 2) | 1.600 reseñas de hoteles de Chicago: 800 veraces y 800 engañosas escritas por personas, equilibradas por polaridad. |
| [Fake Reviews Dataset](https://osf.io/tyue9/) (Salminen et al., 2022) | Ampliación (sin resultados todavía) | ~40.000 reseñas de Amazon: la mitad originales y la mitad generadas por IA. |

Los datasets completos no se suben al repositorio. Las instrucciones de descarga están en [`data/README.md`](data/README.md).

## Resultado del modelo (entrega 3)

Con validación cruzada por hotel (siempre con hoteles que el modelo no ha visto), TF-IDF con regresión logística acierta el **88,3 %** de las reseñas (F1 = 0,883, ROC-AUC = 0,952), frente al 63,4 % del baseline de señales lingüísticas. En la banda alta de puntuación, el 95 % de las reseñas son engañosas según el corpus. Detalle en la [entrega 3](docs/entregas/03_machine_learning.md).

## Flujo de datos (Bronze → Silver → Gold)

| Capa | Qué hace | Salida |
|---|---|---|
| **Bronze** | Lee las fuentes tal como llegan y registra hashes (también de cada fichero del zip original de Ott) y número de filas. | `data/raw/` + `manifest.json` |
| **Silver** | Esquema común, rechazo de etiquetas desconocidas, normalización de texto, duplicados y marca de posibles datos personales. | `data/silver/reviews_silver.csv` |
| **Gold** | Una fila por reseña, con señales lingüísticas, columnas del modelo explícitas, particiones aleatoria y por hotel (más 5 grupos de hoteles para validación cruzada) y comprobaciones automáticas. | `data/gold/reviews_gold.csv` + `model_columns.json` |

El detalle de cada transformación y el diccionario de columnas está en la [entrega 2](docs/entregas/02_datos_y_preparacion.md).

## Estado del proyecto

| Entrega | Contenido | Estado |
|---|---|---|
| 1 · [Ideas de producto](docs/entregas/01_ideas_producto.md) | Tres ideas iniciales y elección de la idea 3 | ✅ |
| 2 · [Datos y preparación](docs/entregas/02_datos_y_preparacion.md) | Fuentes, privacidad y flujo Bronze → Silver → Gold | ✅ |
| 3 · [Machine Learning](docs/entregas/03_machine_learning.md) | Baseline de señales frente a modelos de texto, validación por hotel, análisis de errores y salida para el producto | ✅ |

## Estructura del repositorio

```
docs/entregas/          Documentos de cada entrega
src/pipeline.py         Script reproducible Bronze → Silver → Gold (entrega 2)
src/train_models.py     Experimentos de Machine Learning (entrega 3)
src/predict.py          Puntúa una reseña y devuelve la salida para el frontal
src/features.py         Funciones de texto compartidas por entrenamiento y predicción
results/                Métricas, comparación con el baseline, errores y figuras (entrega 3)
data/README.md          Descarga de fuentes y citas
data/sample/            Muestra de 200 filas de Gold, sin datos personales
requirements.txt        Dependencias
```

## Cómo reproducirlo

```bash
# Python 3.9 o superior
pip install -r requirements.txt
# 1. Descarga las fuentes en data/raw/ (ver data/README.md)
# 2. Ejecuta el flujo completo y genera una muestra
python src/pipeline.py --sample
# 3. Entrena y evalúa los modelos (unos 3 minutos)
python src/train_models.py
# 4. Puntúa una reseña nueva
python src/predict.py "texto de la reseña" --negocio "Nombre del hotel"
```

## Limitaciones

- Los corpus etiquetados están en inglés y son de dominios concretos (hoteles de Chicago y productos de Amazon).
- Las reseñas engañosas de los corpus se escribieron por encargo o se generaron con GPT-2, así que no representan del todo la manipulación actual.
- No hay metadatos del revisor (historial, fechas), que en plataformas reales son señales muy útiles.
- Las etiquetas indican cómo se produjo el texto, no si hubo fraude.

