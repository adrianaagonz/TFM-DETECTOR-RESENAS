# Entrega 2 · Datos y preparación

**Proyecto:** Detector de Reseñas Manipuladas
**Autora:** Adriana González Atencia
**Versión:** 2 (revisada con las correcciones del tutor; el resumen de cambios está al final)

## 0. Idea elegida, pregunta y alcance

De las tres ideas de la entrega 1 se continúa con la **idea 3**, porque es la única en la que problema, datos y variable objetivo encajan sin supuestos adicionales:

- La **idea 2** necesitaría unir cada devolución con la táctica de marketing que originó la compra. Online Retail II solo registra pedidos y cancelaciones, sin campaña ni táctica, así que esa unión no existe en los datos disponibles.
- La **idea 1** necesitaría una etiqueta de "impacto emocional real" en el lector, que no se puede obtener solo a partir del texto.

**Pregunta concreta:** dado el texto de una reseña, ¿cuánto se parece a las reseñas etiquetadas como engañosas en los corpus de referencia, y qué señales lingüísticas pesan más en esa semejanza?

**Variable objetivo:** `is_fake` (1 = etiquetada como engañosa, 0 = etiquetada como veraz en su corpus).

**Qué afirma y qué no afirma el resultado.** La salida del modelo es una **puntuación de semejanza** con las reseñas etiquetadas en estos corpus, no un veredicto sobre una reseña concreta:

- Una puntuación alta significa que el texto se parece a las reseñas escritas por encargo (Ott) o generadas por máquina (Salminen). No demuestra por sí sola que haya fraude: una reseña generada o redactada con ayuda de una herramienta no es necesariamente fraudulenta.
- Una puntuación baja significa que el texto se parece a las reseñas etiquetadas como originales. No confirma que la experiencia descrita sea auténtica: en Ott, "veraz" quiere decir que la reseña se publicó en TripAdvisor o en otra web, no que alguien haya verificado la estancia.
- Cuando el proyecto habla de "lenguaje emocional" se refiere a **marcadores lingüísticos medibles** (palabras de afecto positivo o negativo, superlativos, exclamaciones, primera persona). No se afirma nada sobre la emoción real ni la intención del autor.

**Fuente con evidencia en esta entrega:** todo lo que se muestra ejecutado (sección 4) corresponde al corpus de **Ott**. Salminen queda como **ampliación**: el código ya lo admite, pero no se presentan resultados con él.

## 1. Qué datos necesita el producto

- **Observación:** una reseña escrita por una persona (o generada) sobre un establecimiento o producto.
- **Imprescindible:**
  - el texto completo de la reseña;
  - una etiqueta de origen (veraz o engañosa) asignada por quien construyó el corpus, para entrenar y evaluar.
- **Deseable:**
  - la entidad reseñada (hotel o categoría de producto), para poder evaluar con entidades que el modelo no ha visto;
  - la polaridad (reseña positiva o negativa), para que el modelo no confunda "negativa" con "engañosa";
  - la puntuación (estrellas), para medir la incoherencia entre texto y nota;
  - metadatos del revisor (historial, fecha), que en una plataforma real ayudarían mucho, pero que los corpus etiquetados públicos no traen.
- **Granularidad e histórico:** una fila por reseña. No hace falta serie temporal, porque el problema es de clasificación de texto. Con 1.600 reseñas etiquetadas basta para un modelo base y para compararlo con la literatura.

## 2. Fuentes reales y viabilidad

| Fuente | Rol | Contenido | Acceso |
|---|---|---|---|
| **Deceptive Opinion Spam Corpus v1.4** (Ott et al., 2011; Ott, Cardie y Hancock, 2013) | Principal, con evidencia | 1.600 reseñas de 20 hoteles de Chicago: 800 veraces (TripAdvisor y otras webs) y 800 engañosas escritas por trabajadores de Amazon Mechanical Turk. 400 por cada combinación de polaridad y clase. | Descarga original en <https://myleott.com/op-spam.html> (`op_spam_v1.4.zip`, un `.txt` por reseña y 5 *folds*) o versión CSV en Kaggle (`rtatman/deceptive-opinion-spam-corpus`). |
| **Fake Reviews Dataset** (Salminen et al., 2022) | Ampliación, sin resultados en esta entrega | ~40.000 reseñas de Amazon en 10 categorías: la mitad originales (`OR`) y la mitad generadas por un modelo de lenguaje (`CG`). | OSF (<https://osf.io/tyue9/>) y espejo en Kaggle. Un único CSV. |

- **Cobertura:** Ott cubre hostelería y textos engañosos escritos por personas. Salminen cubriría e-commerce y texto generado por máquina. Son dos fenómenos distintos y, si se incorpora Salminen, se evaluarán por separado (ver sección 4, Gold).
- **Actualización y estabilidad:** las dos son corpus académicos estáticos y versionados. Eso garantiza reproducibilidad, pero no captura reseñas manipuladas actuales (por ejemplo, las generadas con modelos de lenguaje recientes).
- **Alternativa si una fuente cae:**
  - Ott tiene dos vías de descarga, su web y Kaggle, y el script acepta las dos. El hash de cada una queda registrado, así que se puede comprobar si son el mismo dato.
  - Si fallaran ambas, YelpChi (reseñas filtradas por el sistema de Yelp; Rayana y Akoglu, 2015) sería la sustituta, sabiendo que su etiqueta es la decisión de un filtro y no una verdad confirmada.

## 3. Uso, privacidad y datos personales

**Licencias**

- El corpus de Ott se distribuye con licencia Creative Commons BY-NC-SA 3.0: permite el uso académico no comercial, con atribución y compartiendo bajo la misma licencia.
- El dataset de Salminen es de uso académico con cita al artículo. Su licencia concreta se comprobará en OSF antes de publicar cualquier muestra suya.
- Un producto comercial necesitaría reentrenarse con datos propios o con licencia compatible.

**Datos personales en el texto libre**

Ninguna fuente tiene columnas de usuario, nombre o fecha, pero eso no garantiza que el texto no mencione a nadie. Se ha revisado el texto de Ott y sí aparecen personas:

- empleados citados por su nombre ("[nombre] at the front desk", "[nombre], the reservation supervisor", un "General Manager" con nombre y apellido);
- otras personas con tratamiento ("Mrs. [apellido]");
- una dirección web; ningún correo electrónico ni teléfono.

En este documento los nombres se sustituyen por `[nombre]` para no reproducirlos.

Tratamiento aplicado en `src/pipeline.py`:

1. **Detección.** Silver busca en cada reseña correos, teléfonos, URL y patrones de nombre de persona (tratamiento + nombre, "named X", "X at the front desk", "X, the concierge", "concierge X", "spoke with X", nombres entre comillas...). Los patrones son conservadores: también marcan falsos positivos, como nombres de restaurantes, y se prefiere eso a dejar pasar un nombre. La revisión manual de la muestra encontró 2 reseñas más que los patrones no cubrían; sus identificadores están en `MANUAL_PII_IDS` dentro del script para que el resultado sea reproducible.
2. **Marca.** Cada reseña lleva la columna `pii_flag` (1 = puede contener datos personales). En Ott quedan marcadas **94 de 1.594** reseñas (66 veraces y 28 engañosas).
3. **Minimización.** La capa Gold completa solo existe en local y no se sube al repositorio. `pii_flag` no entra al modelo.
4. **Muestra publicada.** `data/sample/gold_sample.csv` se construye **solo con reseñas sin marca**.

Que las reseñas veraces mencionen más a empleados por su nombre es coherente con la literatura (los textos reales suelen ser más concretos). Es una señal útil para el modelo, pero no hace falta publicar esos nombres para demostrarlo.

**Condiciones de la muestra publicada (`data/sample/gold_sample.csv`)**

| Aspecto | Condición |
|---|---|
| Contenido | 200 reseñas de la capa Gold (100 veraces y 100 engañosas, de los 20 hoteles), con todas sus columnas. |
| Origen | Corpus de Ott, versión CSV de Kaggle (SHA-256 en la sección 4). |
| Licencia | CC BY-NC-SA 3.0, la del corpus original. Uso académico no comercial, citando a Ott et al. (2011, 2013). |
| Privacidad | Excluidas las 94 reseñas marcadas con `pii_flag`, revisada a mano la presencia de nombres propios de personas y sin identificadores de usuario. |
| Finalidad | Permitir que otra persona vea la estructura de Gold sin descargar el corpus. No sirve para entrenar ni para evaluar. |
| Reproducción | La genera `python src/pipeline.py --sample` con semilla 42. SHA-256 del fichero publicado: `77aa35584dc22227be0cb2af49921aeab6b8b9f372a61a694af5abb5bf0e053e` (el script lo recalcula en `data/gold/outputs_sha256.json`). |
| Retirada | Si alguien detecta un dato personal en la muestra, se elimina la reseña y se añade su `review_id` a `MANUAL_PII_IDS`. |

## 4. Del dato bruto al dato utilizable

Todo el flujo está en `src/pipeline.py` y se ejecuta con `python src/pipeline.py --sample`.

```
data/raw/      (Bronze)  ficheros originales + manifest.json (ruta, sha256, nº de filas)
     │
     ▼  esquema común, etiquetas válidas, limpieza, duplicados y casi duplicados, marca de datos personales
data/silver/reviews_silver.csv  + silver_report.json (cuántas filas se rechazan y por qué)
     │
     ▼  señales lingüísticas + particiones (aleatoria, por hotel y 5 grupos de hoteles) + comprobaciones
data/gold/reviews_gold.csv  + model_columns.json + outputs_sha256.json   →   entrada de la fase de Machine Learning
```

### Bronze / Raw

- Los ficheros se guardan tal como se descargan. El script no modifica nada en esta capa:
  - `op_spam_v1.4.zip` (descarga original de Ott) o la carpeta `op_spam_v1.4/` ya descomprimida;
  - o `deceptive-opinion.csv` (versión de Kaggle);
  - y, opcionalmente, `fake_reviews_dataset.csv` (Salminen).
- **Hashes.** `data/raw/manifest.json` registra la fecha, las versiones de Python, pandas y numpy, y la ruta, el número de filas y el SHA-256 de cada descarga:
  - para el CSV de Kaggle y para Salminen, el hash del fichero;
  - para la **descarga original de Ott**, el hash del `.zip`, un hash de conjunto (`sha256_conjunto_txt`, calculado sobre la lista ordenada de rutas y hashes de los 1.600 `.txt`) y, en `data/raw/ott_files_sha256.txt`, el hash de cada reseña. Así se puede comprobar el dato aunque se descomprima en otro ordenador.
- En la descarga original, la etiqueta, la polaridad, el fold y el hotel salen de la ruta de cada fichero. Por ejemplo, `positive_polarity/deceptive_from_MTurk/fold1/d_hilton_1.txt` es una reseña positiva, engañosa, del fold 1 y del hotel Hilton.

### Silver

| Transformación | Motivo |
|---|---|
| Esquema común: `source, domain, hotel, polarity, text, rating, is_fake, fake_type, fold` | Las fuentes tienen formatos distintos (ficheros sueltos frente a CSV). |
| Etiquetas: solo se aceptan `deceptive → 1`, `truthful → 0` (Ott) y `CG → 1`, `OR → 0` (Salminen). **Cualquier otro valor, incluido el vacío, se rechaza** y se cuenta en `silver_report.json` | Una etiqueta desconocida no puede convertirse en "veraz" por defecto: eso metería reseñas sin verificar en la clase 0. |
| La columna `source` del CSV de Kaggle (`MTurk`, `TripAdvisor`, `Web`) no pasa a Silver | `MTurk` equivale a "engañosa": revelaría la respuesta. |
| `fake_type`: `escrita_por_humano_pagado` / `generada_por_maquina` / `ninguno` | Evaluar por separado cada fenómeno. No es una variable de entrada (ver Gold). |
| Normalización Unicode (NFKC), espacios múltiples y espacios antes de signos de puntuación | Evitar que diferencias de formato entre fuentes o clases actúen como pista. |
| `rating` a número, con valores fuera de 1–5 puestos como nulos | Tipos correctos. Ott no trae puntuación, así que es nula en esa fuente. |
| Eliminar textos de menos de 3 palabras | Registros no utilizables. |
| Eliminar textos idénticos con etiquetas contradictorias y deduplicar por texto (sin distinguir mayúsculas) | Evitar ruido y que una misma reseña acabe a la vez en entrenamiento y en evaluación. |
| Eliminar **casi duplicados**: reseñas con un parecido de Jaccard ≥ 0,5 en sus trigramas de palabras (la misma reseña con pequeños cambios); se conserva la primera | La deduplicación exacta no los detecta. En Ott había 2 parejas, del mismo hotel, que con la partición aleatoria quedaban una en train y otra en test. |
| `review_id` = hash de fuente + texto | Identificador estable y reproducible, para seguir cada reseña de Silver a Gold. |
| `pii_flag` | Marca de posibles datos personales (sección 3). |

### Gold

Archivo `data/gold/reviews_gold.csv`: **una fila es una reseña única, etiquetada y lista para modelar.**

**Columnas que entran al modelo** (también guardadas en `data/gold/model_columns.json`, que el script genera y comprueba):

| Columna | Significado |
|---|---|
| `text` | Texto limpio. Entrada de los modelos de texto (TF-IDF, embeddings, transformer). |
| `n_chars`, `n_words`, `avg_word_len`, `type_token_ratio` | Longitud y riqueza léxica. |
| `exclam_ratio`, `upper_ratio`, `first_person_ratio` | Estilo (la literatura asocia más primera persona y más énfasis a las reseñas engañosas). |
| `positive_word_ratio`, `negative_word_ratio`, `superlative_ratio`, `affect_polarization` | Marcadores léxicos de afecto, para contrastar la hipótesis de la entrega 1 sobre el lenguaje emocional extremo. |

**Variable objetivo:** `is_fake`.

**Columnas que NO entran al modelo:**

| Columna | Para qué se conserva | Por qué no es entrada |
|---|---|---|
| `fake_type` | Evaluar por tipo de engaño | **Se deriva de `is_fake`**: si vale `ninguno`, la reseña es veraz, así que revelaría la respuesta. |
| `review_id` | Trazabilidad | Es un identificador. |
| `source`, `domain` | Evaluar por fuente y sector | Al combinar fuentes, separaría corpus en vez de aprender señales del texto. |
| `hotel` | Partición por hotel | Es la entidad que se quiere generalizar. |
| `polarity` | Estratificación y análisis de sesgos | Está equilibrada por diseño; se usa para comprobar que el modelo no confunde negativa con engañosa. |
| `rating` | Análisis futuro con Salminen | Vacía en Ott. |
| `pii_flag` | Privacidad | No es una señal lingüística. |
| `split_random`, `split_hotel`, `group_fold` | Particiones | No son variables. |

**Tres particiones, para dos escenarios distintos:**

| Columna | Escenario | Cómo se construye |
|---|---|---|
| `split_random` | **Hoteles conocidos**: el modelo se usa sobre hoteles que ya estaban en el entrenamiento. | Con la descarga original de Ott se respetan sus folds (1–3 train, 4 val, 5 test). Con la versión CSV, que no trae folds, partición estratificada por fuente y clase, 70/15/15, semilla 42. Un mismo hotel aparece en train y en test. |
| `split_hotel` | **Hoteles nuevos**: el modelo se usa sobre hoteles que nunca ha visto. Es el escenario realista del producto. | Cada hotel va entero a un único conjunto: 14 hoteles a train, 3 a val y 3 a test (semilla 42). Si se incorpora Salminen, la entidad es la categoría de producto. Se aplica **después** de deduplicar, así que tampoco se repite ningún texto entre conjuntos. |
| `group_fold` | **Hoteles nuevos, con estimación más estable.** Con solo 3 hoteles en test, una única partición depende mucho de qué hoteles han tocado. | Los 20 hoteles se reparten en 5 grupos de 4 (semilla 42). En modelado se hará validación cruzada por grupos: cada grupo es test una vez, y se dará la media y la desviación de las métricas. |

En la fase de modelado se informará de los dos escenarios, porque la diferencia entre ambos mide cuánto depende el modelo de conocer el hotel. Si se incorpora Salminen, las métricas se darán además **por fuente y por tipo de generación** (`source`, `fake_type`), nunca solo agregadas.

**Comprobaciones automáticas.** Antes de guardar Gold, el script verifica que los `review_id` y los textos son únicos, que `is_fake` solo vale 0 o 1, que `fake_type` no está entre las entradas, que ningún hotel aparece en dos conjuntos de `split_hotel` ni en dos grupos de `group_fold` y que las señales no tienen nulos. Si algo falla, se detiene.

Los léxicos de afecto del script son listas cortas e interpretables, pensadas como primera aproximación. En la fase de modelado se pueden sustituir por un léxico validado (por ejemplo, NRC Emotion Lexicon o LIWC) sin cambiar el resto del flujo.

### Resultado de la ejecución con datos reales (Ott)

Ejecución de `python src/pipeline.py --sample` sobre `deceptive-opinion.csv`, la versión CSV de Kaggle del corpus de Ott. SHA-256 registrado en `manifest.json`:
`e98f9f9497fb9e056b7f5870b2fd551e706dcca8de3fd8269f9f1f0de71e3a77`

```
[bronze] ott: 1,600 filas
[silver] filas_entrada=1,600, rechazadas_etiqueta_desconocida=0, rechazadas_texto_vacio_o_corto=0,
         rechazadas_mismo_texto_etiquetas_distintas=0, rechazadas_duplicadas=4,
         rechazadas_casi_duplicadas=2, marcadas_posibles_datos_personales=94, filas_salida=1,594
[checks] OK: ids y textos únicos, etiquetas 0/1, fake_type fuera, hoteles sin mezclar, sin nulos
[gold] 1,594 filas, 24 columnas
-- split_random                      -- split_hotel
is_fake            0    1   All      is_fake            0    1   All
test             120  120   240      test             117  120   237
train            555  560  1115      train            557  560  1117
val              119  120   239      val              120  120   240
All              794  800  1594      All              794  800  1594
-- hoteles por conjunto en split_hotel
test   hyatt, omni, palmer
val    hilton, intercontinental, knickerbocker
train  los 14 restantes
-- hoteles por group_fold
1  conrad, intercontinental, palmer, sheraton
2  fairmont, hardrock, hyatt, sofitel
3  allegro, james, omni, talbott
4  ambassador, hilton, monaco, swissotel
5  affinia, amalfi, homewood, knickerbocker
[sample] data/sample/gold_sample.csv: 200 filas (excluidas 94 reseñas con posibles datos personales)
[sha256] data/gold/reviews_gold.csv: 60d1b9ad4b112b186248f642471a0779a947a87bcaadd93f2ca0556bef02e2d1
[sha256] data/sample/gold_sample.csv: 77aa35584dc22227be0cb2af49921aeab6b8b9f372a61a694af5abb5bf0e053e
```

- **Silver** elimina 4 reseñas veraces duplicadas y 2 casi duplicadas (también veraces). No hay etiquetas desconocidas, textos vacíos ni etiquetas contradictorias en esta versión. La columna `rating` queda vacía, porque el corpus no trae puntuación.
- **Gold** tiene 1.594 reseñas de 20 hoteles, con las clases equilibradas (794 veraces y 800 engañosas). La partición por hotel y los 5 grupos mantienen el equilibrio de clase y de polaridad.
- **Reproducibilidad:** dos ejecuciones seguidas producen exactamente los mismos ficheros (mismos SHA-256 de Gold y de la muestra).
- La comprobación de etiquetas desconocidas se ha probado aparte, con una copia del CSV en la que se cambiaron dos etiquetas por `fake` y por un valor vacío: el script rechazó las dos en lugar de convertirlas en veraces.

### Primera comprobación: ¿los datos responden a la pregunta?

Media de algunas señales de la capa Gold por polaridad y clase:

| Señal | Negativas veraces | Negativas engañosas | Positivas veraces | Positivas engañosas |
|---|---|---|---|---|
| `n_words` | 178,7 | 177,5 | 123,0 | 115,7 |
| `first_person_ratio` | 0,054 | **0,070** | 0,048 | **0,066** |
| `exclam_ratio` | 0,006 | 0,005 | 0,008 | 0,012 |
| `superlative_ratio` | 0,003 | 0,003 | 0,003 | 0,005 |
| `affect_polarization` | 0,008 | 0,009 | 0,023 | 0,023 |
| `type_token_ratio` | 0,677 | 0,663 | 0,726 | 0,709 |

- La etiqueta existe, está equilibrada y hay diferencias medibles entre clases. La más clara es el **mayor uso de la primera persona** en las reseñas engañosas, que coincide con lo que describen Ott et al. (2011).
- En cambio, con este léxico básico **la polarización afectiva es prácticamente igual** en las dos clases. La hipótesis de la entrega 1 ("el lenguaje emocional extremo delata la reseña falsa") no se confirma con estas señales simples. La fase de modelado la contrastará con un léxico validado y con modelos de texto completos, sin darla por supuesta.

## 5. Riesgos y limitaciones

- **Dato que falta:** metadatos del revisor (historial, ráfagas temporales, compra verificada). En plataformas reales son señales muy fuertes, pero los corpus etiquetados no los incluyen.
- **Alcance de la etiqueta:** las etiquetas dicen cómo se produjo el texto (por encargo, generado o publicado en una web), no si hubo fraude ni si la experiencia fue real. Por eso el resultado se presenta como semejanza con estos corpus.
- **Sesgos:** las reseñas engañosas de Ott las escribieron trabajadores pagados en un encargo controlado, y las de Salminen las generó GPT-2; ninguna representa del todo a un manipulador real actual. Ambos corpus están en inglés y Ott se limita a 20 hoteles de Chicago, así que generalizar a otros sectores o al español exige validación adicional. La partición por hotel permite medir al menos la generalización a hoteles nuevos.
- **Si cae una fuente:** Ott tiene dos vías de descarga y el script acepta ambas. Salminen es solo una ampliación, y el proyecto puede seguir sin ella. Como última alternativa, YelpChi, sabiendo que sus etiquetas son menos fiables.

## Cambios respecto a la primera versión de esta entrega

| Corrección del tutor | Qué se ha hecho |
|---|---|
| Formular el resultado como semejanza con las reseñas etiquetadas en estos corpus | Pregunta y alcance reescritos (sección 0) y limitación añadida (sección 5). |
| La evidencia corresponde a Ott; Salminen es ampliación | Indicado en las secciones 0 y 2; todos los resultados son de Ott. |
| Dejar explícitas las columnas del modelo y excluir `fake_type` | Lista de entrada y de excluidas en Gold y en `model_columns.json`; el script comprueba que `fake_type` no está entre las entradas. También se excluye la columna `source` del CSV de Kaggle. |
| Partición por hotel, manteniendo la deduplicación | Nuevas columnas `split_hotel` y `group_fold` (validación cruzada por hotel), aplicadas después de deduplicar; se conserva `split_random` para el escenario de hoteles conocidos. Además se eliminan los casi duplicados. |
| Evaluar por fuente y tipo de generación si se incorpora Salminen | Recogido en `model_columns.json` (`evaluar_por`) y en Gold. |
| Hashes también para la descarga original de Ott | Hash del `.zip`, hash de conjunto y hash de cada `.txt` (Bronze). |
| Rechazar etiquetas desconocidas en lugar de convertirlas en veraces | Corregido en Silver y contado en `silver_report.json`; comprobado con etiquetas inválidas. |
| Revisar datos personales en el texto libre y documentar la muestra | Detección y marca `pii_flag`, muestra solo con reseñas sin marca, revisión manual y tabla de condiciones con su SHA-256 (sección 3). |
| *Mejora propia* | Comprobaciones automáticas en Gold, versiones del entorno en el manifiesto y hashes de los ficheros de salida, para que cualquiera pueda verificar que obtiene el mismo resultado. |

## Nota: encaje con proyectos afines

Antonio Rodríguez y Álvaro García trabajan también sobre reseñas: la priorización y respuesta, y la clasificación de sentimiento y problemas recurrentes. Esta capa Gold usa un esquema mínimo (`review_id`, `text`, `rating`, `domain`) que sus módulos también podrían consumir. Si se decide colaborar, el detector podría actuar como filtro previo: marcar las reseñas que más se parecen a las manipuladas antes de analizar sentimiento o priorizar respuestas.
