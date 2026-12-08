# Entrega 3 · Machine Learning

**Proyecto:** Detector de Reseñas Manipuladas
**Autora:** Adriana González Atencia

**Resumen.** He entrenado y comparado siete modelos sobre la capa Gold de la entrega 2 (1.594 reseñas de 20 hoteles). El modelo elegido, TF-IDF de palabras y bigramas con regresión logística, se evalúa siempre con hoteles que no ha visto al entrenar: acierta el 88,3 % de las reseñas (F1 = 0,883, ROC-AUC = 0,952), frente al 63,4 % del baseline de señales lingüísticas (F1 = 0,637, ROC-AUC = 0,685). Su salida es una puntuación de semejanza de 0 a 100, con una banda (baja, media o alta) y las palabras que más la explican. En la banda alta, el 95 % de las reseñas son engañosas según el corpus. Sirve para priorizar qué reseñas revisa una persona, no para decidir sola que una reseña es fraudulenta.

| Elemento | Dónde está |
|---|---|
| Código de los experimentos | [`src/train_models.py`](../../src/train_models.py) (y [`src/features.py`](../../src/features.py)) |
| Salida para el producto | [`src/predict.py`](../../src/predict.py) y [`results/ejemplo_salida_producto.json`](../../results/ejemplo_salida_producto.json) |
| Métricas y comparación | [`results/`](../../results/) (tablas `.csv`, `resumen.json` y figuras) |
| Datos de entrada | Gold de la [entrega 2](02_datos_y_preparacion.md): `data/gold/reviews_gold.csv` y `data/gold/model_columns.json` |

---

## 1. Qué problema resuelve el modelo

**Funcionalidad del producto.** El producto recibe reseñas de un establecimiento y las ordena según cuánto se parecen a las reseñas etiquetadas como engañosas en un corpus de referencia. Sin Machine Learning, una persona tendría que leer todas las reseñas para encontrar las sospechosas. Las reglas fijas (por ejemplo, "muchas exclamaciones" o "muchos superlativos") se quedan cortas, como muestra el baseline de la sección 3.

**Quién usa el resultado y para qué.**

| Usuario | Decisión o acción que permite |
|---|---|
| Equipo de moderación de una plataforma de reseñas | Decidir qué reseñas revisar primero. Con la banda alta revisa un 40 % de las reseñas y encuentra en ellas tres de cada cuatro reseñas engañosas del corpus. |
| Responsable de reputación de un hotel o una pyme | Ver qué reseñas de su ficha merecen una revisión o una consulta a la plataforma, y por qué palabras. |

La acción es siempre **revisar**, nunca borrar automáticamente. Como expliqué en la entrega 2, la etiqueta del corpus indica cómo se escribió la reseña (por encargo o publicada en TripAdvisor), no si hubo fraude.

**Tipo de problema.** Clasificación binaria de texto con salida probabilística e interpretable. El producto no usa la clase (0 o 1) sino la **puntuación**, porque lo que necesita es ordenar y priorizar.

---

## 2. Datos de entrada y salida

Parto directamente de la capa Gold de la entrega 2, sin repetir la adquisición. El script comprueba al empezar que Gold cumple las condiciones de la entrega 2 (textos únicos, `fake_type` fuera de las entradas, cada hotel en un solo grupo de validación) y se detiene si alguna falla.

| Papel | Columnas | Comentario |
|---|---|---|
| **Entrada del modelo elegido** | `text` | Texto completo de la reseña. Los nombres de los hoteles se sustituyen por la palabra `hotelname` (ver más abajo). |
| Entrada del baseline | 11 señales lingüísticas de Gold (`n_words`, `first_person_ratio`, `superlative_ratio`, `exclam_ratio`, etc.) | Lista cerrada en `model_columns.json`. |
| **Variable objetivo** | `is_fake` | 1 = engañosa, 0 = veraz según el corpus. 800 y 794 reseñas: clases equilibradas. |
| Particiones | `group_fold`, `split_hotel`, `split_random` | Solo para separar entrenamiento y prueba. |
| Análisis de errores | `hotel`, `polarity`, `n_words` | No entran al modelo. |
| Excluidas | `fake_type`, `source`, `review_id`, `rating`, `pii_flag` | Motivo de cada una en `model_columns.json`. |

**Qué estará disponible en el momento de uso.** Cuando el producto puntúe una reseña nueva solo tendrá su texto y el nombre del negocio. Por eso el modelo elegido usa solo el texto. No uso la puntuación en estrellas, la polaridad ni datos del revisor, porque o no existen en Ott o no estarán garantizados en el producto.

**Riesgos que controlo**

| Riesgo | Cómo lo controlo |
|---|---|
| **Fuga de la etiqueta** | `fake_type` y la columna de origen de Kaggle (MTurk, TripAdvisor) revelan la respuesta. La primera está excluida en `model_columns.json` y la segunda ni siquiera llega a Silver. |
| **Fuga entre entrenamiento y prueba** | Gold ya no tiene duplicados ni casi duplicados (entrega 2). El vocabulario TF-IDF y el escalado se ajustan dentro de cada vuelta, solo con los datos de entrenamiento. Los hiperparámetros se eligen con una validación interna que tampoco ve los hoteles de prueba. |
| **Memorizar el hotel en lugar del estilo** | Cada vuelta de evaluación prueba con 4 hoteles que el modelo no ha visto. En el modelo elegido sustituyo además el nombre del hotel por `hotelname`. Así aprende "la reseña nombra al hotel", que sirve para cualquier negocio, y no "la reseña nombra al Hilton". |
| **Sesgo de polaridad** | Ott está equilibrado por polaridad, y en la sección 4 compruebo que el modelo funciona igual con reseñas positivas y negativas. |
| **Sesgo de plataforma** | Las reseñas veraces vienen de TripAdvisor y las engañosas de Mechanical Turk. Parte de lo que aprende el modelo es la diferencia entre esas dos formas de escribir (por ejemplo, `priceline` solo aparece en reseñas veraces). Lo trato como limitación en la sección 4. |
| **Calidad y privacidad** | Gold ya está limpia (entrega 2). En los ejemplos de error que muestro solo uso reseñas sin marca de posibles datos personales (`pii_flag = 0`), y en extracto. |

**Salida.** Para cada reseña, una puntuación de 0 a 100 (la probabilidad estimada multiplicada por 100), su banda y las palabras que más suben y bajan la puntuación (detalle en la sección 5).

---

## 3. Baseline y selección de modelos

Comparo modelos sencillos e interpretables, de menos a más complejos. Con 1.594 reseñas, el objetivo es saber si el texto aporta algo frente a las señales de la entrega 2, no usar el algoritmo más complejo.

| Modelo | Por qué lo pruebo |
|---|---|
| `mayoritaria` | Referencia trivial: siempre predice la clase más frecuente. Marca el suelo. |
| **`senales_lr` (baseline)** | Regresión logística sobre las 11 señales lingüísticas de Gold. Es la hipótesis de partida del proyecto: ¿bastan los marcadores de estilo (primera persona, superlativos, exclamaciones, afecto)? |
| `tfidf_nb` | TF-IDF de palabras y bigramas con Naive Bayes, el clasificador de texto clásico más simple. |
| `tfidf_lr` | TF-IDF con regresión logística: lineal, da probabilidades y cada palabra tiene un peso legible. |
| **`tfidf_lr_sin_hotel`** | Igual que el anterior, pero con el nombre del hotel sustituido por `hotelname`. |
| `tfidf_svm` | TF-IDF con SVM lineal, el enfoque del estudio original de Ott et al. (2011). |
| `tfidf_senales_lr` | TF-IDF más las 11 señales, para ver si las señales añaden algo al texto. |

Configuración común: TF-IDF con unigramas y bigramas, palabras que aparezcan en al menos 2 reseñas y frecuencia sublineal. El hiperparámetro de regularización (`C` o `alpha`) se elige en cada vuelta con validación interna por hotel (sección 4). Los valores elegidos están en [`results/hiperparametros_elegidos.json`](../../results/hiperparametros_elegidos.json). No pruebo todavía embeddings ni transformers: el modelo lineal ya alcanza el nivel de la literatura con este corpus, y un modelo mucho más pesado perdería la explicación por palabras, que el producto necesita.

---

## 4. Validación y evaluación

### 4.1 Estrategia de validación

- **Validación cruzada anidada por hotel** (evaluación principal). En la vuelta externa uso los 5 grupos de hoteles que preparé en la entrega 2 (`group_fold`, 4 hoteles por grupo). Cada grupo hace una vez de prueba y los otros 16 hoteles entrenan. Dentro del entrenamiento, una validación interna de 4 vueltas, también por hotel, elige el hiperparámetro. Así, cada una de las 1.594 reseñas recibe una predicción de un modelo que nunca vio ni esa reseña ni ningún otro texto de su hotel. Este esquema reproduce el del estudio original de Ott et al., que también separa por hotel.
- **Particiones fijas de la entrega 2** (comprobación). Entreno con `train` + `val` y evalúo una sola vez en `test`, en los dos escenarios: `split_hotel` (3 hoteles nuevos: hyatt, omni y palmer) y `split_random` (hoteles conocidos).
- **Incertidumbre.** Intervalos de confianza del 95 % por bootstrap (1.000 remuestreos de reseñas), desviación entre las 5 vueltas y prueba de McNemar para comparar dos modelos sobre las mismas reseñas.

**Métricas.** Las clases están equilibradas, así que la exactitud es interpretable. Aun así, me fijo en:
- **ROC-AUC**, porque el producto usa la puntuación para ordenar;
- **precisión**, porque una reseña veraz marcada como sospechosa perjudica a un cliente real;
- **recall y F1** de la clase engañosa;
- **Brier**, porque la puntuación se muestra al usuario y debe estar bien calibrada.

### 4.2 Resultados fuera de entrenamiento (validación cruzada por hotel)

| Modelo | Exactitud | Precisión | Recall | F1 (IC 95 %) | ROC-AUC (IC 95 %) | Brier |
|---|---|---|---|---|---|---|
| mayoritaria | 0,502 | 0,502 | 1,000 | 0,668 | 0,500 | 0,498 |
| **senales_lr (baseline)** | 0,634 | 0,633 | 0,641 | 0,637 (0,611–0,663) | 0,685 (0,659–0,710) | 0,225 |
| tfidf_nb | 0,866 | 0,829 | 0,925 | 0,874 (0,856–0,891) | 0,952 (0,943–0,962) | 0,143 |
| tfidf_lr | 0,883 | 0,896 | 0,869 | 0,882 (0,864–0,899) | 0,950 (0,940–0,959) | 0,099 |
| **tfidf_lr_sin_hotel (elegido)** | **0,883** | **0,886** | **0,881** | **0,883 (0,867–0,900)** | **0,952 (0,943–0,962)** | **0,088** |
| tfidf_svm | 0,885 | 0,899 | 0,869 | 0,884 (0,867–0,899) | 0,952 (0,943–0,961) | – |
| tfidf_senales_lr | 0,871 | 0,873 | 0,870 | 0,872 (0,854–0,888) | 0,944 (0,934–0,955) | 0,093 |

Tabla completa, con la desviación por vuelta y las pruebas estadísticas: [`results/comparacion_modelos_cv.csv`](../../results/comparacion_modelos_cv.csv) y [`results/metricas_por_fold.csv`](../../results/metricas_por_fold.csv).

![Comparación de modelos](../../results/figuras/comparacion_modelos.png)

**Comparación con el baseline**

- **Las señales lingüísticas tienen información, pero no bastan.** El baseline supera claramente al azar (ROC-AUC de 0,685 frente a 0,500): las reseñas engañosas usan más primera persona (6,8 % de las palabras frente a 5,1 %). Aun así, falla en más de una de cada tres reseñas.
- **El texto completo mejora mucho y de forma estable.** El modelo elegido sube la ROC-AUC en 0,27 puntos (IC 95 % de la diferencia: 0,24–0,29) y la exactitud en 25 puntos. La diferencia es significativa (McNemar, p < 0,001) y se repite en las 5 vueltas: la ROC-AUC del modelo elegido va de 0,952 a 0,959 según el grupo de hoteles.
- **Añadir las 11 señales al texto no ayuda** (0,944 frente a 0,950 sin ellas). Lo que miden ya está en las palabras: la primera persona, por ejemplo, aparece como `my` entre los términos con más peso.
- **Los cuatro modelos de texto están empatados en exactitud.** Entre el elegido, `tfidf_lr` y `tfidf_svm`, McNemar no encuentra diferencias (p = 1,00 y p = 0,77). Naive Bayes tiene la misma ROC-AUC, pero menos precisión (0,829): marca como sospechosas más reseñas veraces, y su puntuación está peor calibrada (Brier 0,143).
- **Referencia externa.** Ott et al. (2011) obtuvieron cerca de un 90 % de exactitud con SVM y bigramas en las reseñas positivas de este corpus. Mi 88,3 % sobre las 1.594 reseñas, positivas y negativas, y con hoteles no vistos, está en ese nivel.

### 4.3 Comprobación en las particiones fijas de la entrega 2

| Partición de prueba | Modelo | Exactitud | Precisión | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| `split_hotel` (3 hoteles nuevos, 237 reseñas) | baseline | 0,625 | 0,645 | 0,575 | 0,608 | 0,703 |
| | **elegido** | **0,911** | **0,938** | **0,883** | **0,910** | **0,963** |
| `split_random` (hoteles conocidos, 240 reseñas) | baseline | 0,646 | 0,647 | 0,642 | 0,644 | 0,697 |
| | **elegido** | **0,921** | **0,924** | **0,917** | **0,921** | **0,975** |

Los resultados coinciden con la validación cruzada. El test con hoteles conocidos da algo más que con hoteles nuevos, como era de esperar. Con solo 3 hoteles en el test, la cifra de `split_hotel` varía bastante según qué hoteles toquen, y por eso la evaluación principal es la validación cruzada.

### 4.4 Análisis de errores del modelo elegido

**Matriz de confusión** (predicciones fuera de entrenamiento de las 1.594 reseñas, umbral 0,5):

| | Predicha veraz | Predicha engañosa |
|---|---|---|
| **Veraz en el corpus** | 703 | 91 (falsos positivos) |
| **Engañosa en el corpus** | 95 (falsos negativos) | 705 |

Los errores están repartidos casi por igual entre las dos clases.

**Dónde falla más** ([`results/errores_por_grupo.csv`](../../results/errores_por_grupo.csv))

| Grupo | Exactitud | ROC-AUC | Lectura |
|---|---|---|---|
| Reseñas positivas / negativas | 0,890 / 0,877 | 0,956 / 0,949 | Sin sesgo de polaridad relevante: el modelo no confunde "negativa" con "engañosa". |
| Reseñas cortas / medias / largas (terciles de palabras) | 0,856 / 0,893 / 0,902 | 0,934 / 0,955 / 0,966 | Con menos texto hay menos señales: las reseñas cortas son el punto débil. |
| Peor y mejor hotel | Sofitel 0,788 · Hard Rock 0,950 | 0,902 · 0,991 | La calidad varía según el hotel aunque todos queden por encima de 0,90 de ROC-AUC. |

**Qué aprende el modelo** ([`results/terminos_mas_influyentes.csv`](../../results/terminos_mas_influyentes.csv))

![Términos más influyentes](../../results/figuras/terminos_mas_influyentes.png)

- **Suben la puntuación** las palabras de la experiencia personal y del contexto genérico: `chicago`, `hotelname`, `my`, `my stay`, `luxury`, `vacation`, `experience`, `husband`. Por ejemplo, `chicago` aparece en el 77 % de las reseñas engañosas y en el 44 % de las veraces, y `luxury` en el 12 % frente al 1 %.
- **Bajan la puntuación** los detalles concretos y espaciales: `location`, `floor`, `small`, `bathroom`, `street`, `breakfast`, `rate`. Por ejemplo, `floor` aparece en el 20 % de las veraces y en el 6 % de las engañosas.
- Coincide con lo que describieron Ott et al. (2011): quien no ha estado en el hotel rellena con el nombre del hotel, la ciudad y el motivo del viaje, y da pocos detalles del espacio. Son **marcadores lingüísticos** del texto, no la intención ni la emoción real de quien escribe.

**Errores típicos** (extractos en [`results/errores_ejemplos.csv`](../../results/errores_ejemplos.csv), solo reseñas sin datos personales)

- **Falsos positivos (veraces con puntuación alta):** relatos personales y entusiastas de un viaje familiar, una boda o un aniversario, que nombran el hotel y la ciudad. Un huésped real que escribe en tono narrativo se parece al estilo de las reseñas por encargo. Este es el error que más cuidado exige en el producto.
- **Falsos negativos (engañosas con puntuación baja):** reseñas inventadas que imitan detalles concretos (precios, la calefacción, el gimnasio, el portal donde se reservó). Cuando quien escribe por encargo da detalles del espacio, el modelo deja de distinguirla.

**Calibración y bandas de puntuación.** Las bandas las fijé antes de evaluar (0–39 baja, 40–69 media, 70–100 alta), para no ajustarlas a los resultados:

| Banda | Reseñas | % del total | % engañosas en el corpus |
|---|---|---|---|
| Baja (0–39) | 716 | 45 % | 8,5 % |
| Media (40–69) | 235 | 15 % | 54,5 % |
| Alta (70–100) | 643 | 40 % | 95,0 % |

![Calibración](../../results/figuras/calibracion.png)

La puntuación está razonablemente calibrada (Brier 0,088). En los extremos es algo prudente: con una puntuación media de 0,75, la proporción real de engañosas es del 84 %. Las bandas, por tanto, no exageran el riesgo.

**¿Mejoraría con más datos?** La curva de aprendizaje ([`results/curva_aprendizaje.csv`](../../results/curva_aprendizaje.csv)) pasa de una ROC-AUC de 0,920 con el 25 % del entrenamiento a 0,956 con el 100 %, y sigue subiendo poco a poco. Más reseñas del mismo tipo darían una mejora pequeña. Lo que más limita al modelo es la cobertura del corpus, no su tamaño.

### 4.5 Limitaciones importantes

1. **Un solo dominio y un solo idioma:** hoteles de Chicago, en inglés. Fuera de ahí (restaurantes, productos, reseñas en español), el modelo no está validado.
2. **Un solo tipo de engaño:** reseñas escritas por encargo en 2011–2013. No he medido nada sobre reseñas generadas con modelos de lenguaje actuales. Esa es la ampliación con Salminen et al. (2022), que evaluaré por separado.
3. **Sesgo de plataforma:** las veraces vienen de TripAdvisor y las engañosas de Mechanical Turk, así que parte de la señal es "cómo escribe un huésped en TripAdvisor" (`priceline`, `reviews`). En otra plataforma, esa parte puede no funcionar.
4. **La sustitución del nombre del hotel depende de una lista de nombres:** una variante mal escrita (por ejemplo, "Affnia" en lugar de "Affinia") se escapa. En el producto el nombre del negocio se conoce y se sustituye antes de puntuar, pero las erratas seguirán escapándose.
5. **La etiqueta no es fraude:** una puntuación alta es semejanza con reseñas escritas por encargo, no una prueba.

---

## 5. Decisión y uso en el producto

**Solución elegida: `tfidf_lr_sin_hotel`, TF-IDF de palabras y bigramas con regresión logística y el nombre del negocio sustituido por `hotelname`.** El modelo final se entrena con las 1.594 reseñas de Gold (C = 10, elegido por validación cruzada por hotel) y se guarda en `models/modelo_final.joblib` al ejecutar el script.

**Por qué este y no otro**

- **Exactitud:** está empatado con el mejor modelo (SVM) y con `tfidf_lr`, y supera al baseline en 25 puntos de exactitud y 0,27 de ROC-AUC.
- **Puntuación utilizable:** da una probabilidad con la mejor calibración de todos los modelos (Brier 0,088). La SVM no da probabilidades, y Naive Bayes da peor precisión y peor calibración.
- **Explicable:** cada palabra tiene un peso, así que puedo mostrar al usuario por qué una reseña tiene esa puntuación.
- **Sirve para cualquier negocio:** al sustituir el nombre del hotel, el modelo no depende de los 20 hoteles del corpus. Con el mismo rendimiento, prefiero la variante que generaliza mejor.
- **Ligero:** se entrena en segundos y puntúa una reseña al instante, sin GPU.

**¿Es suficiente para el MVP?** Sí, para un MVP acotado a **reseñas de hoteles en inglés** cuyo uso sea **priorizar la revisión humana**. Con la banda alta, una persona revisa el 40 % de las reseñas y en ellas encuentra el 76 % de las engañosas del corpus, con un 95 % de acierto. No es suficiente para borrar reseñas automáticamente, ni para otros sectores o idiomas sin volver a validar.

**Salida que consumirá el frontal.** Un JSON por reseña (ejemplos reales en [`results/ejemplo_salida_producto.json`](../../results/ejemplo_salida_producto.json); para una reseña nueva: `python src/predict.py "texto" --negocio "Nombre del hotel"`):

```json
{
  "review_id": "abfb23052da5a3b0",
  "puntuacion_semejanza": 98,
  "banda": "alta",
  "senales_principales": {
    "suben_la_puntuacion": [{"termino": "hotelname chicago", "contribucion": 0.345},
                            {"termino": "my", "contribucion": 0.336},
                            {"termino": "chicago", "contribucion": 0.302}],
    "bajan_la_puntuacion": [{"termino": "star", "contribucion": -0.099},
                            {"termino": "restaurants", "contribucion": -0.076},
                            {"termino": "on the", "contribucion": -0.072}]
  },
  "aviso": "Semejanza con reseñas etiquetadas como engañosas en un corpus académico de hoteles. No demuestra fraude: sirve para priorizar una revisión humana."
}
```

| Campo | Significado | Cómo lo muestra el frontal |
|---|---|---|
| `puntuacion_semejanza` | 0–100. Cuánto se parece el texto a las reseñas engañosas del corpus. | Número y barra, sin la palabra "falsa". |
| `banda` | baja (0–39), media (40–69) o alta (70–100). | Color y orden de la cola de revisión: primero la alta. |
| `senales_principales` | Palabras de la reseña que más suben o bajan la puntuación. | Resaltadas en el texto, para que quien revisa vea el porqué. |
| `aviso` | Límite de lo que afirma el resultado. | Siempre visible junto a la puntuación. |

**Cautelas para el uso**

- Mostrar siempre "semejanza", nunca "reseña falsa".
- No ocultar ni borrar reseñas solo por la puntuación: la decisión final es de una persona.
- Tratar con prudencia las reseñas cortas y las narrativas muy personales (bodas, viajes familiares), que concentran los errores.
- Si la reseña no está en inglés o no es de hostelería, no mostrar puntuación, o avisar de que el modelo no está validado para ese caso.

**Siguientes pasos**

- Evaluar el mismo enfoque con Salminen et al. (2022), por separado, para medir si detecta texto generado por máquina.
- Comparar con un modelo de embeddings solo si mejora de forma significativa sin perder la explicación por palabras.
- Diseñar en el frontal la cola de revisión a partir de esta salida.

---

## Reproducibilidad

```bash
pip install -r requirements.txt
python src/pipeline.py          # entrega 2: genera data/gold/ (requiere data/raw/deceptive-opinion.csv)
python src/train_models.py      # entrega 3: experimentos, results/ y models/modelo_final.joblib (unos 3 minutos)
python src/predict.py "texto de una reseña" --negocio "Nombre del hotel"
```

- **Datos:** Gold con SHA-256 `60d1b9ad4b112b186248f642471a0779a947a87bcaadd93f2ca0556bef02e2d1`, generado a partir del CSV de Kaggle cuyo hash figura en `data/README.md`.
- **Semilla:** 42 en todo el proceso.
- **Versiones:** Python 3.13, scikit-learn 1.9, pandas 3.0 y numpy 2.5 (registradas en `results/resumen.json`).

## Referencias

- Ott, M., Choi, Y., Cardie, C., & Hancock, J. T. (2011). *Finding Deceptive Opinion Spam by Any Stretch of the Imagination*. ACL.
- Ott, M., Cardie, C., & Hancock, J. T. (2013). *Negative Deceptive Opinion Spam*. NAACL.
- Salminen, J., Kandpal, C., Kamel, A. M., Jung, S., & Jansen, B. J. (2022). *Creating and detecting fake reviews of online products*. Journal of Retailing and Consumer Services, 64, 102771.
