# Entrega final · MVP funcional e integrado

**Proyecto:** Detector de Reseñas Manipuladas
**Autora:** Adriana González Atencia

**Resumen.** El resultado de mi proyecto es una aplicación web que cualquier persona puede abrir en el navegador, sin instalar nada: **[Abrir el MVP](https://adrianaagonz.github.io/TFM-DETECTOR-RESENAS/mockup/)**. La responsable de reputación de un hotel carga las reseñas de su establecimiento (un CSV o una reseña pegada) y la aplicación las ordena según cuánto se parecen a las reseñas etiquetadas como engañosas en el corpus de Ott. Para cada reseña muestra una puntuación de 0 a 100, su banda (baja, media o alta), las palabras que la explican y avisos cuando el resultado es incierto. La persona decide sobre cada reseña y exporta la cola en CSV. Por dentro funciona el modelo de la entrega 3 (TF-IDF con regresión logística, 88,3 % de acierto y ROC-AUC de 0,952 con hoteles que no vio al entrenar), entrenado sobre la capa Gold de la entrega 2. Este documento recoge el recorrido completo del proyecto, de la idea al MVP, y explica cómo está integrado y cómo se prueba.

![Pantalla principal del MVP](../mockup/capturas/pantalla_principal.png)

| Elemento | Dónde está |
|---|---|
| MVP en funcionamiento | **https://adrianaagonz.github.io/TFM-DETECTOR-RESENAS/mockup/** (también sin conexión: abrir [`docs/mockup/index.html`](../mockup/index.html) con doble clic) |
| Código del frontal | [`docs/mockup/`](../mockup/) |
| Datos (entrega 2) | [`src/pipeline.py`](../../src/pipeline.py) y [documento](02_datos_y_preparacion.md) |
| Modelo (entrega 3) | [`src/train_models.py`](../../src/train_models.py), [`src/predict.py`](../../src/predict.py), [`results/`](../../results/) y [documento](03_machine_learning.md) |
| Diseño (entrega 4) | [Documento](04_diseno_frontal_ux.md) y [capturas](../mockup/capturas/) |
| Conexión modelo → frontal | [`src/export_web.py`](../../src/export_web.py) y [`docs/mockup/modelo.js`](../mockup/modelo.js) |

---

## 1. El recorrido del proyecto

| Entrega | Qué hice | Qué decidí gracias a ella |
|---|---|---|
| 1 · [Ideas de producto](01_ideas_producto.md) | Propuse tres ideas que unen marketing, datos e IA: un índice de persuasión para textos de venta, las tácticas que generan compras que acaban en devolución y un detector de reseñas manipuladas. | — |
| 2 · [Datos y preparación](02_datos_y_preparacion.md) | Elegí la idea 3 y construí un flujo reproducible Bronze → Silver → Gold con el corpus de Ott. | Que la idea 3 era la única con problema, datos y variable objetivo (`is_fake`) que encajan sin supuestos, y que el resultado tenía que ser una **semejanza** con reseñas etiquetadas, no una prueba de fraude. |
| 3 · [Machine Learning](03_machine_learning.md) | Comparé siete modelos con validación cruzada por hotel y analicé sus errores. | Que el texto completo supera con mucho a las señales de estilo, y que la salida útil para el producto es una puntuación con bandas y explicación por palabras. |
| 4 · [Diseño del frontal y UX](04_diseno_frontal_ux.md) | Diseñé la experiencia como una cola de revisión y la construí en HTML con el modelo real. | Que el producto ordena y explica, y que la decisión es siempre de una persona. |
| **Final · MVP** (este documento) | Integré datos, modelo y frontal en una aplicación publicada y la comprobé de principio a fin. | Qué queda dentro del MVP y qué dejo como mejora. |

### 1.1 El problema y la usuaria

Las reseñas escritas por encargo, tanto los elogios pagados como los ataques de la competencia, distorsionan la prueba social en la que confían los consumidores. Desde 2024 la FTC prohíbe en EE. UU. comprar o publicar reseñas falsas, y en la Unión Europea la Directiva (UE) 2019/2161 las considera una práctica comercial desleal. Hoy, encontrarlas exige leerlo todo.

Me dirijo a la **responsable de reputación online de un hotel** (o de una agencia que gestiona varios), que recibe decenas o cientos de reseñas al mes y no es técnica. El segundo usuario es el equipo de moderación de una plataforma de reseñas. Lo que necesitan es saber **por dónde empezar y por qué**.

**Pregunta del proyecto:** dado el texto de una reseña, ¿cuánto se parece a las reseñas etiquetadas como engañosas en el corpus de referencia, y qué señales lingüísticas pesan más en esa semejanza?

### 1.2 Los datos (entrega 2)

- **Fuente principal:** Deceptive Opinion Spam Corpus (Ott et al., 2011, 2013), 1.600 reseñas de 20 hoteles de Chicago: 800 veraces y 800 engañosas escritas por encargo, equilibradas por polaridad. La ampliación con Salminen et al. (2022), reseñas generadas por IA, queda preparada en el código pero sin resultados.
- **Flujo Bronze → Silver → Gold** en [`src/pipeline.py`](../../src/pipeline.py): registra hashes de la fuente, unifica el esquema, rechaza etiquetas desconocidas, elimina 4 duplicados y 2 casi duplicados, marca 94 reseñas con posibles datos personales y crea particiones por hotel para que la validación sea honesta.
- **Resultado:** Gold con 1.594 reseñas (794 veraces y 800 engañosas) y 11 señales lingüísticas. El flujo es reproducible: dos ejecuciones dan exactamente los mismos ficheros. En el repositorio solo hay una muestra de 200 filas sin datos personales.
- **Primera lección:** la hipótesis inicial («el lenguaje emocional extremo delata la reseña falsa») no se confirmó con señales simples. La diferencia más clara fue el mayor uso de la primera persona en las reseñas engañosas.

### 1.3 El modelo (entrega 3)

Validé todos los modelos con **validación cruzada anidada por hotel**: el modelo siempre se evalúa con hoteles que no ha visto, que es la situación real del producto.

| Modelo | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Clase mayoritaria | 0,502 | 0,668 | 0,500 |
| Baseline: 11 señales lingüísticas + regresión logística | 0,634 | 0,637 | 0,685 |
| **TF-IDF (palabras y bigramas) + regresión logística, nombre del hotel oculto (elegido)** | **0,883** | **0,883** | **0,952** |

Elegí este modelo porque empata con la SVM lineal en acierto (F1 0,883 frente a 0,884), da probabilidades bien calibradas (Brier = 0,088) y cada palabra tiene un peso legible, lo que permite explicar cada puntuación. Ocultar el nombre del hotel (`hotelname`) evita que el modelo aprenda nombres concretos y no le resta acierto.

La salida para el producto es una **puntuación de semejanza de 0 a 100** con tres bandas, cuyo significado sale de la validación:

| Banda | Puntuación | Reseñas | De ellas, etiquetadas como engañosas |
|---|---|---|---|
| Alta | 70–100 | 40 % | 95 % |
| Media | 40–69 | 15 % | 55 % |
| Baja | 0–39 | 45 % | 8,5 % |

Revisando solo la banda alta se encuentra el 76 % de todas las reseñas engañosas. El modelo acierta menos con reseñas cortas (85,6 % con 102 palabras o menos, frente a un 89–90 % en las demás), y el producto lo avisa.

### 1.4 El diseño (entrega 4)

Diseñé el frontal como una **cola de revisión** con un flujo de cinco pasos: cargar → ver el resumen → revisar en orden → decidir → exportar. Las decisiones de diseño principales fueron:

- Mostrar una **semejanza**, nunca la palabra «falsa», y repetir junto a las acciones que la puntuación no es una prueba.
- Explicar cada puntuación con las **palabras que la suben y la bajan**, resaltadas en el texto.
- Convertir los límites del modelo en **comportamientos concretos**: no puntuar textos en otro idioma o de menos de 25 palabras, avisar en la banda media y en las reseñas cortas, y dar errores que dicen qué hacer.

---

## 2. El MVP

### 2.1 Qué hace

| Funcionalidad | Estado en el MVP |
|---|---|
| Cargar reseñas: ficha de ejemplo, subir un CSV (hasta 5.000 filas) o pegar una reseña | Funciona |
| Comprobaciones de ámbito: idioma inglés y mínimo de 25 palabras | Funciona |
| Puntuación de semejanza, banda y explicación por palabras con el modelo de la entrega 3 | Funciona, con los mismos resultados que `src/predict.py` |
| Resumen por bandas y progreso de la revisión | Funciona |
| Cola ordenada, filtros por banda, «solo pendientes» y búsqueda | Funciona |
| Avisos de resultado incierto (banda media) y de reseña corta | Funciona |
| Decisiones («Revisada: sin indicios» / «Pedir revisión a la plataforma») | Funciona |
| Exportar la cola en CSV con puntuación, banda, decisión y señales | Funciona |
| Publicado en una dirección web, sin instalación | https://adrianaagonz.github.io/TFM-DETECTOR-RESENAS/mockup/ |

Todo el análisis ocurre **en el navegador de la usuaria**: las reseñas que carga no se envían a ningún servidor. Para un producto que maneja opiniones de clientes, esto evita un riesgo de privacidad desde el diseño.

### 2.2 Cómo está integrado

```mermaid
flowchart LR
    R["Corpus de Ott<br/>(CSV de Kaggle)"] --> P["src/pipeline.py<br/>Bronze → Silver → Gold<br/>(entrega 2)"]
    P --> G["data/gold/reviews_gold.csv"]
    G --> T["src/train_models.py<br/>validación por hotel<br/>(entrega 3)"]
    T --> M["models/modelo_final.joblib<br/>TF-IDF + regresión logística"]
    M --> PR["src/predict.py<br/>salida JSON por reseña"]
    M --> X["src/export_web.py"]
    G --> X
    X --> W["docs/mockup/modelo_web.js<br/>vocabulario, idf y pesos"]
    X --> D["docs/mockup/demo_resenas.js<br/>ficha de ejemplo"]
    W --> F["MVP en el navegador<br/>docs/mockup/ (entrega 4)"]
    D --> F
    F --> E["CSV exportado<br/>con decisiones"]
```

- **Un solo modelo.** `src/export_web.py` toma el modelo entrenado y guarda su vocabulario (27.065 términos), el idf de cada término y su peso. `docs/mockup/modelo.js` repite en el navegador los mismos pasos que `src/predict.py`: oculta el nombre del negocio, calcula el TF-IDF con la misma tokenización y aplica la regresión. Lo comprobé con 14 textos y la puntuación y las palabras explicativas coinciden en todos.
- **Los mismos campos.** La salida de la entrega 3 (`puntuacion_semejanza`, `banda`, `senales_principales` y `aviso`) es exactamente lo que pinta la pantalla.
- **Los mismos límites.** Los cortes de banda (40 y 70), sus porcentajes, el mínimo de 25 palabras y el aviso de reseña corta salen de los resultados de las entregas 2 y 3.
- **Una ficha de ejemplo honesta.** Son 73 reseñas reales de un hotel del corpus, con el nombre cambiado a «Hotel Lakeview» y sin reseñas marcadas con posibles datos personales. Las puntúa un modelo entrenado **sin ese hotel**, como en la validación.

### 2.3 Resultado en la ficha de ejemplo

Con las 73 reseñas del Hotel Lakeview, el MVP pone 24 en banda alta, 19 en media y 30 en baja. Revisando solo la banda alta, un tercio de las reseñas, se encuentran 24 de las 38 reseñas engañosas del corpus, y las 24 de esa banda lo son. Es justo el uso para el que está pensado: leer primero un tercio de la ficha y encontrar ahí casi dos de cada tres reseñas escritas por encargo.

### 2.4 Comprobaciones que he hecho

| Prueba | Resultado |
|---|---|
| Misma puntuación en Python (`src/predict.py`) y en el navegador, con 14 textos | Coinciden la puntuación y las palabras explicativas en todos |
| Cargar la ficha de ejemplo | 73 reseñas: 24 alta, 19 media, 30 baja |
| Pegar una reseña de 43 palabras | Puntuación 19, banda baja, con aviso de reseña corta |
| Subir un CSV de 40 reseñas | Las 40 evaluadas, cola ordenada |
| Subir un CSV de 2.000 reseñas | 1.980 puntuadas y 20 marcadas como «No evaluable» al final de la cola, en unos segundos |
| Decidir y exportar | El CSV descargado tiene una fila por reseña con id, puntuación, banda, estado, palabras, señales y texto |
| Texto en español, texto de menos de 25 palabras, CSV sin columna de texto | Mensajes de error que explican el motivo y cómo resolverlo, sin puntuación |
| Errores de JavaScript durante todo el recorrido | Ninguno |

### 2.5 Cómo probarlo en dos minutos

1. Abrir https://adrianaagonz.github.io/TFM-DETECTOR-RESENAS/mockup/
2. Pulsar **Cargar Hotel Lakeview Chicago**: aparecen el resumen por bandas y la cola ordenada.
3. Abrir la primera reseña: puntuación, banda, palabras resaltadas y qué la sube y la baja.
4. Pulsar **Pedir revisión a la plataforma**: se abre la siguiente pendiente y el contador avanza.
5. Pulsar el filtro **Media** para ver el aviso de resultado incierto.
6. En **Pegar reseña**, escribir una reseña inventada en inglés y pulsar **Analizar reseña**.
7. Pulsar **Exportar cola (CSV)**.

---

## 3. Uso responsable y limitaciones

- **No decide por nadie.** El producto ordena y explica. No borra ni oculta reseñas, no acusa a nadie y no presenta la puntuación como prueba de fraude.
- **Semejanza, no verdad.** La etiqueta del corpus indica cómo se escribió la reseña (por encargo o publicada en una web de reseñas), no si alguien verificó la estancia.
- **Ámbito estrecho.** Validado con reseñas de hoteles de Chicago, en inglés. En otros sectores o idiomas la puntuación no tiene respaldo, y la cabecera de la aplicación lo dice.
- **Reseñas de 2011.** Las reseñas engañosas del corpus las escribieron personas por encargo. No representan del todo la manipulación actual, cada vez más hecha con IA generativa.
- **Solo texto.** No uso metadatos del autor (historial, fechas, número de reseñas), que en una plataforma real son señales muy útiles.

## 4. Mejoras futuras

| Mejora | Por qué no está en el MVP |
|---|---|
| Señal de texto generado por IA con Salminen et al. (2022) | Necesita un modelo evaluado por separado, para no mezclar dos tipos de manipulación |
| Guardar decisiones entre sesiones y trabajar en equipo | Necesita un servidor y una base de datos con usuarios |
| Elegir la columna del CSV desde un desplegable | Hoy la columna tiene que llamarse `texto`, `text`, `review` o `reseña` |
| Detector de idioma más robusto y aviso de reseñas de otros sectores | Hoy es una comprobación simple de palabras frecuentes en inglés |
| Conexión directa con las plataformas de reseñas | Depende de las API de cada plataforma |
| Prueba con cinco responsables de reputación reales | Tres tareas (encontrar qué revisar primero, explicar una puntuación y exportar), midiendo el tiempo hasta la primera decisión, los errores al leer la banda media y la escala SUS |

## 5. Conclusiones

Empecé el proyecto con una hipótesis de marketing, que el lenguaje emocional extremo delata una reseña falsa, y los datos me llevaron a otra conclusión: las señales de estilo sueltas se quedan cortas (63 % de acierto) y lo que funciona es el texto completo (88 %), sobre todo cuando se valida con hoteles nuevos. También aprendí que un buen modelo no basta para un producto útil: hizo falta traducir sus límites a la pantalla, explicar cada puntuación y dejar la decisión en manos de una persona. El MVP resultante cumple lo que prometí en la entrega 4: funciona con el modelo real, está publicado y se usa sin instalar nada.

## Reproducibilidad

```bash
pip install -r requirements.txt
# Descargar el corpus de Ott en data/raw/ (ver data/README.md)
python src/pipeline.py --sample   # entrega 2: genera data/gold/
python src/train_models.py        # entrega 3: entrena y guarda models/modelo_final.joblib
python src/predict.py "texto de la reseña" --negocio "Nombre del hotel"
python src/export_web.py          # MVP: genera docs/mockup/modelo_web.js y demo_resenas.js
# Abrir docs/mockup/index.html en el navegador
```

## Referencias

- Ott, M., Choi, Y., Cardie, C., & Hancock, J. T. (2011). *Finding Deceptive Opinion Spam by Any Stretch of the Imagination*. ACL.
- Ott, M., Cardie, C., & Hancock, J. T. (2013). *Negative Deceptive Opinion Spam*. NAACL.
- Salminen, J., Kandpal, C., Kamel, A. M., Jung, S., & Jansen, B. J. (2022). *Creating and detecting fake reviews of online products*. Journal of Retailing and Consumer Services, 64, 102771.
- Federal Trade Commission (2024). *Trade Regulation Rule on the Use of Consumer Reviews and Testimonials* (16 CFR Part 465).
- Directiva (UE) 2019/2161 del Parlamento Europeo y del Consejo, de 27 de noviembre de 2019.
- Brooke, J. (1996). *SUS: A "quick and dirty" usability scale*. Usability Evaluation in Industry.
