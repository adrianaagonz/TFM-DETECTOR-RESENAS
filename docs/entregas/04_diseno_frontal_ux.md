# Entrega 4 · Diseño del frontal y experiencia de usuario

**Proyecto:** Detector de Reseñas Manipuladas
**Autora:** Adriana González Atencia

**Resumen.** He diseñado el frontal como una **cola de revisión**: la persona carga las reseñas de su establecimiento, el producto las ordena por semejanza con las reseñas etiquetadas como engañosas del corpus y, para cada una, muestra la puntuación, lo que significa esa puntuación y las palabras que la explican, junto con dos decisiones posibles. El mockup no es solo una imagen: es un prototipo en HTML que funciona en el navegador con el modelo real de la entrega 3. Para 14 textos de prueba da exactamente la misma puntuación y las mismas palabras explicativas que `src/predict.py`. En la ficha de ejemplo (73 reseñas de un hotel que el modelo no vio al entrenar), revisando solo la banda alta, un tercio de las reseñas, se encuentran 24 de las 38 reseñas engañosas del corpus, y las 24 de esa banda lo son.

![Pantalla principal del frontal](../mockup/capturas/pantalla_principal.png)

| Elemento | Dónde está |
|---|---|
| Prototipo navegable (mockup) | **[Abrir el prototipo en el navegador](https://adrianaagonz.github.io/TFM-DETECTOR-RESENAS/mockup/)**. Código en [`docs/mockup/`](../mockup/index.html); también se abre con doble clic en `index.html`, sin conexión |
| Capturas del mockup | [`docs/mockup/capturas/`](../mockup/capturas/) |
| Conexión con el modelo | [`src/export_web.py`](../../src/export_web.py) exporta el modelo de la entrega 3 y la ficha de ejemplo; [`docs/mockup/modelo.js`](../mockup/modelo.js) puntúa igual que [`src/predict.py`](../../src/predict.py) |
| Entregas anteriores | [Datos (entrega 2)](02_datos_y_preparacion.md) · [Machine Learning (entrega 3)](03_machine_learning.md) |

---

## 1. Utilidad y valor del producto

**A quién me dirijo.** La usuaria principal es la **responsable de reputación online de un hotel**, o de una agencia que gestiona las fichas de varios hoteles. Recibe decenas o cientos de reseñas al mes, no tiene tiempo de leerlas todas con atención y no es técnica: necesita saber por dónde empezar y por qué. El segundo usuario es el **equipo de moderación de una plataforma de reseñas**, con el mismo flujo y más volumen.

**Qué problema resuelve.** Las reseñas escritas por encargo, tanto los elogios pagados como los ataques de la competencia, distorsionan la prueba social de un negocio. Desde 2024 la FTC prohíbe en EE. UU. comprar o publicar reseñas falsas, y en la Unión Europea la Directiva (UE) 2019/2161 las considera una práctica comercial desleal. Hoy, detectarlas exige leer todo. El producto no decide qué reseña es falsa: **ordena** las reseñas para que la persona lea primero las que más se parecen a las reseñas engañosas del corpus, y le enseña en qué palabras se basa ese parecido.

**Funcionalidades esenciales del MVP**

| Funcionalidad | Qué aporta a la usuaria | De dónde sale |
|---|---|---|
| Cargar reseñas: subir un CSV o pegar una reseña | Analiza toda su ficha de una vez, o una reseña concreta que le ha llamado la atención | Entrada del modelo: solo el texto y el nombre del negocio (entrega 3, apartado 2) |
| Puntuación de semejanza (0–100) y banda | Sabe cuánto se parece cada reseña a las engañosas del corpus, en una escala fácil de leer | `puntuacion_semejanza` y `banda` de `product_output` (entrega 3) |
| Cola de revisión ordenada y filtrable | Empieza por las reseñas de banda alta y no pierde tiempo con las demás | Orden por puntuación |
| Explicación por palabras | Entiende por qué la reseña tiene esa puntuación y puede discrepar con criterio | `senales_principales` (entrega 3) |
| Decisión y exportación | Deja constancia de lo revisado y se lleva un CSV para documentar su consulta a la plataforma | Nuevo en el frontal |
| Comprobaciones de ámbito | No recibe puntuaciones sin sentido (otro idioma o textos demasiado cortos) | Límites de validez de la entrega 3 |

**Qué podrá decidir gracias a los resultados**

1. **Qué reseñas revisar primero.** Según la validación de la entrega 3, en la banda alta el 95 % de las reseñas son engañosas según el corpus. Revisando solo esa banda (el 40 % de las reseñas) se encuentra el 76 % de todas las engañosas.
2. **Si pedir a la plataforma que revise una reseña**, con un argumento concreto (las señales lingüísticas que la acercan a las reseñas escritas por encargo) en lugar de una sospecha.
3. **Qué reseñas dar por buenas tras leerlas**, sin volver a ellas en el siguiente análisis.

Lo que el producto **no** hace también forma parte del valor: no borra ni oculta reseñas, no acusa a nadie y no presenta la puntuación como prueba de fraude. La decisión final es siempre de una persona.

---

## 2. Flujo de usuario

He buscado el flujo más corto posible: **cargar → ver el resumen → revisar en orden → decidir → exportar**. Hacen falta una carga y dos clics por reseña.

```mermaid
flowchart LR
    A["1 · Cargar reseñas<br/>CSV o texto pegado<br/>+ nombre del negocio"] --> B{"¿Se puede evaluar?<br/>inglés y 25 palabras o más"}
    B -- No --> E["Mensaje claro<br/>de por qué no y qué hacer"]
    E --> A
    B -- Sí --> C["2 · Resumen<br/>cuántas hay en cada banda"]
    C --> D["3 · Cola de revisión<br/>ordenada de mayor a menor semejanza"]
    D --> F["4 · Detalle<br/>puntuación, banda, palabras resaltadas<br/>y avisos de incertidumbre"]
    F --> G{"Decisión de la persona"}
    G -- "Sin indicios" --> H["Siguiente pendiente"]
    G -- "Pedir revisión a la plataforma" --> H
    H --> D
    D --> I["5 · Exportar la cola en CSV<br/>con puntuación, banda y decisión"]
```

| Paso | Qué hace la usuaria | Qué recibe | Zona de la pantalla |
|---|---|---|---|
| 1. Cargar | Escribe el nombre del negocio y sube el CSV de sus reseñas (o pega una sola). | Si algo falla, un mensaje que dice qué ha pasado y cómo arreglarlo. | 1 · Elige qué analizar |
| 2. Ver el resumen | Mira la barra de distribución y las tres tarjetas de banda. | Cuántas reseñas hay en cada banda y qué significa cada una, en una frase. | 2 · Resumen |
| 3. Recorrer la cola | Pulsa una tarjeta de banda o un filtro, o simplemente empieza por arriba. | Las reseñas ordenadas por semejanza, con su estado (pendiente o revisada). | 3 · Cola de revisión |
| 4. Revisar una reseña | Lee el texto con las palabras resaltadas y la explicación. | La puntuación con su lectura, las palabras que la suben y la bajan, y avisos si el resultado es incierto o la reseña es corta. | 4 · Detalle y decisión |
| 5. Decidir | Pulsa «Revisada: sin indicios» o «Pedir revisión a la plataforma». | La reseña cambia de estado y se abre la siguiente pendiente. El contador «X de 24 de banda alta revisadas» avanza. | 4 y 2 |
| 6. Después | Exporta la cola. | Un CSV con la puntuación, la banda, la decisión y las señales de cada reseña, para adjuntarlo a su consulta a la plataforma o a su informe mensual. | 3 · Exportar cola |

El flujo es viable con lo que ya existe: el modelo solo necesita el texto y el nombre del negocio, que son justo los datos que la usuaria tiene al exportar sus reseñas.

---

## 3. Diseño del frontal

He hecho el mockup en **HTML, CSS y JavaScript** ([`docs/mockup/index.html`](../mockup/index.html)). Elegí HTML en lugar de Figma porque así el diseño se puede usar: puntúa en el navegador con el modelo real de la entrega 3, y las capturas de este documento salen de ese mismo prototipo. Las reseñas de la ficha de ejemplo son reales (corpus de Ott) y su puntuación la calcula un modelo que **no vio ese hotel al entrenar**, igual que en la validación de la entrega 3. He cambiado el nombre real del hotel por uno ficticio, «Lakeview», y solo uso reseñas sin marca de posibles datos personales.

### Pantalla principal

La pantalla tiene cuatro zonas numeradas, en el orden en el que se usan:

1. **Elige qué analizar.** Tres pestañas: ficha de ejemplo, subir CSV y pegar una reseña. Solo pide el nombre del negocio (para ocultarlo antes de puntuar, como hace el modelo) y el texto.
2. **Resumen.** El número de reseñas analizadas, una barra con su reparto por bandas y tres tarjetas que dicen qué hacer con cada banda y qué significa, con el porcentaje real de la validación. A la derecha, el progreso: cuántas reseñas de banda alta lleva revisadas.
3. **Cola de revisión.** Una fila por reseña, ordenadas de mayor a menor semejanza: puntuación con minibarra y etiqueta de banda, extracto, número de palabras y estado. Filtros por banda, «solo pendientes» y búsqueda. Botón para exportar.
4. **Detalle y decisión.** La puntuación grande sobre una escala con los cortes 40 y 70, la frase que la interpreta, el texto con las palabras resaltadas, las cuatro señales que más la suben y la bajan, el aviso de alcance y las dos acciones.

### La cola mientras se revisa

Tras decidir sobre las cinco primeras reseñas, el estado de cada fila y el contador del resumen se actualizan, y el detalle pasa solo a la siguiente pendiente.

![Cola de revisión con decisiones tomadas](../mockup/capturas/cola_en_revision.png)

### Resultado incierto (banda media)

Con el filtro «Media» activo. El detalle añade un aviso amarillo: en esta banda las reseñas eran engañosas algo más de la mitad de las veces, así que la puntuación no inclina la balanza y no debe tratarse como indicio.

![Reseña de banda media con aviso de resultado incierto](../mockup/capturas/resultado_incierto.png)

### Reseña corta

Para reseñas de 102 palabras o menos (el tercio más corto del corpus), un aviso azul recuerda que con poco texto el modelo acierta menos.

![Reseña corta con aviso de fiabilidad menor](../mockup/capturas/resena_corta.png)

### Errores y casos que no se puntúan

![Mensajes de error: otro idioma, texto demasiado corto y CSV sin columna de texto](../mockup/capturas/estados_de_error.png)

**Cómo abrir el prototipo:** en https://adrianaagonz.github.io/TFM-DETECTOR-RESENAS/mockup/, o descargar el repositorio (botón verde *Code* → *Download ZIP*), descomprimirlo y abrir `docs/mockup/index.html` con doble clic. Funciona sin conexión. Para ver de nuevo los estados de las capturas basta con añadir al final de la dirección `#escena=incierta`, `#escena=corta`, `#escena=revisando`, `#escena=idioma`, `#escena=muycorta` o `#escena=csv`.

---

## 4. Experiencia de usuario

### 4.1 Claridad de la información

- **Un número, una banda y una frase.** La puntuación sola no dice qué hacer, así que va siempre acompañada de su banda y de una frase con el dato real de la validación («en esta banda, el 95 % de las reseñas estaban etiquetadas como engañosas»). Puedo dar esa frase porque el modelo está bien calibrado (Brier 0,088 en la entrega 3) y porque el porcentaje de cada banda se midió en la validación por hotel, con hoteles que el modelo no había visto.
- **Vocabulario honesto.** El producto habla de «semejanza» y de «señales», nunca de «reseña falsa». El aviso de alcance («no demuestra fraude: sirve para priorizar una revisión humana») está siempre visible junto a la puntuación, no escondido en un pie de página.
- **El porqué, sobre el propio texto.** Las palabras que suben la puntuación aparecen resaltadas en naranja y las que la bajan en azul. Así la persona ve la explicación donde está leyendo, sin tener que interpretar una tabla de pesos.
- **El ámbito, siempre a la vista.** La etiqueta «Validado para: reseñas de hoteles · en inglés» está en la cabecera. La interfaz está en español porque la usuaria es hispanohablante, pero las reseñas tienen que estar en inglés porque el modelo solo está validado con ellas.

### 4.2 Gráficos y controles elegidos

| Elemento | Por qué este y no otro |
|---|---|
| **Barra apilada** para el reparto por bandas | Compara tres cantidades de un vistazo y ocupa una línea. Un gráfico circular ocupa más y se lee peor. |
| **Tarjetas de banda clicables** | Cada una dice qué hacer («Revisar primero») además de cuántas hay. Al pulsarla filtra la cola: el resumen sirve también para navegar. |
| **Minibarra en cada fila** | Permite comparar puntuaciones al recorrer la lista sin leer números. |
| **Escala con cortes en 40 y 70** | Sitúa la puntuación respecto a los umbrales de las bandas, que se fijaron en la entrega 3 antes de evaluar. Hace visible que un 67 está al borde de la banda alta y un 41 al borde de la baja. |
| **Resaltado en el texto y barras de contribución** | Prefiero el resaltado a una nube de palabras porque mantiene el contexto. Las barras muestran el peso relativo de las cuatro señales principales sin enseñar coeficientes que la usuaria no necesita. |
| **Colores** | Naranja para la banda alta, ámbar para la media y gris para la baja. **No uso verde para la baja** a propósito: una puntuación baja no significa «auténtica», y el verde lo sugeriría. Las señales usan naranja y azul, un par que distinguen también las personas con daltonismo. El color nunca va solo: siempre lleva la palabra de la banda. |
| **Dos botones de decisión y «Siguiente pendiente»** | Son las dos decisiones reales de la usuaria. No hay botón de «borrar» ni de «marcar como falsa», porque el producto no debe invitar a esa conclusión. Tras decidir, la siguiente reseña se abre sola y el ritmo de trabajo es constante. |
| **Exportar a CSV** | Es el formato que la usuaria ya usa en Excel o Google Sheets y el que puede adjuntar a una consulta. |

### 4.3 Facilidad de uso

- **Una sola pantalla.** No hay navegación entre páginas. Las zonas están numeradas en el orden de uso.
- **Lo mínimo para empezar.** El nombre del negocio y el texto. El CSV acepta la columna `texto` o `text`, separador coma o punto y coma, y hasta 5.000 filas.
- **Ficha de ejemplo.** Permite entender el producto sin tener datos propios, por ejemplo en una demostración.
- **Accesible desde el teclado.** Los botones y pestañas tienen foco visible. Las etiquetas de texto acompañan siempre al color.
- **Privacidad.** El prototipo puntúa dentro del navegador: las reseñas no salen del ordenador de la usuaria.

### 4.4 Gestión de errores y resultados inciertos

Los límites del modelo los medí en la entrega 3. El frontal los traslada a comportamientos concretos:

| Situación | Qué hace el frontal | Por qué |
|---|---|---|
| El texto no parece estar en inglés | No muestra puntuación y explica el motivo. En un CSV, la fila queda como «No evaluable» al final de la cola. | El modelo solo está validado en inglés. Una puntuación sobre un texto en español no significaría nada. |
| Menos de 25 palabras | No muestra puntuación y dice cuántas palabras hacen falta. | El corpus no tiene reseñas de menos de 25 palabras. |
| Entre 25 y 102 palabras | Puntúa, con un aviso azul de fiabilidad menor. | En la validación, el modelo acierta un 85,6 % en las reseñas cortas, frente a un 89–90 % en las demás. |
| Banda media (40–69) | Puntúa, con un aviso amarillo de resultado incierto. | En esa banda solo el 55 % de las reseñas eran engañosas: casi una moneda al aire. |
| CSV sin columna de texto | Enumera las columnas que ha encontrado y dice cómo renombrar la correcta. | Un error que dice qué hacer se resuelve en un minuto. Uno genérico hace abandonar. |
| CSV de más de 5.000 filas o vacío | Mensaje con la causa y la solución (dividir el archivo). | Mantener el análisis rápido en el navegador. |
| Señales poco intuitivas, como «nombre del hotel» o «chicago» | Se muestran tal cual. | En la entrega 3 vi que las reseñas escritas por encargo nombran más el hotel y la ciudad. Enseñarlo permite a la usuaria detectar cuándo la puntuación se apoya en una señal débil y darle menos peso. Ocultarlo daría una falsa sensación de precisión. |
| Reseñas de otro sector | La etiqueta de ámbito de la cabecera lo advierte. | El modelo no puede saber de forma fiable si una reseña es de un hotel. Lo dejo como mejora (apartado 5). |

---

## 5. Continuidad hacia el MVP final

### 5.1 Qué implementaré para la presentación final y qué dejo como mejora

Como el mockup ya funciona con el modelo real, el MVP final parte de él en lugar de empezar de cero.

| Parte del frontal | Presentación final | Estado |
|---|---|---|
| Carga por CSV y por texto pegado, con las comprobaciones de idioma y longitud | Sí | Funciona en el prototipo |
| Puntuación, banda y explicación por palabras con el modelo de la entrega 3 | Sí | Funciona en el prototipo (mismos resultados que `src/predict.py`) |
| Resumen por bandas, cola ordenada, filtros y búsqueda | Sí | Funciona en el prototipo |
| Avisos de resultado incierto y de reseña corta | Sí | Funciona en el prototipo |
| Decisiones y exportación a CSV | Sí | Funciona en el prototipo |
| Publicación en una dirección web (GitHub Pages) para abrirla sin descargar nada | Sí | Publicado en https://adrianaagonz.github.io/TFM-DETECTOR-RESENAS/mockup/ |
| Guardar las decisiones entre sesiones y compartirlas en un equipo | No, mejora futura | Necesita un servidor y una base de datos con usuarios |
| Elegir la columna del CSV desde un desplegable, en lugar de renombrarla | No, mejora futura | — |
| Detector de idioma más robusto y aviso automático de reseñas de otros sectores | No, mejora futura | Hoy es una comprobación simple de palabras frecuentes en inglés |
| Conexión directa con las plataformas para descargar las reseñas | No, mejora futura | Depende de las API de cada plataforma |
| Señal de texto generado por IA (ampliación con Salminen et al., 2022) | No, mejora futura | Requiere un modelo evaluado por separado, como indiqué en la entrega 3 |
| Prueba con usuarias reales | Después del MVP | Cinco responsables de reputación con tres tareas (encontrar las reseñas que revisar primero, explicar por qué una reseña tiene su puntuación y exportar la cola). Mediré el tiempo hasta la primera decisión, los errores de interpretación de la banda media y la escala SUS. |

### 5.2 Cómo se conecta la interfaz con los datos y el modelo

```mermaid
flowchart LR
    G["Gold<br/>data/gold/reviews_gold.csv<br/>(entrega 2)"] --> T["src/train_models.py<br/>validación por hotel<br/>(entrega 3)"]
    T --> M["models/modelo_final.joblib<br/>TF-IDF + regresión logística"]
    M --> P["src/predict.py<br/>salida JSON por reseña"]
    M --> X["src/export_web.py"]
    G --> X
    X --> W["docs/mockup/modelo_web.js<br/>vocabulario, idf y pesos"]
    X --> Dm["docs/mockup/demo_resenas.js<br/>ficha de ejemplo"]
    W --> F["Frontal<br/>docs/mockup/index.html"]
    Dm --> F
```

- **El mismo modelo, sin reentrenar.** `src/export_web.py` toma `models/modelo_final.joblib` y guarda el vocabulario TF-IDF (27.065 términos), el idf de cada término y su peso en la regresión logística. `docs/mockup/modelo.js` repite en el navegador los pasos de `src/predict.py`: sustituye el nombre del negocio por `hotelname`, calcula el TF-IDF con la misma tokenización y aplica la regresión. Lo he comprobado con 14 textos (12 de la muestra de Gold y 2 escritos a mano): la puntuación y las palabras explicativas coinciden en todos.
- **Los mismos campos que definí en la entrega 3.** Cada campo de la salida JSON tiene su sitio en la pantalla:

| Campo de la salida (entrega 3) | Elemento del frontal |
|---|---|
| `puntuacion_semejanza` | Número grande del detalle, minibarra de la cola y orden de la cola |
| `banda` | Etiqueta de color, tarjetas del resumen, filtros y avisos de la banda media |
| `senales_principales` | Palabras resaltadas en el texto y barras «Lo que más la sube / la baja» |
| `aviso` | Recuadro gris fijo junto a las acciones |

- **Los mismos límites.** Los umbrales de las bandas (40 y 70), los porcentajes de cada banda, el mínimo de 25 palabras y el aviso de reseña corta (102 palabras o menos) salen de los resultados de las entregas 2 y 3, no de criterios nuevos.
- **Datos de la ficha de ejemplo.** Salen de Gold (entrega 2), filtrados por `pii_flag = 0`, y se puntúan con un modelo entrenado sin el hotel de la demo (los otros cuatro grupos de `group_fold`).

**Para reproducirlo:**

```bash
python src/pipeline.py          # entrega 2: genera data/gold/
python src/train_models.py      # entrega 3: entrena y guarda models/modelo_final.joblib
python src/export_web.py        # entrega 4: genera docs/mockup/modelo_web.js y demo_resenas.js
# Abrir docs/mockup/index.html en el navegador
```

## Referencias

- Ott, M., Choi, Y., Cardie, C., & Hancock, J. T. (2011). *Finding Deceptive Opinion Spam by Any Stretch of the Imagination*. ACL.
- Ott, M., Cardie, C., & Hancock, J. T. (2013). *Negative Deceptive Opinion Spam*. NAACL.
- Salminen, J., Kandpal, C., Kamel, A. M., Jung, S., & Jansen, B. J. (2022). *Creating and detecting fake reviews of online products*. Journal of Retailing and Consumer Services, 64, 102771.
- Federal Trade Commission (2024). *Trade Regulation Rule on the Use of Consumer Reviews and Testimonials* (16 CFR Part 465).
- Directiva (UE) 2019/2161 del Parlamento Europeo y del Consejo, de 27 de noviembre de 2019, sobre la mejora de la aplicación y la modernización de las normas de protección de los consumidores.
- Brooke, J. (1996). *SUS: A "quick and dirty" usability scale*. Usability Evaluation in Industry.
