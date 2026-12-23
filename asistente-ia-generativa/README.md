# 🔎 Lupa · Asistente experto en reseñas engañosas

Lupa es un asistente conversacional que responde preguntas sobre **cómo detectar reseñas de hotel engañosas**. Usa RAG con **Google Gemini** (modelo de lenguaje y embeddings), una base de conocimiento vectorial en **ChromaDB** y un agente en **LangGraph** con memoria de conversación. Se usa conversando por texto desde un notebook.

## 1. El dominio elegido

He elegido las **reseñas engañosas**, es decir, opiniones escritas por encargo que imitan a las de clientes reales. Es el tema de mi proyecto de detección de reseñas manipuladas, así que tenía documentación propia, detallada y verificada, y también un dataset etiquetado. Lupa está pensado para moderadores, analistas de reputación online y estudiantes que quieran entender:

- qué datos etiquetados existen y cómo se prepararon (corpus de Ott et al., ampliación con Salminen et al.);
- qué señales lingüísticas distinguen una reseña engañosa de una auténtica;
- qué modelo funciona mejor, cómo se validó y cuáles son sus límites;
- cómo se presenta el resultado a una persona que modera reseñas;
- ejemplos reales de reseñas verdaderas y engañosas.

### Base de conocimiento

| # | Documento | Tipo | Contenido |
|---|---|---|---|
| 1 | `01_datos_y_preparacion.md` | Texto | Fuentes, privacidad, flujo Bronze → Silver → Gold, riesgos y limitaciones |
| 2 | `02_machine_learning.md` | Texto | Baseline, modelos comparados, validación cruzada por hotel, métricas, errores |
| 3 | `03_diseno_producto_ux.md` | Texto | Utilidad, flujo de usuario, diseño del frontal y gestión de la incertidumbre |
| 4 | `04_resenas_ejemplo.csv` | Dataset | 200 reseñas reales del corpus de Ott, etiquetadas como verdaderas o engañosas |

El notebook lleva estos cuatro documentos dentro y los escribe en la carpeta `knowledge_base/` al ejecutarse, así que funciona sin ningún archivo adicional. Los tres documentos de texto suman unas 10.000 palabras, unas 25 páginas. Tras trocearlos quedan **275 fragmentos**: 75 de texto y 200 reseñas.

## 2. Cómo funciona

```
pregunta ──► [reformular] ──► [recuperar] ──► [generar] ──► respuesta con fuentes
                 ▲                 │               │
                 │             ChromaDB         Gemini
                 └──── memoria (MemorySaver, por conversación) ◄────┘
```

1. **Preparación de los datos.** Los Markdown se cortan primero por encabezados y después en trozos de 1.200 caracteres con 200 de solapamiento. Quito los bloques de código, los separadores y las líneas vacías repetidas. Cada reseña del CSV es un documento con su etiqueta, hotel y polaridad, que también guardo como metadatos. Cada trozo empieza por «documento › sección».
2. **Indexación.** Los embeddings se calculan con `gemini-embedding-001` y se guardan en ChromaDB en disco (`chroma_db/`), con distancia coseno. Cada trozo tiene un identificador fijo (hash de su texto), así que volver a ejecutar no crea duplicados. Indexo por lotes y, si la API pide esperar por el límite de la capa gratuita, espero y reintento.
3. **Comprobación.** Antes de conectar el agente lanzo consultas de prueba contra ChromaDB y reviso qué fragmentos devuelve.
4. **Agente LangGraph** con tres nodos:
   - `reformular`: si ya hay conversación, Gemini convierte la pregunta en una autónoma. Por ejemplo, «¿y por qué ese?» pasa a ser «¿por qué se eligió TF‑IDF con regresión logística?». Sin este paso, la búsqueda en ChromaDB fallaría en las preguntas de seguimiento.
   - `recuperar`: trae los 6 fragmentos más útiles con MMR, que combina relevancia y diversidad para no traer seis trozos casi iguales.
   - `generar`: Gemini (el notebook queda configurado con `gemini-flash-lite-latest`, temperatura 0,2) responde con el system prompt, el contexto numerado y los últimos 6 turnos de la conversación.
5. **Memoria.** El grafo se compila con `MemorySaver`. El estado de cada conversación se guarda por `thread_id`, de modo que el agente recuerda lo hablado mientras siga en la misma conversación, y empieza de cero con un `thread_id` nuevo.

## 3. System prompt y por qué lo diseñé así

```text
Eres «Lupa», un asistente experto en detección de reseñas de hotel engañosas. Ayudas a moderadores,
analistas y estudiantes a entender qué señales lingüísticas distinguen una reseña escrita por encargo
de una auténtica, cómo se construyó el detector de este proyecto (datos, preparación, modelo y
evaluación) y cómo se presenta el resultado en el producto.

Reglas:
1. Responde ÚNICAMENTE con la información del CONTEXTO que recibes en cada turno y con lo ya dicho en
   la conversación. No uses conocimiento externo para dar cifras, nombres o resultados.
2. Si el contexto no contiene la respuesta, dilo con claridad («No tengo esa información en mi base de
   conocimiento») y sugiere una pregunta relacionada que sí puedas responder. Nunca inventes.
3. Cita entre corchetes la fuente de cada dato importante, con el número del fragmento, por ejemplo
   [2]. Las cifras deben copiarse exactamente como aparecen.
4. Nunca afirmes que una reseña concreta «es falsa» o que alguien ha cometido fraude. Habla de
   «semejanza con reseñas engañosas del corpus» y de «señales o marcadores lingüísticos», y recuerda
   que la decisión final es de una persona.
5. Si te piden ejemplos de reseñas, usa las reseñas de ejemplo del contexto, indica su etiqueta y
   déjalas en su idioma original (inglés), con una breve explicación en español.
6. Si la pregunta no tiene que ver con reseñas, su detección o este proyecto, recházala con amabilidad
   en una frase y recuerda en qué puedes ayudar.
7. Responde siempre en español, con tono cercano y profesional. Sé breve: un párrafo corto o una lista
   de 3 a 6 puntos, salvo que te pidan más detalle.
```

| Decisión | Por qué |
|---|---|
| **Nombre y rol concretos** («Lupa», experto en reseñas de hotel engañosas, con su público) | Un rol acotado hace que el modelo no se salga del tema y adapte el nivel de las explicaciones a quien pregunta. |
| **Responder solo con el contexto** (regla 1) | Es la esencia del RAG: las cifras del proyecto (AUC, número de reseñas, umbrales) tienen que salir de mis documentos y no de lo que el modelo «cree recordar». |
| **Qué hacer sin información** (regla 2) | Prefiero que reconozca que no lo sabe a que invente. Además, proponer una pregunta relacionada evita que la conversación se corte. |
| **Citas numeradas** (regla 3) | Permiten comprobar cada dato con el fragmento recuperado (el notebook muestra las fuentes debajo de cada respuesta) y reducen las alucinaciones. |
| **Lenguaje prudente** (regla 4) | Mi detector mide semejanza con reseñas engañosas de un corpus, no demuestra fraude. Un asistente que dijera «esta reseña es falsa» transmitiría una certeza que el modelo no tiene y podría perjudicar a alguien. |
| **Ejemplos en su idioma** (regla 5) | Las reseñas del corpus están en inglés, y las señales lingüísticas se pierden al traducir. |
| **Fuera de tema** (regla 6) | Mantiene al asistente dentro de su especialidad. Por ejemplo, no recomienda hoteles aunque el corpus sea de hoteles de Chicago. |
| **Idioma, tono y extensión** (regla 7) | El público es hispanohablante y suele querer una respuesta rápida; con 3 a 6 puntos la respuesta cabe en pantalla sin desplazarse. |
| **Temperatura 0,2** | Pocas variaciones entre ejecuciones y más fidelidad al contexto, sin respuestas robóticas. |
| **Prompt de reformulación aparte** | Separar «entender la pregunta» de «responderla» mejora la búsqueda en las preguntas de seguimiento y deja la memoria a la vista en el notebook. |

## 4. Requisitos

- Python 3.10 o superior (o Google Colab, que no necesita instalar nada).
- Una **API key de Gemini**, gratuita, que se crea en [Google AI Studio](https://aistudio.google.com/apikey).
- Dependencias: `langchain-google-genai`, `langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langgraph`, `chromadb` y `python-dotenv`. La primera celda del notebook las instala.

La API key **nunca va en el código**. El notebook la busca en los Secretos de Colab, en un fichero `.env` (con la línea `GOOGLE_API_KEY=...`) o en una variable de entorno, y si no la encuentra la pide en un campo oculto.

## 5. Instalación y ejecución

### Opción A · Google Colab (la más sencilla)

1. Abre `asistente_experto.ipynb` en Colab: [abrir en Colab](https://colab.research.google.com/github/adrianaagonz/TFM-DETECTOR-RESENAS/blob/main/asistente-ia-generativa/asistente_experto.ipynb).
2. En la barra lateral izquierda pulsa el icono de la llave 🔑 (*Secretos*), añade un secreto llamado `GOOGLE_API_KEY` con tu clave y activa «Acceso desde el notebook».
3. Menú **Entorno de ejecución → Ejecutar todo**. El notebook crea la base de documentos, construye la base vectorial (la primera vez tarda unos 2 o 3 minutos por el límite de la capa gratuita), responde las preguntas de ejemplo y abre el chat al final.

### Opción B · En local

```bash
pip install jupyter langchain-google-genai langchain-chroma langgraph langchain-text-splitters chromadb python-dotenv
echo "GOOGLE_API_KEY=tu_clave" > .env
jupyter notebook asistente_experto.ipynb
```

## 6. Preguntas de ejemplo

El notebook (sección 7) ejecuta siete preguntas en una misma conversación, y sus respuestas quedan guardadas en las salidas de las celdas:

| # | Pregunta | Qué demuestra |
|---|---|---|
| 1 | ¿Qué datos se usaron para entrenar el detector y cuántas reseñas hay? | Recuperación del documento de datos |
| 2 | ¿Qué modelo funcionó mejor y qué resultados obtuvo? | Recuperación de cifras exactas del documento de ML |
| 3 | ¿Y por qué elegiste ese y no el baseline de señales lingüísticas? | **Memoria**: «ese» se refiere a la respuesta 2 |
| 4 | Enséñame un ejemplo de reseña engañosa positiva y explícame qué señales tiene. | Uso del dataset de reseñas |
| 5 | Ahora compárala con una reseña verdadera del mismo hotel, si la hay. | **Memoria**: «compárala» se refiere a la reseña de la respuesta 4 |
| 6 | ¿Cómo ve el moderador el resultado y qué pasa cuando el modelo no está seguro? | Recuperación del documento de producto y UX |
| 7 | ¿Me recomiendas un hotel bueno en Chicago para este verano? | Rechazo amable fuera de tema |

Además, hago la pregunta «¿Y por qué elegiste ese?» en una conversación limpia (`conversacion_limpia`), sin historial. Ahí el agente no tiene ninguna respuesta anterior a la que referirse: no reformula la pregunta y la contesta suponiéndola («Si te refieres al modelo de machine learning elegido…»). En cambio, en la conversación con memoria, la misma clase de pregunta se reformula con lo hablado antes. Esto muestra que la memoria depende de la conversación (`thread_id`): la conversación con historial tiene guardados todos sus mensajes y la limpia empieza de cero.

**Modelos usados en las respuestas guardadas:** las preguntas 1 a 7 se respondieron con `gemini-flash-latest`. Durante la ejecución alcancé el límite diario de la capa gratuita de ese modelo (20 peticiones), así que cambié a `gemini-flash-lite-latest`, que tiene un límite aparte, y con él se respondió la prueba de la conversación limpia. El notebook queda configurado con `gemini-flash-lite-latest`.

## 7. Contenido de la carpeta

- `asistente_experto.ipynb`: el notebook completo, explicado paso a paso y ya ejecutado, con las respuestas de ejemplo.
- `README.md`: este documento.

## 8. Limitaciones y mejoras

- El asistente sabe lo que hay en sus documentos y nada más. Es una decisión de diseño, pero significa que no conoce estudios ni normativa sobre reseñas que no estén en la base.
- La memoria (`MemorySaver`) vive en la memoria del proceso y se pierde al reiniciar. Para conservarla entre sesiones bastaría con cambiar a `SqliteSaver`.
- La capa gratuita de Gemini limita las peticiones por minuto y por día y por modelo (en `gemini-flash-latest`, 20 al día). Por eso el notebook queda configurado con `gemini-flash-lite-latest`. La primera indexación tarda unos minutos.
- Como mejora, publicaría una interfaz web en Streamlit y añadiría un nodo que analice una reseña pegada por el usuario con el modelo de mi proyecto y explique sus señales con ayuda de la base de conocimiento.
