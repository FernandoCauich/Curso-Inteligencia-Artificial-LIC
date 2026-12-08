# link del video funcional del programa

https://alumnosuady-my.sharepoint.com/:v:/r/personal/a24216441_alumnos_uady_mx/_layouts/15/stream.aspx?id=%2Fpersonal%2Fa24216441%5Falumnos%5Fuady%5Fmx%2FDocuments%2FVideo%20Proyecto%20Final%2FVideo%20funcionamiento%2Emp4&share=cQq5KqBKmLGeTK3t1nbskRgPEgUDt3dW92LK%5FyKkcQfFyURh9Q

# Sistema RAG — Carnicería y Distribuidora del Sureste

Sistema de **Generación Aumentada por Recuperación (RAG)** desarrollado con **FastAPI**, **Streamlit** y **Google Gemini** para consultar de forma precisa, verificable y fundamentada el catálogo de productos, listas de precios (menudeo, medio mayoreo y mayoreo), políticas de entrega, guías de conservación y preguntas frecuentes de **Carnicería y Distribuidora del Sureste**.

## Tabla de Contenidos

1. [Descripción General](#descripción-general)
2. [Arquitectura del Sistema](#arquitectura-del-sistema)
3. [Estructura del Proyecto](#estructura-del-proyecto)
4. [Documentos del Corpus (`data/`)](#documentos-del-corpus-data)
5. [Requisitos Previos](#requisitos-previos)
6. [Instalación y Configuración](#instalación-y-configuración)
7. [Ejecución del Proyecto](#ejecución-del-proyecto)
8. [Documentación de la API (FastAPI)](#documentación-de-la-api-fastapi)
9. [Flujo de Funcionamiento Interno](#flujo-de-funcionamiento-interno)
10. [Reglas de Anclaje, Citas y Abstención](#reglas-de-anclaje-citas-y-abstención)

## Descripción General

El objetivo de este proyecto es evitar alucinaciones en respuestas comerciales mediante un pipeline RAG estricto:

* **Ingesta y fragmentación (*Chunking*):** Lee documentos en formato `.md`, `.txt` o `.pdf` y los divide en fragmentos superpuestos por palabras.
* **Vectorización (*Embeddings*):** Convierte cada fragmento y cada consulta del usuario en vectores semánticos mediante el modelo `gemini-embedding-001` de Google AI.
* **Almacenamiento y búsqueda semántica:** Guarda los fragmentos, metadatos y vectores en un almacén persistente local (`data_store.json`) y recupera los *top-k* fragmentos más relevantes mediante **similitud coseno**.
* **Generación fundamentada con citas:** Utiliza `gemini-3.5-flash-lite` con instrucciones estrictas para responder únicamente con evidencia del corpus, citando cada fuente (`[1]`, `[2]`, etc.) y absteniéndose explícitamente cuando no existe información suficiente.

## Arquitectura del Sistema

```
+-----------------------+         HTTP / JSON         +------------------------+
|   Frontend Streamlit  | <-------------------------> |    Backend FastAPI     |
| (ui/streamlit_app.py) |    /health, /ingest, /query |     (app/main.py)      |
+-----------------------+                             +-----------+------------+
                                                                  |
                         +----------------------------------------+----------------------------------------+
                         |                                        |                                        |
                         v                                        v                                        v
            +-------------------------+              +-------------------------+              +-------------------------+
            |      app/chunk.py       |              |      app/embed.py       |              |     app/generate.py     |
            | Lectura y segmentación  |              |  Google AI Embeddings   |              |   Generación con citas  |
            |   (.md, .txt, .pdf)     |              | (gemini-embedding-001)  |              | (gemini-3.5-flash-lite) |
            +-------------------------+              +------------+------------+              +-------------------------+
                                                                  |
                                                                  v
                                                     +-------------------------+
                                                     |      app/store.py       |
                                                     |  Persistencia vectorial |
                                                     |   y similitud coseno    |
                                                     |    (data_store.json)    |
                                                     +-------------------------+
```

## Estructura del Proyecto

```
Proyecto final/
├── app/
│   ├── __init__.py          # Inicialización del paquete backend
│   ├── chunk.py             # Extracción de texto (.md, .txt, .pdf) y chunking con solapamiento
│   ├── embed.py             # Cliente de Google GenAI y cálculo de embeddings por lotes
│   ├── generate.py          # Prompt de sistema, umbral de similitud, citas y abstención
│   ├── main.py              # API REST en FastAPI (/health, /stats, /ingest, /query, /ask)
│   └── store.py             # Almacenamiento persistente en JSON y búsqueda por similitud coseno
├── data/
│   ├── 01_catalogo_aves_y_carnes.md
│   ├── 02_lista_precios_y_mayoreo.md
│   ├── 03_politicas_entrega_y_pedidos.md
│   ├── 04_guia_conservacion_y_preparacion.md
│   └── 05_preguntas_frecuentes_y_calidad.md
├── ui/
│   └── streamlit_app.py     # Interfaz web interactiva (carga de archivos, chat y panel de fuentes)
├── .env                     # Variables de entorno locales (no subir a Git)
├── .env.example             # Plantilla de variables de entorno
├── .gitignore               # Exclusiones de control de versiones (.venv, .env, data_store.json)
├── data_store.json          # Base vectorial generada tras indexar documentos
├── requirements.txt         # Dependencias de Python
└── README.md                # Documentación del proyecto
```

## Documentos del Corpus (`data/`)

El sistema está alimentado con cinco documentos base del negocio:

1. **`01_catalogo_aves_y_carnes.md`**: Descripción de cortes, presentaciones y especificaciones de líneas de pollo, cerdo, res y cordero.
2. **`02_lista_precios_y_mayoreo.md`**: Tablas de precios por kilogramo diferenciadas por volumen: **Menudeo** (1 a 4.9 kg), **Medio Mayoreo** (5 a 14.9 kg) y **Mayoreo Comercial** (15 kg o más), además de paquetes armados.
3. **`03_politicas_entrega_y_pedidos.md`**: Horarios de recepción de pedidos, tiempos de entrega, zonas de cobertura, costos de envío y métodos de pago.
4. **`04_guia_conservacion_y_preparacion.md`**: Temperaturas de refrigeración y congelación, vida útil por tipo de carne y recomendaciones de descongelado y manejo higiénico.
5. **`05_preguntas_frecuentes_y_calidad.md`**: Certificaciones sanitarias (TIF), políticas de devolución, facturación y atención a restaurantes o comedores industriales.

## Requisitos Previos

* **Python 3.10** o superior.
* Una clave de API válida de **Google AI Studio** (`GOOGLE_API_KEY`).
* Conexión a internet para consumir los modelos de *embeddings* y generación de Google Gemini.

## Instalación y Configuración

1. **Clonar o abrir la carpeta del proyecto** en una terminal:

   ```bash
   cd "ruta/al/proyecto"
   ```

2. **Crear y activar el entorno virtual (Windows PowerShell):**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   *(Si PowerShell bloquea la ejecución de scripts, ejecuta previamente: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`).*

3. **Instalar las dependencias:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configurar las variables de entorno:**
   Crea un archivo `.env` en la raíz del proyecto (puedes copiar `.env.example`) con el siguiente contenido:

   ```env
   GOOGLE_API_KEY=tu_api_key_de_google_ai_studio
   EMBEDDING_MODEL=gemini-embedding-001
   GENERATION_MODEL=gemini-3.5-flash-lite
   MIN_SCORE=0.45
   VECTOR_STORE_FILE=./data_store.json
   ```

## Ejecución del Proyecto

Para utilizar el sistema completo se requieren **dos terminales** activas con el entorno virtual `(.venv)`:

### 1. Iniciar el Backend (FastAPI)

En la **Terminal 1**:

```bash
uvicorn app.main:app --port 8000
```

* La API quedará disponible en `http://127.0.0.1:8000`.
* La documentación interactiva Swagger UI estará en `http://127.0.0.1:8000/docs`.

### 2. Iniciar el Frontend (Streamlit)

En la **Terminal 2**:

```bash
streamlit run ui/streamlit_app.py
```

* La interfaz web se abrirá automáticamente en `http://localhost:8501`.

### 3. Primer uso en la interfaz

1. Verifica en la barra lateral izquierda que el estado indique **`API FastAPI conectada`**.
2. Sube los 5 archivos de la carpeta `data/` (o presiona directamente **Ingestar / Actualizar base** para indexar `data/` automáticamente).
3. Realiza tus consultas en el chat central y revisa los fragmentos recuperados con su *score* en el panel derecho.

## Documentación de la API (FastAPI)

| Método | Endpoint | Descripción |
| :--- | :--- | :--- |
| `GET` | `/health` | Verifica el estado del servidor, si `GOOGLE_API_KEY` está configurada y cuántos *chunks* hay indexados. |
| `GET` | `/stats` | Devuelve métricas de la colección actual: total de *chunks*, documentos indexados y última actualización. |
| `POST` | `/ingest` | Recibe archivos (`.md`, `.txt`, `.pdf`), parámetros `chunk_size`, `overlap` y `reset`, genera *embeddings* y los almacena. Si no se adjuntan archivos, indexa `./data`. |
| `POST` | `/query` | Recibe `{"question": "...", "top_k": 4}`, busca los fragmentos más similares y devuelve la respuesta con citas, estado de abstención y fragmentos recuperados. |
| `POST` | `/ask` | Alias compatible con `/query`. |

### Ejemplo de petición a `POST /query`

```json
{
  "question": "¿Cuál es el precio de mayoreo de la pechuga fileteada?",
  "top_k": 4
}
```

### Ejemplo de respuesta de `POST /query`

```json
{
  "answer": "La pechuga fileteada / milanesa limpia tiene un precio de Mayoreo de $119.00 MXN por kilogramo (aplica a partir de 15 kg en adelante) [2].",
  "citations": [
    {
      "id": 2,
      "source": "02_lista_precios_y_mayoreo.md",
      "chunk_index": 1,
      "score": 0.734
    }
  ],
  "abstained": false,
  "grounded": true,
  "model": "gemini-3.5-flash-lite"
}
```

## Flujo de Funcionamiento Interno

1. **Preprocesamiento (`app/chunk.py`):**
   * Extrae texto plano en UTF-8 para `.md`/`.txt` o página por página con `pypdf` para `.pdf`.
   * Segmenta el texto en ventanas deslizantes de palabras (`chunk_size=300`, `overlap=50` por defecto) asignando identificadores únicos (`archivo.md::chunk_0`).

2. **Vectorización (`app/embed.py`):**
   * Envía lotes de hasta 10 fragmentos a `gemini-embedding-001` para obtener vectores densos de **3072 dimensiones**.

3. **Recuperación (`app/store.py`):**
   * Calcula la similitud coseno:

     $$\text{similitud}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$

   * Ordena todos los fragmentos indexados de mayor a menor similitud y selecciona los `top_k` mejores candidatos.

4. **Generación (`app/generate.py`):**
   * Evalúa si el fragmento con mayor puntuación supera el umbral mínimo (`MIN_SCORE = 0.45`).
   * Construye un contexto numerado `[1]..[k]` con metadatos de archivo y fragmento, e instruye a `gemini-3.5-flash-lite` con `temperature=0.1` para redactar una respuesta fiel y verificable.

## Reglas de Anclaje, Citas y Abstención

Para garantizar confiabilidad comercial, el sistema aplica tres mecanismos de control:

* **Anclaje estricto al contexto:** El modelo tiene prohibido utilizar conocimiento externo o inventar precios, cortes, tiempos de entrega o políticas no presentes en los fragmentos recuperados.
* **Citas verificables:** Cada afirmación incluye referencias entre corchetes (`[1]`, `[2]`, etc.) vinculadas directamente a los fragmentos desplegados en el panel derecho de la interfaz.
* **Abstención automática:**
  * Si la base vectorial está vacía o la similitud máxima (`score`) es inferior a `MIN_SCORE`, el sistema se abstiene antes de invocar al modelo generativo.
  * Si la pregunta aborda temas ajenos al negocio (por ejemplo, venta de pescados, mariscos o envíos internacionales), el asistente responde explícitamente que no cuenta con evidencia suficiente en los documentos del catálogo.