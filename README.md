# Asistente Técnico Inteligente con Arquitectura RAG y Salidas Estructuradas (JSON)

Sistema de **Generación Aumentada por Recuperación (RAG)** desarrollado en Python para automatizar la consulta de manuales técnicos extensos, normativas regulatorias y bitácoras de mantenimiento en tiempo real.

## Arquitectura Técnica
1. **Ingesta y Fragmentación (*Chunking* con Trazabilidad):** Extracción de texto desde documentos PDF preservando metadatos exactos de número de página y solapamiento contextual.
2. **Búsqueda Semántica Vectorial:** Generación de *embeddings* densos (`text-embedding-004`) indexados en **FAISS** mediante similitud coseno.
3. **Control de Alucinaciones y Salida JSON Estricta:** Uso de `temperature=0.1` y validación de esquema mediante **Pydantic** (`Structured Outputs`), garantizando integración directa con bases de datos SQL, APIs REST y tableros de Power BI.

## Instalación y Uso Rápido
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="tu_api_key"
python app_rag.py
```
