import os
import json
import numpy as np
import faiss
from pypdf import PdfReader
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Definir el esquema estricto de salida JSON (Ideal para integración con APIs/SQL)
class RespuestaTecnicaRAG(BaseModel):
    respuesta_detallada: str = Field(
        description="Respuesta técnica precisa basada exclusivamente en los fragmentos del manual."
    )
    paginas_fuente: list[int] = Field(
        description="Lista de números de página exactos de donde se extrajo la información."
    )
    nivel_confianza: str = Field(
        description="Nivel de certeza: 'ALTO' si está explícito en el texto, 'BAJO' si no hay datos suficientes."
    )
    accion_preventiva_recomendada: str = Field(
        description="Recomendación operativa breve derivada de la consulta."
    )

class AsistenteTecnicoRAG:
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.embed_model = "text-embedding-004"
        self.llm_model = "gemini-2.5-flash"
        self.chunks = []
        self.index = None

    def cargar_pdf_y_fragmentar(self, ruta_pdf: str, tamano_chunk: int = 800, solapamiento: int = 150):
        """Extrae texto por página y crea fragmentos con metadatos de trazabilidad."""
        reader = PdfReader(ruta_pdf)
        self.chunks = []

        for num_pagina, page in enumerate(reader.pages, start=1):
            texto = page.extract_text() or ""
            texto = " ".join(texto.split())  # Limpieza básica de espacios

            inicio = 0
            while inicio < len(texto):
                fin = inicio + tamano_chunk
                fragmento = texto[inicio:fin]
                if fragmento.strip():
                    self.chunks.append({
                        "pagina": num_pagina,
                        "contenido": fragmento
                    })
                inicio += (tamano_chunk - solapamiento)

        print(f"[INFO] Manual procesado: {len(reader.pages)} páginas -> {len(self.chunks)} fragmentos.")

    def construir_indice_vectorial(self):
        """Genera embeddings y construye el índice vectorial FAISS en memoria."""
        if not self.chunks:
            raise ValueError("Primero debes cargar y fragmentar un documento PDF.")

        textos = [c["contenido"] for c in self.chunks]
        respuesta_emb = self.client.models.embed_content(
            model=self.embed_model,
            contents=textos
        )

        vectores = np.array([e.values for e in respuesta_emb.embeddings], dtype="float32")
        faiss.normalize_L2(vectores)  # Normalización para similitud coseno

        dimension = vectores.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(vectores)
        print(f"[INFO] Índice vectorial FAISS construido (Dimensión: {dimension}).")

    def consultar(self, pregunta: str, top_k: int = 3) -> dict:
        """Busca los fragmentos más relevantes y genera respuesta estructurada en JSON."""
        if self.index is None:
            raise ValueError("El índice vectorial aún no ha sido construido.")

        # Vectorizar la pregunta del usuario
        q_emb = self.client.models.embed_content(
            model=self.embed_model,
            contents=pregunta
        )
        q_vector = np.array([q_emb.embeddings[0].values], dtype="float32")
        faiss.normalize_L2(q_vector)

        # Recuperación semántica (Top-K fragmentos)
        _, indices = self.index.search(q_vector, top_k)
        contexto_recuperado = []
        for idx in indices[0]:
            if idx != -1:
                item = self.chunks[idx]
                contexto_recuperado.append(f"[Página {item['pagina']}]: {item['contenido']}")

        contexto_texto = "\n\n".join(contexto_recuperado)

        # Prompt Engineering con restricción estricta de alucinaciones
        prompt_sistema = (
            "Eres un Ingeniero Especialista en Mantenimiento y Cumplimiento Técnico. "
            "Responde la consulta del usuario utilizando ÚNICAMENTE el contexto proporcionado. "
            "Si la respuesta no está en el contexto, indica nivel_confianza='BAJO' y no inventes datos."
        )

        prompt_usuario = f"CONTEXTO DEL MANUAL:\n{contexto_texto}\n\nPREGUNTA TÉCNICA:\n{pregunta}"

        response = self.client.models.generate_content(
            model=self.llm_model,
            contents=prompt_usuario,
            config=types.GenerateContentConfig(
                system_instruction=prompt_sistema,
                response_mime_type="application/json",
                response_schema=RespuestaTecnicaRAG,
                temperature=0.1,  # Baja temperatura para máxima precisión técnica
            ),
        )

        return json.loads(response.text)

if __name__ == "__main__":
    # Configurar API Key desde variable de entorno: export GEMINI_API_KEY="tu_clave"
    API_KEY = os.getenv("GEMINI_API_KEY", "TU_API_KEY_AQUI")
    
    asistente = AsistenteTecnicoRAG(api_key=API_KEY)
    # Coloca cualquier manual técnico en PDF en la carpeta del proyecto:
    asistente.cargar_pdf_y_fragmentar("manual_tecnico_ejemplo.pdf")
    asistente.construir_indice_vectorial()

    resultado_json = asistente.consultar(
        "¿Cuál es el intervalo de inspección preventiva y las tolerancias críticas descritas?"
    )
    print(json.dumps(resultado_json, indent=2, ensure_ascii=False))
