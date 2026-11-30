import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from app_rag import AsistenteTecnicoRAG

load_dotenv()
st.set_page_config(page_title="Asistente Técnico RAG", page_icon="⚙️", layout="centered")
st.title("⚙️ Asistente Técnico con IA (RAG + JSON)")
st.caption("Consulta de manuales técnicos y bitácoras con trazabilidad de página exacta")

api_key = os.getenv("GEMINI_API_KEY", "")
archivo_pdf = st.file_uploader("1. Sube un manual técnico o bitácora (PDF)", type=["pdf"])

if archivo_pdf and "asistente" not in st.session_state:
    with st.spinner("Extrayendo texto y construyendo índice vectorial FAISS..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(archivo_pdf.read())
            ruta_temporal = tmp.name
        rag = AsistenteTecnicoRAG(api_key=api_key)
        rag.cargar_pdf_y_fragmentar(ruta_temporal)
        rag.construir_indice_vectorial()
        st.session_state["asistente"] = rag
    st.success(f"Manual indexado ({len(rag.chunks)} fragmentos listos).")

pregunta = st.text_input("2. Consulta técnica sobre el documento:")
if st.button("Consultar Manual") and pregunta and "asistente" in st.session_state:
    with st.spinner("Analizando fragmentos y validando esquema JSON..."):
        res = st.session_state["asistente"].consultar(pregunta)
    st.subheader("Respuesta Técnica")
    st.write(res["respuesta_detallada"])
    st.info(f"📄 Páginas fuente: {res['paginas_fuente']} | 🎯 Confianza: {res['nivel_confianza']}")
    st.warning(f"🛠️ Acción recomendada: {res['accion_preventiva_recomendada']}")
    with st.expander("Ver salida estructurada JSON (Integración API / SQL)"):
        st.json(res)
