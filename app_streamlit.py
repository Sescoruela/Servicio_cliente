"""
Aplicación Streamlit para Sistema de Servicio al Cliente con RAG
"""

import streamlit as st
from backend_clean import CustomerServiceRAG
from pathlib import Path
import os

# Configuración de la página
st.set_page_config(
    page_title="Asistente Virtual - Servicio al Cliente",
    page_icon="🤖",
    layout="wide"
)

# Estilos CSS personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #1f77b4;
    }
    .assistant-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

# Inicializar session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'system_initialized' not in st.session_state:
    st.session_state.system_initialized = False

# Título
st.markdown('<h1 class="main-header">🤖 Asistente Virtual - Servicio al Cliente</h1>', unsafe_allow_html=True)

# Sidebar para configuración
with st.sidebar:
    st.header("⚙️ Configuración")
    
    # API Key
    api_key = st.text_input("GROQ API Key", type="password", help="Introduce tu API key de Groq")
    
    st.divider()
    
    # Configuración del modelo
    st.subheader("🔧 Parámetros del Modelo")
    model_name = st.selectbox(
        "Modelo LLM",
        ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "gemma2-9b-it"],
        index=0
    )
    
    temperature = st.slider("Temperatura", 0.1, 1.5, 0.7, 0.1)
    
    k_chunks = st.slider("Número de chunks a recuperar", 1, 10, 6, 1)
    
    st.divider()
    
    # Opciones de inicialización
    st.subheader("📚 Fuente de Datos")
    init_option = st.radio(
        "Inicializar desde:",
        ["Índice guardado", "Nuevos PDFs"]
    )
    
    if init_option == "Índice guardado":
        index_path = st.text_input("Ruta del índice", "index_faiss")
    else:
        uploaded_files = st.file_uploader(
            "Subir archivos PDF",
            type=['pdf'],
            accept_multiple_files=True
        )
        chunk_size = st.number_input("Tamaño de chunk", 100, 2000, 500, 50)
        chunk_overlap = st.number_input("Solapamiento", 0, 500, 50, 10)
    
    st.divider()
    
    # Botón de inicialización
    if st.button("🚀 Inicializar Sistema", type="primary"):
        if not api_key:
            st.error("❌ Por favor, introduce tu API key de Groq")
        else:
            with st.spinner("Inicializando sistema..."):
                try:
                    # Crear instancia del sistema RAG
                    st.session_state.rag_system = CustomerServiceRAG(api_key)
                    
                    if init_option == "Índice guardado":
                        # Inicializar desde índice guardado
                        if Path(index_path).exists():
                            st.session_state.rag_system.initialize_from_saved_index(
                                index_path=index_path,
                                id_model=model_name,
                                temperature=temperature,
                                k=k_chunks
                            )
                            st.session_state.system_initialized = True
                            st.success("✅ Sistema inicializado correctamente desde índice guardado!")
                        else:
                            st.error(f"❌ No se encontró el índice en: {index_path}")
                    else:
                        # Inicializar desde PDFs
                        if uploaded_files:
                            # Guardar archivos temporalmente
                            temp_dir = Path("temp_pdfs")
                            temp_dir.mkdir(exist_ok=True)
                            
                            for uploaded_file in uploaded_files:
                                file_path = temp_dir / uploaded_file.name
                                with open(file_path, "wb") as f:
                                    f.write(uploaded_file.getbuffer())
                            
                            # Inicializar sistema
                            st.session_state.rag_system.initialize_from_pdfs(
                                pdf_files_or_folder=str(temp_dir),
                                id_model=model_name,
                                temperature=temperature,
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                                k=k_chunks
                            )
                            
                            # Guardar índice
                            st.session_state.rag_system.save_vectorstore("index_faiss")
                            
                            st.session_state.system_initialized = True
                            st.success("✅ Sistema inicializado correctamente desde PDFs!")
                        else:
                            st.error("❌ Por favor, sube al menos un archivo PDF")
                
                except Exception as e:
                    st.error(f"❌ Error al inicializar: {str(e)}")
    
    # Estado del sistema
    st.divider()
    if st.session_state.system_initialized:
        st.success("🟢 Sistema activo")
    else:
        st.warning("🟡 Sistema no inicializado")
    
    # Botón para limpiar historial
    if st.button("🗑️ Limpiar Historial"):
        st.session_state.chat_history = []
        st.rerun()

# Área principal - Chat
st.header("💬 Chat")

# Mostrar historial de chat
chat_container = st.container()
with chat_container:
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            st.markdown(
                f'<div class="chat-message user-message"><strong>👤 Tú:</strong><br>{message["content"]}</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="chat-message assistant-message"><strong>🤖 Asistente:</strong><br>{message["content"]}</div>',
                unsafe_allow_html=True
            )

# Input del usuario
if st.session_state.system_initialized:
    # Formulario de consulta
    with st.form(key="query_form", clear_on_submit=True):
        user_input = st.text_input(
            "Escribe tu pregunta:",
            placeholder="Ej: ¿Cómo puedo cambiar mi contraseña?",
            label_visibility="collapsed"
        )
        submit_button = st.form_submit_button("Enviar", type="primary")
    
    if submit_button and user_input:
        # Agregar pregunta al historial
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_input
        })
        
        # Obtener respuesta
        with st.spinner("Pensando..."):
            try:
                response = st.session_state.rag_system.query(user_input)
                
                # Agregar respuesta al historial
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response
                })
                
                st.rerun()
            
            except Exception as e:
                st.error(f"❌ Error al procesar la consulta: {str(e)}")
else:
    st.info("ℹ️ Por favor, inicializa el sistema en el panel lateral para comenzar a hacer preguntas.")

# Ejemplos de preguntas
with st.expander("💡 Ejemplos de preguntas"):
    st.markdown("""
    - ¿Cómo puedo cambiar mi contraseña?
    - ¿Qué métodos de pago aceptan?
    - ¿Cómo contacto con soporte técnico?
    - ¿Cuál es la política de devoluciones?
    - ¿Cómo creo una cuenta nueva?
    """)

# Footer
st.divider()
st.markdown(
    '<p style="text-align: center; color: #888;">Powered by Streamlit + LangChain + Groq 🚀</p>',
    unsafe_allow_html=True
)
