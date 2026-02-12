# -*- coding: utf-8 -*-
"""
Sistema de Servicio al Cliente con RAG (Retrieval-Augmented Generation)
"""

import os
from pathlib import Path


def lazy_imports():
    """Importaciones perezosas para evitar conflictos de threading"""
    global ChatGroq, StrOutputParser, ChatPromptTemplate, PromptTemplate
    global HuggingFaceEmbeddings, FAISS, PyMuPDFLoader
    global RecursiveCharacterTextSplitter, RunnablePassthrough
    
    from langchain_groq import ChatGroq
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_community.document_loaders import PyMuPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.runnables import RunnablePassthrough
    
    return (ChatGroq, StrOutputParser, ChatPromptTemplate, PromptTemplate,
            HuggingFaceEmbeddings, FAISS, PyMuPDFLoader,
            RecursiveCharacterTextSplitter, RunnablePassthrough)


class CustomerServiceRAG:
    """Sistema RAG para servicio al cliente"""
    
    def __init__(self, groq_api_key):
        """
        Inicializa el sistema RAG
        
        Args:
            groq_api_key: API key de Groq
        """
        lazy_imports()
        self.groq_api_key = groq_api_key
        os.environ["GROQ_API_KEY"] = groq_api_key
        self.llm = None
        self.vectorstore = None
        self.chain_rag = None
        self.retriever = None
        
    def load_llm(self, id_model="llama-3.3-70b-versatile", temperature=0.7):
        """Carga el modelo LLM"""
        self.llm = ChatGroq(
            model=id_model,
            temperature=temperature,
            max_tokens=None,
            timeout=None,
            max_retries=2
        )
        return self.llm
    
    def extract_text_pdf(self, file_path):
        """Extrae texto de un archivo PDF"""
        loader = PyMuPDFLoader(file_path)
        doc = loader.load()
        content = "\n".join([page.page_content for page in doc])
        return content
    
    def process_documents(self, pdf_files_or_folder, chunk_size=500, chunk_overlap=50):
        """
        Procesa documentos PDF y los divide en chunks
        
        Args:
            pdf_files_or_folder: Lista de archivos PDF o carpeta con PDFs
            chunk_size: Tamaño de cada chunk
            chunk_overlap: Solapamiento entre chunks
        """
        # Obtener lista de archivos PDF
        if isinstance(pdf_files_or_folder, (str, Path)):
            docs_path = Path(pdf_files_or_folder)
            if docs_path.is_file():
                pdf_files = [docs_path]
            else:
                pdf_files = [f for f in docs_path.glob("*.pdf")]
        else:
            pdf_files = [Path(f) for f in pdf_files_or_folder]
        
        # Cargar documentos
        loaded_documents = [self.extract_text_pdf(str(pdf)) for pdf in pdf_files]
        
        # Dividir en chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=chunk_overlap
        )
        chunks = []
        for doc in loaded_documents:
            chunks.extend(text_splitter.split_text(doc))
        
        print(f"Número de chunks creados: {len(chunks)}")
        return chunks
    
    def create_vectorstore(self, chunks, embedding_model="BAAI/bge-large-en-v1.5"):
        """
        Crea el vectorstore con embeddings
        
        Args:
            chunks: Lista de chunks de texto
            embedding_model: Modelo de embeddings a usar
        """
        embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
        return self.vectorstore
    
    def save_vectorstore(self, path="index_faiss"):
        """Guarda el vectorstore en disco"""
        if self.vectorstore:
            self.vectorstore.save_local(path)
            print(f"Vectorstore guardado en: {path}")
    
    def load_vectorstore(self, path="index_faiss", embedding_model="BAAI/bge-large-en-v1.5"):
        """Carga el vectorstore desde disco"""
        embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vectorstore = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
        print(f"Vectorstore cargado desde: {path}")
        return self.vectorstore
    
    def setup_retriever(self, search_type="similarity", k=6):
        """Configura el retriever"""
        if not self.vectorstore:
            raise ValueError("Primero debes crear o cargar un vectorstore")
        
        self.retriever = self.vectorstore.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k}
        )
        return self.retriever
    
    def setup_rag_chain(self):
        """Configura la cadena RAG completa"""
        if not self.llm:
            raise ValueError("Primero debes cargar el LLM")
        if not self.retriever:
            raise ValueError("Primero debes configurar el retriever")
        
        system_prompt = """You are a helpful virtual assistant answering general questions about a company's services.
Use the following bits of retrieved context to answer the question.
If you don't know the answer, just say you don't know. Keep your answer concise. \n\n"""
        
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "Question: {input}\n\n Context: {context}"),
        ])
        
        self.chain_rag = (
            {"context": self.retriever, "input": RunnablePassthrough()}
            | qa_prompt
            | self.llm
            | StrOutputParser()
        )
        
        return self.chain_rag
    
    def query(self, question):
        """
        Realiza una consulta al sistema RAG
        
        Args:
            question: Pregunta del usuario
            
        Returns:
            Respuesta generada por el sistema
        """
        if not self.chain_rag:
            raise ValueError("Primero debes configurar la cadena RAG con setup_rag_chain()")
        
        response = self.chain_rag.invoke(question)
        
        # Limpiar respuesta si tiene tags de thinking
        if "</think>" in response:
            response = response.split("</think>")[-1].strip()
        else:
            response = response.strip()
        
        return response
    
    def initialize_from_pdfs(self, pdf_files_or_folder, 
                            id_model="llama-3.3-70b-versatile",
                            temperature=0.7,
                            chunk_size=500,
                            chunk_overlap=50,
                            embedding_model="BAAI/bge-large-en-v1.5",
                            k=6):
        """
        Inicializa todo el sistema desde PDFs
        
        Args:
            pdf_files_or_folder: Archivos PDF o carpeta con PDFs
            id_model: Modelo LLM a usar
            temperature: Temperatura del modelo
            chunk_size: Tamaño de chunks
            chunk_overlap: Solapamiento de chunks
            embedding_model: Modelo de embeddings
            k: Número de chunks a recuperar
        """
        print("1. Cargando LLM...")
        self.load_llm(id_model, temperature)
        
        print("2. Procesando documentos...")
        chunks = self.process_documents(pdf_files_or_folder, chunk_size, chunk_overlap)
        
        print("3. Creando vectorstore...")
        self.create_vectorstore(chunks, embedding_model)
        
        print("4. Configurando retriever...")
        self.setup_retriever(k=k)
        
        print("5. Configurando cadena RAG...")
        self.setup_rag_chain()
        
        print("✓ Sistema inicializado correctamente!")
        
    def initialize_from_saved_index(self, index_path="index_faiss",
                                   id_model="llama-3.3-70b-versatile",
                                   temperature=0.7,
                                   embedding_model="BAAI/bge-large-en-v1.5",
                                   k=6):
        """
        Inicializa el sistema desde un índice guardado
        
        Args:
            index_path: Ruta al índice guardado
            id_model: Modelo LLM a usar
            temperature: Temperatura del modelo
            embedding_model: Modelo de embeddings
            k: Número de chunks a recuperar
        """
        print("1. Cargando LLM...")
        self.load_llm(id_model, temperature)
        
        print("2. Cargando vectorstore...")
        self.load_vectorstore(index_path, embedding_model)
        
        print("3. Configurando retriever...")
        self.setup_retriever(k=k)
        
        print("4. Configurando cadena RAG...")
        self.setup_rag_chain()
        
        print("✓ Sistema inicializado correctamente!")


# Ejemplo de uso
if __name__ == "__main__":
    # Inicializar sistema
    api_key = input("Introduce tu GROQ API KEY: ")
    rag_system = CustomerServiceRAG(api_key)
    
    # Opción 1: Desde PDFs
    # rag_system.initialize_from_pdfs("./docs")
    
    # Opción 2: Desde índice guardado
    # rag_system.initialize_from_saved_index()
    
    # Realizar consultas
    # response = rag_system.query("How do I change my password?")
    # print(response)
