# backend/rag_engine.py

# backend/rag_engine.py

import os
from typing import Optional
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from backend.config import RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP

def initialize_rag_db(text_content: str) -> FAISS:
    """
    Initializes a FAISS vector store with the provided text content.
    Splits the text into chunks, creates embeddings, and stores them.
    This function is intended for one-time setup at the beginning of the app.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Google Gemini API Key not found for RAG embeddings.")

    print("--- RAG Engine: Initializing FAISS Vector Store ---")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=RAG_CHUNK_SIZE,
        chunk_overlap=RAG_CHUNK_OVERLAP
    )
    texts = text_splitter.split_text(text_content)
    documents = [Document(page_content=t) for t in texts]
    vector_store = FAISS.from_documents(documents, embeddings)
    print(f"--- RAG Engine: FAISS Vector Store initialized with {len(documents)} chunks ---")
    return vector_store

def update_rag_db(vector_store: FAISS, new_text: str) -> FAISS:
    """
    Adds new text content to an existing FAISS vector store.
    This is used to update the knowledge base with student performance data.
    """
    print("--- RAG Engine: Updating FAISS Vector Store with new data ---")
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Google Gemini API Key not found for RAG embeddings.")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=RAG_CHUNK_SIZE,
        chunk_overlap=RAG_CHUNK_OVERLAP
    )
    texts = text_splitter.split_text(new_text)
    new_documents = [Document(page_content=t) for t in texts]

    # Add the new documents to the existing index
    vector_store.add_documents(new_documents)
    print(f"--- RAG Engine: Added {len(new_documents)} new documents to the vector store ---")
    return vector_store

def get_rag_context(query: str, vector_store: FAISS, k: int = 2) -> str | None:
    """
    Retrieves relevant context from the FAISS vector store based on the query.
    Returns a concatenated string of the top k relevant documents.
    """
    print(f"--- RAG Engine: Retrieving context for query: '{query[:50]}...' ---")
    if vector_store is None:
        print("RAG Engine: Vector store not initialized. Returning None.")
        return None
    try:
        docs = vector_store.similarity_search(query, k=k)
        if docs:
            context = "\n\n".join([doc.page_content for doc in docs])
            print(f"--- RAG Engine: Retrieved {len(docs)} documents. ---")
            return context
        else:
            print("--- RAG Engine: No relevant documents found. ---")
            return None
    except Exception as e:
        print(f"--- RAG Engine Error during retrieval: {e} ---")
        return None