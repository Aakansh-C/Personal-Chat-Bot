import os
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

"""
Title - Data Ingestion Pipeline for Portfolio RAG Chatbot

Goal/Purpose: This file takes markdown files and converts them into a ChromaDB vector store

Author: Aakansh Chatterjee
Description:
    Processes raw Markdown documentation (resume, technical projects, coursework),
    partitions them into structured semantic chunks, generates vector embeddings
    locally via Ollama (nomic-embed-text), and persists the indexed embeddings into
    a local ChromaDB vector store.


    Links/Resources:
    https://www.youtube.com/watch?v=aywZrzNaKjs&pp=ygUdTGFuZ2NoYWluIGNyYXNoIGNvdXJzZSBzaW1wbGU%3D
    https://www.youtube.com/watch?v=nAmC7SoVLd8

"""


def ingest_data():
    #CONDITION! - If we the data/files are updated, deleted, or added to
    # We clear all old information from the database prior to re-injesting the data folder --> this avoids duplicated data and ensures a database of latest information
    if os.path.exists("./chroma_db"):
        shutil.rmtree("./chroma_db")
        print("Cleared existing chroma_db.")

    os.makedirs("./data", exist_ok=True)
    loader = DirectoryLoader(
        "./data",
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()

    #NOTE! - The chunk size set here defines maximum characters per chunk --> Modificiation occurs here to adjust depth of detail for the RAG chatbot
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n# ", "\n## ", "\n---\n", "\n\n", "\n", " "]
    )
    chunks = text_splitter.split_documents(documents)

    # Initializes the local embedding model running via Ollama.
    # Ensure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull nomic-embed-text`).
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Converts text chunks into high-dimensional vectors and persists them to disk.
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print(f"Successfully indexed {len(chunks)} chunks into ChromaDB.")


if __name__ == "__main__":
    ingest_data()