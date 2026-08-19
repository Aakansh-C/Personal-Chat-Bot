from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


"""
Title - RAG Chatbot API for Portfolio 

Goal/Purpose: 

Author: Aakansh Chatterjee
Description:


    Links/Resources:
   
    
    Notes: Rought outline, not tested. Compiled code snips from various tutorials and documentation 
        Needs to be tested with a frontend website and debugged for any issues.

        Gemini was used to learn about FASTAPI and its various features and applications.

"""

# Utilzing FastAPI to create a backend API for the RAG chatbot, allowing frontend applications to send queries and receive responses. 
# The API will handle requests, process them through the RAG pipeline, and return the generated answers based on the indexed portfolio data.
app = FastAPI()

# Enable Cross-Origin Resource Sharing (CORS) --> Allowing requests from any frontend system
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# Same Ollama embedding model used for ingestion process of data.
embeddings = OllamaEmbeddings(model="nomic-embed-text")
# Loads the exist chromaDB vector store 
vector_store = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
# This fetches the top 3 most relevant chunks tot he query 
    # To increase the number of chunks fetched, modify the "k" value below
        
    # NOTE! --> In the low-end GUI testing, 3 resulted in too generalized information --> Explore the idea and response with value 7 or more
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# Utiliziing the pulled Ollama model as chosen LLM 
    #NOTE! - Temporature is a value that controls the randomness of the model's output. And so a lower value make the model more deterministic with the data 
    # Reducing hallucinations or misinterpretations of the data. --> To increase creativity in response, adjust the temperature.
llm = ChatOllama(model="llama3.2:3b", temperature=0.2)

# System Job template
system_template = """
You are an AI representative for my personal portfolio.
Answer questions about my experience, projects, skills, and background using ONLY the context provided below.
If the answer cannot be deduced from the context, state that the information isn't available and suggest reaching out directly.

Context:
{context}
"""

# Creating the final chat prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    ("human", "{question}")
])

# Combine the retrieved chunks into a single response
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

class QueryRequest(BaseModel):
    query: str

@app.post("/api/chat")
async def chat_endpoint(request: QueryRequest):
    """
    Receives the user query, invokes the RAG pipeline, 
    and returns the generated response.
    """
    response = rag_chain.invoke(request.query)
    return {"response": response}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)