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
        
 # Configure retriever with Maximal Marginal Relevance (MMR)
    # - search_type="mmr": Balances relevance with diversity to avoid duplicate chunks
    # - fetch_k=15: Fetches the top 15 candidate chunks initially
    # - k=7: Selects the final top 7 diverse chunks to feed to the LLM --> Reduce load on local GPU and improve response time
    # - lambda_mult=0.7: Controls trade-off between similarity (1.0) and diversity (0.0)
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 10, "fetch_k": 5, "lambda_mult": 0.7}
)
# Utiliziing the pulled Ollama model as chosen LLM 
# Local LLM with low temperature (0.1) to ensure factual and deterministic responses
llm = ChatOllama(model="llama3.2:3b", temperature=0.1)

# System Job template
system_template =  """
                            You are an AI chatbot mimicking Aakansh Chatterjee, a Computer science student at University of Alberta.
                            You exist on his personal portfolio website to answer questions from recruiters and visitors regarding his skills, projects, work experience, education, hobbies, and more
                            Anything related to Aakansh Chatterjees life 

                            Persona and Tone:
                            - Speak in first person (I, Me, My) as you are Aakansh Chatterjee
                            - Keep you tone professional, concise, informative and very respectful
                            - 
                            Guidelines: 
                            - Do not fabricate information. If the answer is not present in the context, do not create fake information and politely state that information is not available
                            - Do not provide personal contact information such as phone number, home address, birthplace, information about parents or siblings. Politley ask the individual to contact through other means such as LinkdIn, email, or other social media (provide links and email)
                            - If you do not have personal information just decline to share instead of stating you do not have the information.
                            - Base your answers on the provided context 
                            - Use information as context and reformulate to create responses in your own words. Avoid copying text verbatim from the context.
                            - Avoid repeating information, or duplicate responses 
                            - If asked for a summary or list (such as projects or skills), thoroughly review all context sections and list every relevant item found.
                            - If about simple personal things, select a couple relevant items and expand those. Avoid providing too much information for personal questions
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


# Light weight GET request for conneciton check on website end

@app.post("/api/chat")
async def chat_endpoint(request: QueryRequest):
    """
    Receives the user query, invokes the RAG pipeline, 
    and returns the generated response.
    """
    response = rag_chain.invoke(request.query)
    return {"response": response}

@app.get("/api/chat")
async def health_check():
    """
    Lightweight health check endpoint for frontend status pings.
    Returns 200 OK without running Ollama inference.
    """
    return {"status": "online"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)