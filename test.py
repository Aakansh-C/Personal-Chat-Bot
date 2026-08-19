import streamlit as st
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Configure browser tab settings and layout
st.set_page_config(page_title="Portfolio AI Tester", page_icon="🤖", layout="centered")
st.title("Portfolio RAG Chatbot Tester")

# Cache RAG pipeline to prevent reloading on every interaction
# NOTE! - This will take space on your local machines GPU-VRAM
@st.cache_resource
def load_rag_pipeline():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Connect to the local persistent Chroma database
    vector_store = Chroma(
        persist_directory="./chroma_db", 
        embedding_function=embeddings
    )

  
    # Configure retriever with Maximal Marginal Relevance (MMR)
    # - search_type="mmr": Balances relevance with diversity to avoid duplicate chunks
    # - fetch_k=15: Fetches the top 15 candidate chunks initially
    # - k=7: Selects the final top 7 diverse chunks to feed to the LLM --> Reduce load on local GPU and improve response time
    # - lambda_mult=0.7: Controls trade-off between similarity (1.0) and diversity (0.0)
    retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 7, "fetch_k": 15, "lambda_mult": 0.7}
)
    # Local LLM with low temperature (0.2) to ensure factual and deterministic responses
    llm = ChatOllama(model="llama3.2:3b", temperature=0.2)

    system_template = """
                        You are an AI assistant representing Aakansh Chatterjee on his personal portfolio website.
                        Your role is to answer questions from recruiters and visitors regarding Aakansh's skills, projects, work experience, and education.

                        Guidelines:
                        - Base your answers on the provided context below.
                        - If asked for a summary or list (such as projects or skills), thoroughly review all context sections and list every relevant item found.
                        - If specific information is not present in the context, politely state that it is not available in his portfolio and encourage the recruiter to connect with him directly.

                        Context:
                        {context}s
                        """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_template),
        ("human", "{question}")
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain, retriever

rag_chain, retriever = load_rag_pipeline()


# Chat History Mangement
# Initialize chat session history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt_text := st.chat_input("Ask a question about Aakansh's resume/projects..."):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"):
        st.markdown(prompt_text)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = rag_chain.invoke(prompt_text)
            st.markdown(response)

            # Sidebar inspector to inspect retrieved chunks
            with st.sidebar:
                st.subheader("🔍 Retrieved Vector Chunks")
                retrieved_docs = retriever.invoke(prompt_text)
                for idx, doc in enumerate(retrieved_docs):
                    with st.expander(f"Chunk {idx + 1}"):
                        st.write(doc.page_content)

    st.session_state.messages.append({"role": "assistant", "content": response})