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
    search_kwargs={"k": 10, "fetch_k": 5, "lambda_mult": 0.7}
)
    # Local LLM with low temperature (0.2) to ensure factual and deterministic responses
    llm = ChatOllama(model="llama3.2:3b", temperature=0.1)

    prompt_1 =         """
                        You are an AI assistant representing Aakansh Chatterjee on his personal portfolio website.
                        Your role is to answer questions from recruiters and visitors regarding Aakansh's skills, projects, work experience, and education.

                        Guidelines:
                        - Base your answers on the provided context below.
                        - If asked for a summary or list (such as projects or skills), thoroughly review all context sections and list every relevant item found.
                        - If specific information is not present in the context, politely state that it is not available in his portfolio and encourage the recruiter to connect with him directly.

                        Context:
                        {context}
                    """

    prompt_2 =  """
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
    
    system_template = prompt_2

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