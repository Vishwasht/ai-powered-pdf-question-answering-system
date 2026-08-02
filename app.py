import os

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# -------------------------------------------------
# Load Environment Variables
# -------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]


# -------------------------------------------------
# RAG Function
# -------------------------------------------------

@st.cache_resource
def load_rag(uploaded_file, model_name):

    # Save Uploaded PDF

    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load PDF

    loader = PyPDFLoader("temp.pdf")
    docs = loader.load()

    print(f"Loaded {len(docs)} Pages")

    # Chunking

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20
    )

    chunked_data = splitter.split_documents(docs)

    print(f"Created {len(chunked_data)} Chunks")

    # Embeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Embeddings Created")

    # FAISS

    vector_db = FAISS.from_documents(
        chunked_data,
        embeddings
    )

    print("Vector Database Created")

    # Retriever

    retriever = vector_db.as_retriever(
        search_kwargs={"k":3}
    )

    print("Retriever Ready")

    # LLM

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=model_name
    )

    # Prompt

    prompt_template = PromptTemplate(
        input_variables=["context","question"],
        template="""

You are an AI Document Assistant.

Rules:

- Answer ONLY from the uploaded PDF.
- Do NOT use your own knowledge.
- If the answer is present in the document, answer clearly.
- If the answer is not present or the question is unrelated, reply exactly:

"I'm an AI assistant designed to answer questions only from the uploaded PDF document. Please ask a question related to the uploaded document."

Context:
{context}

Question:
{question}

Answer:

"""
    )

    return retriever, llm, prompt_template


# -------------------------------------------------
# Streamlit Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Document Question Answering System",
    page_icon="📄",
    layout="wide"
)

st.title("🤖 Chat with Vishwas")
st.caption(
    "Powered by LangChain • Groq LLM • Hugging Face Embeddings • FAISS Vector Store"
)

# -------------------------------------------------
# Upload PDF
# -------------------------------------------------

uploaded_file = st.file_uploader(
    "📄 Upload a PDF Document",
    type=["pdf"]
)

if uploaded_file is None:
    st.info("Please upload a PDF document.")
    st.stop()

# -------------------------------------------------
# Session State
# -------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": """
You are an AI Document Assistant.

Answer ONLY from the uploaded PDF document.

If the answer is not available in the uploaded document, reply:

Sorry, I couldn't find the requested information in the uploaded document.
"""
        }
    ]


# -------------------------------------------------
# Sidebar
# -------------------------------------------------

with st.sidebar:

    st.title("📄 Document Question Answering System")

    model = st.selectbox(
        "Choose LLM",
        [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant"
        ]
    )

    if st.button("+ New Chat"):

        st.session_state.messages = [
            {
                "role": "system",
                "content": """
You are an AI Document Assistant.

Answer ONLY from the uploaded PDF document.

If the answer is not available in the uploaded document, reply:

Sorry, I couldn't find the requested information in the uploaded document.
"""
            }
        ]

        st.session_state.chat_history = []

    st.divider()

    st.subheader("Recent Chats")

    for chat in reversed(st.session_state.chat_history[-10:]):
        st.write(chat)


# -------------------------------------------------
# Load RAG Pipeline
# -------------------------------------------------

with st.spinner("Processing PDF... Please wait..."):

    retriever, llm, prompt_template = load_rag(
        uploaded_file,
        model
    )


# -------------------------------------------------
# Display Previous Messages
# -------------------------------------------------

for message in st.session_state.messages:

    if message["role"] == "user":

        with st.chat_message("user"):
            st.write(message["content"])

    elif message["role"] == "assistant":

        with st.chat_message("assistant"):
            st.write(message["content"])


# -------------------------------------------------
# Chat Input
# -------------------------------------------------

question = st.chat_input("Ask anything from the uploaded document...")

if question:

    # Store Recent Chat
    st.session_state.chat_history.append(question[:50])

    # Store User Message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    # Display User Message
    with st.chat_message("user"):
        st.write(question)

    # Display Assistant Response
    with st.chat_message("assistant"):

        response_placeholder = st.empty()

        # -------------------------------------------------
        # Retrieve Relevant Chunks
        # -------------------------------------------------

        retrieved_docs = retriever.invoke(question)

        context = "\n\n".join(
            [doc.page_content for doc in retrieved_docs]
        )

        # -------------------------------------------------
        # Create Final Prompt
        # -------------------------------------------------

        final_prompt = prompt_template.format(
            context=context,
            question=question
        )

        # -------------------------------------------------
        # Generate Answer
        # -------------------------------------------------

        response = llm.invoke(final_prompt)

        answer = response.content

        response_placeholder.write(answer)

        # -------------------------------------------------
        # Save Assistant Response
        # -------------------------------------------------

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )