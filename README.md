# AI-Powered PDF Question Answering System

An AI-powered PDF Question Answering System that uses Retrieval-Augmented Generation (RAG) to answer user queries based on uploaded PDF documents.

## Features

- Upload any PDF document
- Ask questions about the uploaded PDF
- AI-powered responses using Groq LLM
- Semantic search using FAISS
- Hugging Face sentence embeddings
- Interactive Streamlit interface
- Multiple LLM selection
- Chat history support

## Tech Stack

- Python
- Streamlit
- LangChain
- Groq LLM
- Hugging Face Embeddings
- FAISS
- PyPDFLoader

## Project Structure

```
.
├── app.py
├── requirements.txt
├── .env
├── README.md
└── temp.pdf
```

## Installation

1. Clone the repository

```bash
git clone https://github.com/your-username/ai-powered-pdf-question-answering-system.git
```

2. Move into the project directory

```bash
cd ai-powered-pdf-question-answering-system
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Create a `.env` file

```env
GROQ_API_KEY=your_api_key_here
```

5. Run the application

```bash
streamlit run app.py
```

## How It Works

1. Upload a PDF document.
2. The PDF is split into smaller text chunks.
3. Hugging Face Embeddings convert each chunk into vectors.
4. FAISS stores the vectors for semantic search.
5. LangChain retrieves the most relevant chunks.
6. Groq LLM generates answers using the retrieved context.

## Future Improvements

- Support DOCX, TXT, and PPTX files
- Conversation memory
- Multiple document upload
- Source citations
- Cloud deployment

## Author

**Vishwas HT**
