# RAG Project Overview

This project implements a Retrieval-Augmented Generation (RAG) system based on modern LangChain practices, utilizing local embeddings and Google Gemini for intelligent document querying.

## Features
- **Local Embeddings**: Uses `BAAI/bge-m3` to ensure semantic data remains local during vectorization.
- **Advanced LLM**: Uses **Google Gemini 2.5 Flash Lite** for superior and fast answer generation.
- **Interactive UI**: Includes a **Chainlit** chat interface with PDF upload support.
- **Duplicate Prevention**: Intelligently handles re-syncing the same documents.

## Quick Start

### 1. Prerequisites
- Python 3.10+
- A Google AI Studio API key (Gemini).

### 2. Setup
Clone or copy this directory and install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration
Create a `.env` file from the template and add your `GEMINI_API_KEY`.

### 4. Interactive Usage (Recommended)
Launch the beautiful Chainlit UI to chat with your handbook:
```bash
chainlit run app.py -w
```
If the database is empty, the UI will prompt you to upload a PDF.

### 5. CLI Usage
**Ingest a PDF:**
```bash
python main.py --file "path/to/your/document.pdf"
```

**Query via CLI:**
```bash
python main.py --query "What is shown in Table 3.1?"
```

For more details on how each part works, see [components.md](components.md).
