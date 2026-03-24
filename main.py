import os
import argparse
from loader import load_pdf
from splitter import get_text_splitter, split_documents
from vectorstore import get_vectorstore, load_vectorstore
from pipeline import get_rag_chain

def main():
    parser = argparse.ArgumentParser(description="Run a RAG pipeline on a PDF file.")
    parser.add_argument("--file", type=str, help="Path to the PDF file to ingest.")
    parser.add_argument("--query", type=str, help="The question to ask about the PDF.")
    args = parser.parse_args()

    if args.file and not os.path.exists(args.file):
        print(f"Error: File {args.file} not found.")
        return

    current_dir = os.path.dirname(os.path.abspath(__file__))
    persist_dir = os.path.join(current_dir, "chroma_db")

    if args.file:
        file_path = os.path.abspath(args.file)
        print(f"Ingesting {file_path}...")
        documents = load_pdf(file_path)
        splitter = get_text_splitter()
        chunks = split_documents(documents, splitter)
        vectorstore = get_vectorstore(chunks, persist_directory=persist_dir)
        print("Ingestion complete.")
    else:
        print("Loading existing vector store...")
        vectorstore = load_vectorstore(persist_directory=persist_dir)

    if args.query:
        print(f"Query: {args.query}")
        chain = get_rag_chain(vectorstore)
        response = chain.invoke(args.query)
        print("\n--- Response ---")
        print(response)
        print("----------------")
    else:
        print("No query provided. Use --query to ask a question.")

if __name__ == "__main__":
    main()
