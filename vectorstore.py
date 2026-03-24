import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DEFAULT_COLLECTION = "eBook-How-to-Build-a-Career-in-AI"


def get_embeddings():
    """Returns the BAAI/bge-m3 embeddings model."""
    model_name = "BAAI/bge-m3"
    model_kwargs = {'device': 'cuda'} # Change to 'cpu' if GPU is not available
    encode_kwargs = {'normalize_embeddings': True}
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

def get_vectorstore(documents, collection_name=DEFAULT_COLLECTION, persist_directory=None):
    """Creates or updates a Chroma vector store with Hugging Face embeddings, preventing duplicates for the same source."""
    if persist_directory is None:
        persist_directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
    embeddings = get_embeddings()
    
    # Load existing vectorstore to check for existing documents
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name=collection_name
    )

    if documents:
        # Get the unique source from the first document (assuming all chunks in this batch belong to the same file)
        source = documents[0].metadata.get("source")
        if source:
            # Check if source exists in the vector store
            existing_docs = vectorstore.get(where={"source": source})
            if existing_docs and existing_docs["ids"]:
                print(f"File '{source}' already exists in DB. Deleting {len(existing_docs['ids'])} old chunks and re-ingesting...")
                vectorstore.delete(ids=existing_docs["ids"])
            else:
                print(f"Ingesting new file: '{source}'")

        # Add the new documents
        vectorstore.add_documents(documents)
    
    return vectorstore

def load_vectorstore(persist_directory=None, collection_name=DEFAULT_COLLECTION):
    """Loads an existing Chroma vector store."""
    if persist_directory is None:
        persist_directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name=collection_name
    )
