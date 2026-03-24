import os
import chromadb
from vectorstore import get_embeddings

def inspect_db(persist_directory=None):
    """Lists collections and document counts in the Chroma database."""
    if persist_directory is None:
        persist_directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
    client = chromadb.PersistentClient(path=persist_directory)
    collections = client.list_collections()
    
    print(f"--- Database Inspection ({persist_directory}) ---")
    if not collections:
        print("No collections found.")
        return

    for col in collections:
        count = col.count()
        print(f"Collection: {col.name}")
        print(f"  - Document Count: {count}")
        
        if count > 0:
            # Show a sample of the first document's metadata
            sample = col.peek(1)
            print(f"  - Sample Metadata: {sample['metadatas'][0] if sample['metadatas'] else 'None'}")
            print(f"  - Sample Content (first 100 chars): {sample['documents'][0][:100]}...")
    print("------------------------------------------------")

if __name__ == "__main__":
    inspect_db()
