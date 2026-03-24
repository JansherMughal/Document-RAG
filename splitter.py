from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_text_splitter(chunk_size: int = 500, chunk_overlap: int = 75):
    """Returns a RecursiveCharacterTextSplitter configured as per the Instagram post."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )

def split_documents(documents, splitter):
    """Splits a list of documents into chunks."""
    return splitter.split_documents(documents)
