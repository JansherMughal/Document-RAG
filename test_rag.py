import unittest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from loader import load_pdf
from splitter import get_text_splitter, split_documents
from vectorstore import get_embeddings

class TestRAGComponents(unittest.TestCase):

    def test_text_splitter_config(self):
        """Verify the splitter has the correct chunk size and overlap."""
        splitter = get_text_splitter(chunk_size=500, chunk_overlap=75)
        self.assertEqual(splitter._chunk_size, 500)
        self.assertEqual(splitter._chunk_overlap, 75)

    @patch('loader.PyPDFLoader')
    def test_pdf_loading(self, mock_loader_class):
        """Test PDF loading logic."""
        mock_loader_instance = mock_loader_class.return_value
        mock_loader_instance.load.return_value = [Document(page_content="Test content")]
        docs = load_pdf("dummy.pdf")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "Test content")
        mock_loader_class.assert_called_once_with("dummy.pdf")

    def test_splitting_logic(self):
        """Test document splitting."""
        doc = Document(page_content="This is a long string that should be split into multiple chunks if the chunk size is small enough.")
        splitter = get_text_splitter(chunk_size=20, chunk_overlap=5)
        chunks = split_documents([doc], splitter)
        self.assertTrue(len(chunks) > 1)

    @patch('langchain_huggingface.HuggingFaceEmbeddings.__init__')
    def test_embeddings_init(self, mock_init):
        """Verify embeddings are initialized with bge-m3."""
        mock_init.return_value = None
        get_embeddings()
        mock_init.assert_called_once()
        args, kwargs = mock_init.call_args
        self.assertEqual(kwargs.get('model_name'), "BAAI/bge-m3")

if __name__ == "__main__":
    unittest.main()
