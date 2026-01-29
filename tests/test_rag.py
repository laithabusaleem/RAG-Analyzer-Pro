
import os
import pytest
from unittest.mock import MagicMock, patch
from src.rag_engine import RAGEngine

# Mock the entire LangChain ecosystem to avoid real API calls during basic logic tests
@patch("src.rag_engine.OpenAIEmbeddings")
@patch("src.rag_engine.ChatOpenAI")
@patch("src.rag_engine.FAISS")
class TestRAGEngine:
    
    def test_initialization(self, mock_faiss, mock_chat, mock_embeddings):
        """Test authentication and component initialization."""
        engine = RAGEngine(api_key="test-key")
        assert engine.api_key == "test-key"
        mock_embeddings.assert_called_once()

    def test_process_files_flow(self, mock_faiss, mock_chat, mock_embeddings):
        """Test the file processing pipeline."""
        engine = RAGEngine(api_key="test-key")
        
        # Mock loader return
        with patch("src.rag_engine.TextLoader") as MockLoader:
            instance = MockLoader.return_value
            instance.load.return_value = [MagicMock(page_content="test content")]
            
            # Setup FAISS mock
            mock_vector_store = MagicMock()
            mock_faiss.from_documents.return_value = mock_vector_store
            
            num_chunks = engine.process_files(["test.txt"])
            
            # Verification
            assert num_chunks > 0
            mock_faiss.from_documents.assert_called_once()
            assert engine.vector_store is not None
            assert engine.chain is not None

    def test_ask_without_processing(self, mock_faiss, mock_chat, mock_embeddings):
        """Test asking before processing documents."""
        engine = RAGEngine(api_key="test-key")
        response = engine.ask("Hello?")
        assert isinstance(response, dict)
        assert "answer" in response
        assert response["answer"] == "Please process documents first."

