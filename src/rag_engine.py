import os
from typing import List, Dict, Any, Union
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

class RAGEngine:
    """
    Core engine for Retrieval-Augmented Generation.
    Handles document ingestion, vector storage, and conversational retrieval.
    """
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API Key is required")
        
        self.embeddings = OpenAIEmbeddings(
            api_key=self.api_key,
            model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        )
        self.vector_store = None
        self.chain = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )

    def process_files(self, file_paths: List[str]) -> int:
        """
        Ingest, split, and embed documents.
        
        Args:
            file_paths: List of absolute paths to documents.
            
        Returns:
            int: Number of chunks created.
        """
        documents = []
        for path in file_paths:
            try:
                if path.endswith(".pdf"):
                    loader = PyMuPDFLoader(path)
                    documents.extend(loader.load())
                elif path.endswith(".txt"):
                    loader = TextLoader(path)
                    documents.extend(loader.load())
                elif path.endswith(".md"):
                    loader = UnstructuredMarkdownLoader(path)
                    documents.extend(loader.load())
            except Exception as e:
                print(f"Error loading {path}: {e}")
        
        if not documents:
            raise ValueError("No valid documents found or processed.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            add_start_index=True
        )
        chunks = text_splitter.split_documents(documents)
        
        # Create Vector Store
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        
        # Custom Prompt Template
        template = """You are a helpful AI assistant specializing in document analysis. 
        Use the following pieces of retrieved context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Keep the answer concise and professional.

        Context:
        {context}

        Question: {question}
        Helpful Answer:"""
        
        QA_PROMPT = PromptTemplate(
            template=template, input_variables=["context", "question"]
        )

        # Initialize Chain
        llm = ChatOpenAI(
            temperature=0.2, 
            api_key=self.api_key,
            base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
            model_name=os.getenv("MODEL_NAME", "gpt-4o-mini")
        )
        
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 4}),
            memory=self.memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": QA_PROMPT}
        )
        
        return len(chunks)

    def ask(self, question: str) -> Dict[str, Any]:
        """
        Query the RAG chain and return answer with sources.
        
        Args:
            question: User query string.
            
        Returns:
            Dict containing 'answer' and 'sources'.
        """
        if not self.chain:
            return {"answer": "Please process documents first.", "sources": []}
        
        response = self.chain.invoke({"question": question})
        
        answer = response.get("answer", "No answer generated.")
        source_docs = response.get("source_documents", [])
        
        sources = []
        for doc in source_docs:
            source_info = {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            sources.append(source_info)
            
        return {
            "answer": answer,
            "sources": sources
        }

