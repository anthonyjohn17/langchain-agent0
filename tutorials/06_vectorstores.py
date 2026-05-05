#!/usr/bin/env python3
"""
LangChain Basics Tutorial - Part 6: Vector Stores and Embeddings
===============================================================

This tutorial covers:
- Text embeddings and vectorization
- Working with different vector stores
- Document loading and chunking
- Similarity search and retrieval
- RAG (Retrieval-Augmented Generation) patterns
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_community.document_loaders import TextLoader, UnstructuredFileLoader
from langchain_community.vectorstores import Chroma, FAISS
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain_core.retrievers import BaseRetriever
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain.storage import InMemoryStore
from langchain_core.documents import Document
from typing import List, Dict, Any
import tempfile

def setup_environment():
    """Load environment variables and check API keys."""
    print("🔧 Setting up environment...")
    load_dotenv()
    
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ OpenAI API key not found")
        return False
    
    print("✅ Environment setup complete!")
    return True

def basic_embeddings():
    """Demonstrate basic text embeddings."""
    print("\n🔤 Basic Text Embeddings")
    print("=" * 30)
    
    try:
        # Initialize embeddings
        embeddings = OpenAIEmbeddings()
        
        # Sample texts
        texts = [
            "The cat sat on the mat.",
            "A dog ran through the park.",
            "The weather is sunny today.",
            "Machine learning is fascinating.",
            "Python is a programming language."
        ]
        
        print("Generating embeddings for sample texts...")
        
        # Generate embeddings
        for i, text in enumerate(texts):
            embedding = embeddings.embed_query(text)
            print(f"Text {i+1}: {text}")
            print(f"Embedding dimensions: {len(embedding)}")
            print(f"First 5 values: {embedding[:5]}")
            print()
            
    except Exception as e:
        print(f"❌ Error: {e}")

def document_loading_and_chunking():
    """Demonstrate document loading and text chunking."""
    print("\n📄 Document Loading and Chunking")
    print("=" * 30)
    
    try:
        # Create sample text content
        sample_text = """
        LangChain is a framework for developing applications powered by language models.
        It provides a standard interface for chains, agents, and memory management.
        
        The framework includes several key components:
        1. LLM interfaces for different providers
        2. Prompt templates and management
        3. Output parsers for structured responses
        4. Memory systems for conversation context
        5. Vector stores for document retrieval
        
        LangChain makes it easy to build complex applications that can:
        - Process and analyze documents
        - Maintain conversation context
        - Integrate with external tools and APIs
        - Handle structured data and outputs
        
        This framework is particularly useful for building chatbots, document Q&A systems,
        and other AI-powered applications that require sophisticated reasoning and memory.
        """
        
        # Create a temporary text file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_text)
            temp_file_path = f.name
        
        try:
            # Load document
            loader = TextLoader(temp_file_path)
            documents = loader.load()
            print(f"Loaded {len(documents)} document(s)")
            print(f"Document content length: {len(documents[0].page_content)} characters")
            
            # Text chunking strategies
            print("\n1. Character-based chunking:")
            text_splitter = CharacterTextSplitter(
                chunk_size=100,
                chunk_overlap=20,
                separator="\n"
            )
            chunks = text_splitter.split_documents(documents)
            print(f"   Created {len(chunks)} chunks")
            for i, chunk in enumerate(chunks[:3]):  # Show first 3 chunks
                print(f"   Chunk {i+1}: {chunk.page_content[:80]}...")
            
            print("\n2. Recursive character chunking:")
            recursive_splitter = RecursiveCharacterTextSplitter(
                chunk_size=150,
                chunk_overlap=30,
                separators=["\n\n", "\n", " ", ""]
            )
            recursive_chunks = recursive_splitter.split_documents(documents)
            print(f"   Created {len(recursive_chunks)} chunks")
            for i, chunk in enumerate(recursive_chunks[:3]):
                print(f"   Chunk {i+1}: {chunk.page_content[:80]}...")
                
        finally:
            # Clean up temporary file
            os.unlink(temp_file_path)
            
    except Exception as e:
        print(f"❌ Error: {e}")

def vector_store_basics():
    """Demonstrate basic vector store operations."""
    print("\n🗄️ Vector Store Basics")
    print("=" * 30)
    
    try:
        # Initialize embeddings
        embeddings = OpenAIEmbeddings()
        
        # Sample documents
        documents = [
            Document(page_content="Python is a high-level programming language.", metadata={"source": "python_docs", "topic": "programming"}),
            Document(page_content="Machine learning is a subset of artificial intelligence.", metadata={"source": "ai_docs", "topic": "AI"}),
            Document(page_content="Data science involves analyzing and interpreting data.", metadata={"source": "data_docs", "topic": "data"}),
            Document(page_content="Web development includes frontend and backend technologies.", metadata={"source": "web_docs", "topic": "web"}),
            Document(page_content="Cloud computing provides scalable computing resources.", metadata={"source": "cloud_docs", "topic": "cloud"})
        ]
        
        # Create Chroma vector store
        print("Creating Chroma vector store...")
        chroma_db = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory="./chroma_db"
        )
        
        # Basic similarity search
        print("\nPerforming similarity search...")
        query = "What is programming?"
        results = chroma_db.similarity_search(query, k=2)
        
        print(f"Query: {query}")
        for i, result in enumerate(results):
            print(f"Result {i+1}: {result.page_content}")
            print(f"Metadata: {result.metadata}")
        
        # Search with metadata filtering
        print("\nSearching with metadata filter...")
        results = chroma_db.similarity_search(
            "learning and intelligence",
            k=2,
            filter={"topic": "AI"}
        )
        
        print("Results filtered by topic 'AI':")
        for i, result in enumerate(results):
            print(f"Result {i+1}: {result.page_content}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def advanced_vector_stores():
    """Demonstrate advanced vector store features."""
    print("\n🚀 Advanced Vector Stores")
    print("=" * 30)
    
    try:
        # Initialize embeddings
        embeddings = OpenAIEmbeddings()
        
        # Create documents with different types of content
        documents = [
            Document(page_content="The Python programming language was created by Guido van Rossum.", metadata={"type": "fact", "year": 1991}),
            Document(page_content="Python is known for its simplicity and readability.", metadata={"type": "opinion", "year": 2020}),
            Document(page_content="Machine learning algorithms can process large datasets.", metadata={"type": "fact", "year": 2020}),
            Document(page_content="AI will revolutionize many industries in the future.", metadata={"type": "prediction", "year": 2023}),
            Document(page_content="Data analysis helps businesses make better decisions.", metadata={"type": "fact", "year": 2020}),
            Document(page_content="Cloud computing reduces infrastructure costs.", metadata={"type": "fact", "year": 2020})
        ]
        
        # Create FAISS vector store (in-memory, fast)
        print("Creating FAISS vector store...")
        faiss_db = FAISS.from_documents(documents, embeddings)
        
        # Similarity search with score
        print("\nSimilarity search with scores:")
        query = "What is Python?"
        docs_and_scores = faiss_db.similarity_search_with_score(query, k=3)
        
        for i, (doc, score) in enumerate(docs_and_scores):
            print(f"Result {i+1} (Score: {score:.4f}): {doc.page_content}")
            print(f"Metadata: {doc.metadata}")
        
        # MMR (Maximum Marginal Relevance) search for diversity
        print("\nMMR search for diverse results:")
        mmr_results = faiss_db.max_marginal_relevance_search(
            query,
            k=3,
            fetch_k=5,
            lambda_mult=0.5
        )
        
        for i, result in enumerate(mmr_results):
            print(f"MMR Result {i+1}: {result.page_content}")
        
        # Save and load FAISS index
        print("\nSaving and loading FAISS index...")
        faiss_db.save_local("./faiss_index")
        
        # Load the saved index with security consideration
        loaded_db = FAISS.load_local("./faiss_index", embeddings, allow_dangerous_deserialization=True)
        print("FAISS index loaded successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def retrieval_qa_system():
    """Demonstrate a retrieval-based Q&A system."""
    print("\n❓ Retrieval Q&A System")
    print("=" * 30)
    
    try:
        # Initialize components
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        embeddings = OpenAIEmbeddings()
        
        # Create sample knowledge base
        knowledge_docs = [
            Document(page_content="LangChain is a framework for building LLM applications. It provides tools for chains, agents, and memory management.", metadata={"topic": "framework"}),
            Document(page_content="Vector stores like Chroma and FAISS store document embeddings for similarity search and retrieval.", metadata={"topic": "vector_stores"}),
            Document(page_content="Embeddings convert text into numerical vectors that capture semantic meaning. OpenAI's text-embedding-ada-002 is a popular embedding model.", metadata={"topic": "embeddings"}),
            Document(page_content="RAG (Retrieval-Augmented Generation) combines document retrieval with LLM generation to provide accurate, up-to-date information.", metadata={"topic": "RAG"}),
            Document(page_content="Document chunking splits long documents into smaller pieces for better processing and retrieval.", metadata={"topic": "chunking"}),
            Document(page_content="Similarity search finds the most relevant documents based on vector similarity between queries and stored documents.", metadata={"topic": "search"})
        ]
        
        # Create vector store
        vectorstore = Chroma.from_documents(knowledge_docs, embeddings)
        
        # Create retrieval Q&A chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True
        )
        
        # Test questions
        questions = [
            "What is LangChain?",
            "How do vector stores work?",
            "What is RAG?",
            "How does document chunking help?",
            "What are embeddings used for?"
        ]
        
        for question in questions:
            print(f"\nQuestion: {question}")
            result = qa_chain.invoke({"query": question})
            print(f"Answer: {result['result']}")
            print(f"Sources: {len(result['source_documents'])} documents")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def multi_vector_retrieval():
    """Demonstrate multi-vector retrieval strategies."""
    print("\n🔄 Multi-Vector Retrieval")
    print("=" * 30)
    
    try:
        # Initialize components
        embeddings = OpenAIEmbeddings()
        
        # Create documents with different representations
        documents = [
            Document(page_content="Python programming language", metadata={"type": "title"}),
            Document(page_content="Python is a high-level, interpreted programming language known for its simplicity and readability.", metadata={"type": "summary"}),
            Document(page_content="Python was created by Guido van Rossum and first released in 1991.", metadata={"type": "fact"}),
            Document(page_content="Python supports multiple programming paradigms including procedural, object-oriented, and functional programming.", metadata={"type": "feature"}),
            Document(page_content="Python has extensive libraries for data science, web development, and machine learning.", metadata={"type": "application"})
        ]
        
        # Create vector store
        vectorstore = Chroma.from_documents(documents, embeddings)
        
        # Create multi-vector retriever with proper chunk size and overlap
        retriever = MultiVectorRetriever(
            vectorstore=vectorstore,
            docstore=InMemoryStore(),
            child_splitter=RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
        )
        
        # Test retrieval with different query types
        queries = [
            "What is Python?",
            "Who created Python?",
            "What can Python do?",
            "When was Python released?"
        ]
        
        for query in queries:
            print(f"\nQuery: {query}")
            docs = retriever.get_relevant_documents(query)
            print(f"Retrieved {len(docs)} documents:")
            for i, doc in enumerate(docs):
                print(f"  {i+1}. {doc.page_content} (Type: {doc.metadata.get('type', 'unknown')})")
                
    except Exception as e:
        print(f"❌ Error: {e}")

def rag_implementation():
    """Demonstrate a complete RAG implementation."""
    print("\n🧠 RAG Implementation")
    print("=" * 30)
    
    try:
        # Initialize components
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1)
        embeddings = OpenAIEmbeddings()
        
        # Create a comprehensive knowledge base
        knowledge_base = [
            "LangChain is a framework for developing applications powered by language models.",
            "It provides a standard interface for chains, agents, and memory management.",
            "Vector stores store document embeddings for similarity search and retrieval.",
            "Embeddings convert text into numerical vectors that capture semantic meaning.",
            "RAG combines document retrieval with LLM generation for accurate information.",
            "Document chunking splits long documents into smaller, manageable pieces.",
            "Similarity search finds relevant documents based on vector similarity.",
            "Chroma and FAISS are popular vector store implementations.",
            "OpenAI's text-embedding-ada-002 is a widely-used embedding model.",
            "Retrieval-augmented generation improves LLM responses with external knowledge."
        ]
        
        # Create documents with consistent metadata
        documents = [Document(page_content=text, metadata={"source": f"doc_{i}"}) for i, text in enumerate(knowledge_base)]
        
        # Create vector store
        vectorstore = Chroma.from_documents(documents, embeddings)
        
        # Create RAG prompt template
        rag_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Use the following context to answer the question. If you don't know the answer, say so."),
            ("human", "Context: {context}\n\nQuestion: {question}")
        ])
        
        # Create RAG chain
        def rag_chain(question: str, k: int = 3):
            # Retrieve relevant documents
            docs = vectorstore.similarity_search(question, k=k)
            context = "\n".join([doc.page_content for doc in docs])
            
            # Generate response
            chain = rag_prompt | llm | StrOutputParser()
            response = chain.invoke({"context": context, "question": question})
            
            # Safely extract source metadata with error handling
            sources = []
            for doc in docs:
                if hasattr(doc, 'metadata') and doc.metadata and 'source' in doc.metadata:
                    sources.append(doc.metadata["source"])
                else:
                    sources.append("unknown")
            
            return {
                "question": question,
                "context": context,
                "response": response,
                "sources": sources
            }
        
        # Test RAG system
        test_questions = [
            "What is LangChain?",
            "How do vector stores work?",
            "What is the difference between embeddings and vector stores?",
            "How does RAG improve LLM responses?",
            "What are some popular vector store implementations?"
        ]
        
        for question in test_questions:
            print(f"\nQuestion: {question}")
            result = rag_chain(question)
            print(f"Answer: {result['response']}")
            print(f"Sources: {result['sources']}")
            print("-" * 50)
            
    except Exception as e:
        print(f"❌ Error: {e}")

def best_practices():
    """Show best practices for vector stores and embeddings."""
    print("\n💡 Best Practices")
    print("=" * 30)
    
    print("1. **Document Processing**:")
    print("   - Use appropriate chunk sizes (100-1000 characters)")
    print("   - Include meaningful metadata for filtering")
    print("   - Clean and preprocess text before chunking")
    print("   - Use overlapping chunks for better context")
    
    print("\n2. **Vector Store Selection**:")
    print("   - Chroma: Good for development and small datasets")
    print("   - FAISS: Fast and scalable for large datasets")
    print("   - Pinecone: Managed service for production")
    print("   - Weaviate: Good for complex metadata queries")
    
    print("\n3. **Embedding Models**:")
    print("   - Use domain-specific models when available")
    print("   - Consider embedding dimensions and cost")
    print("   - Cache embeddings for repeated documents")
    print("   - Monitor embedding quality and relevance")
    
    print("\n4. **Retrieval Strategies**:")
    print("   - Use appropriate k values for retrieval")
    print("   - Implement MMR for diverse results")
    print("   - Use metadata filtering when possible")
    print("   - Combine multiple retrieval methods")
    
    print("\n5. **Performance Optimization**:")
    print("   - Use batch operations for large datasets")
    print("   - Implement caching for frequent queries")
    print("   - Monitor vector store performance")
    print("   - Use appropriate similarity metrics")
    
    print("\n6. **RAG Best Practices**:")
    print("   - Provide clear context to the LLM")
    print("   - Use appropriate chunk sizes for context")
    print("   - Implement source attribution")
    print("   - Validate retrieved information")
    print("   - Handle cases with no relevant context")

def main():
    """Run the vector stores and embeddings tutorial."""
    print("🚀 LangChain Basics Tutorial - Part 6: Vector Stores and Embeddings")
    print("=" * 70)
    
    # Setup environment
    if not setup_environment():
        return
    
    # Run examples
    basic_embeddings()
    document_loading_and_chunking()
    vector_store_basics()
    advanced_vector_stores()
    retrieval_qa_system()
    multi_vector_retrieval()
    rag_implementation()
    best_practices()
    
    print("\n✅ Tutorial complete! You now understand:")
    print("- Text embeddings and vectorization")
    print("- Document loading and chunking strategies")
    print("- Working with different vector stores")
    print("- Similarity search and retrieval")
    print("- Building RAG systems")
    print("- Best practices for production use")

if __name__ == "__main__":
    main()
