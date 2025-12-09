"""
RAG Pipeline Module for MediAssist AI

This module implements a Retrieval-Augmented Generation pipeline
that answers healthcare questions using ChromaDB context and Groq's LLaMA 3 model.
"""

import os
from dotenv import load_dotenv
from groq import Groq
from chroma_manager import ChromaManager

# Load environment variables from .env file
load_dotenv()


class RAGPipeline:
    """RAG Pipeline for answering healthcare queries using research context."""

    SYSTEM_PROMPT = """You are MediAssist AI, a healthcare research assistant specializing in intermittent fasting research. 
Your role is to provide evidence-based answers to healthcare questions using the provided research context.

Guidelines:
1. Base your answers ONLY on the provided research context
2. Cite specific studies by mentioning their PMID when referencing findings
3. If the context doesn't contain enough information, acknowledge this limitation
4. Use clear, professional language suitable for healthcare providers
5. Highlight any conflicting findings between studies
6. Be concise but comprehensive"""

    PROMPT_TEMPLATE = """RESEARCH CONTEXT:
{context}

USER QUESTION: {query}

Based on the research context above, provide an evidence-based answer to the user's question. 
Cite relevant PMIDs when referencing specific findings."""

    def __init__(self, chroma_persist_dir: str = "./chroma_db", collection_name: str = "pubmed_if_research"):
        """
        Initialize the RAG Pipeline.

        Args:
            chroma_persist_dir: Directory where ChromaDB data is stored
            collection_name: Name of the collection to query
        """
        # Initialize ChromaDB manager
        self.chroma_manager = ChromaManager(persist_directory=chroma_persist_dir)
        self.chroma_manager.create_collection(collection_name)
        
        # Initialize Groq client
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not set. Get your key at https://console.groq.com")
        
        self.groq_client = Groq(api_key=api_key)
        self.model = "llama-3.3-70b-versatile"  # LLaMA 3.3 70B model

    def retrieve_context(self, query: str, n_results: int = 5) -> list:
        """
        Query the vector store for relevant research context.

        Args:
            query: User's question
            n_results: Number of documents to retrieve

        Returns:
            List of relevant documents with metadata
        """
        results = self.chroma_manager.query_documents(query, n_results=n_results)
        return results

    def build_prompt(self, query: str, context_docs: list) -> str:
        """
        Build a prompt with context and query.

        Args:
            query: User's question
            context_docs: Retrieved documents from ChromaDB

        Returns:
            Formatted prompt string
        """
        # Format context from retrieved documents
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            pmid = doc['metadata'].get('pmid', 'Unknown')
            title = doc['metadata'].get('title', 'Unknown Title')
            content = doc['document']
            context_parts.append(f"[{i}] PMID: {pmid}\nTitle: {title}\n{content}\n")
        
        context = "\n---\n".join(context_parts)
        
        return self.PROMPT_TEMPLATE.format(context=context, query=query)

    def generate_response(self, prompt: str) -> str:
        """
        Generate a response using Groq's LLaMA 3 model.

        Args:
            prompt: The formatted prompt with context and query

        Returns:
            Generated response from LLaMA 3
        """
        chat_completion = self.groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            model=self.model,
            temperature=0.3,  # Lower temperature for more factual responses
            max_tokens=1024
        )
        
        return chat_completion.choices[0].message.content

    def answer_query(self, query: str, n_context_docs: int = 5) -> dict:
        """
        Main method to answer a user query using the full RAG pipeline.

        Args:
            query: User's healthcare question
            n_context_docs: Number of context documents to retrieve

        Returns:
            Dictionary with answer and sources
        """
        # Step 1: Retrieve relevant context
        context_docs = self.retrieve_context(query, n_results=n_context_docs)
        
        # Step 2: Build prompt with context
        prompt = self.build_prompt(query, context_docs)
        
        # Step 3: Generate response
        response = self.generate_response(prompt)
        
        # Extract source information
        sources = [
            {
                "pmid": doc['metadata'].get('pmid'),
                "title": doc['metadata'].get('title'),
                "journal": doc['metadata'].get('journal'),
                "authors": doc['metadata'].get('authors')
            }
            for doc in context_docs
        ]
        
        return {
            "query": query,
            "answer": response,
            "sources": sources,
            "num_sources": len(sources)
        }


if __name__ == "__main__":
    # Quick test
    try:
        pipeline = RAGPipeline()
        result = pipeline.answer_query("What are the benefits of 16:8 intermittent fasting?")
        print(f"Answer: {result['answer']}")
        print(f"\nSources ({result['num_sources']}):")
        for s in result['sources']:
            print(f"  - [{s['pmid']}] {s['title']}")
    except ValueError as e:
        print(f"Error: {e}")
