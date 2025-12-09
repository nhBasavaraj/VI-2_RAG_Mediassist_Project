"""
ChromaDB Manager Module for MediAssist AI

This module provides functionality to create and manage Chroma collections
for storing and retrieving PubMed research articles.
"""

import chromadb
from chromadb.config import Settings


class ChromaManager:
    """Manages ChromaDB collections for storing and querying PubMed articles."""

    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Initialize the ChromaManager with a persistent ChromaDB client.

        Args:
            persist_directory: Directory to persist the ChromaDB data
        """
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = None

    def create_collection(self, collection_name: str = "pubmed_articles") -> None:
        """
        Create or get an existing collection for PubMed articles.

        Args:
            collection_name: Name of the collection to create/get
        """
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "PubMed articles on intermittent fasting research"}
        )
        print(f"Collection '{collection_name}' ready. Current count: {self.collection.count()}")

    def ingest_documents(self, articles: list) -> int:
        """
        Ingest PubMed articles into the ChromaDB collection.

        Args:
            articles: List of article dictionaries from PubMedRetriever

        Returns:
            Number of articles successfully ingested
        """
        if self.collection is None:
            raise ValueError("Collection not initialized. Call create_collection() first.")

        documents = []
        metadatas = []
        ids = []

        for article in articles:
            # Combine abstract sections into a single text
            abstract_text = " ".join(
                f"{section}: {text}" 
                for section, text in article.get("abstract", {}).items()
                if text
            )

            # Skip articles without meaningful content
            if abstract_text == "SUMMARY: No Abstract":
                continue

            # Create document text (title + abstract)
            doc_text = f"Title: {article['title']}\n\nAbstract: {abstract_text}"

            documents.append(doc_text)
            metadatas.append({
                "pmid": article["pmid"],
                "title": article["title"],
                "journal": article["journal"],
                "authors": article["authors"],
                "publication_date": article["publication_date"]
            })
            ids.append(f"pmid_{article['pmid']}")

        # Ingest in batches to avoid memory issues
        batch_size = 100
        ingested_count = 0

        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i + batch_size]
            batch_metas = metadatas[i:i + batch_size]
            batch_ids = ids[i:i + batch_size]

            self.collection.add(
                documents=batch_docs,
                metadatas=batch_metas,
                ids=batch_ids
            )
            ingested_count += len(batch_docs)
            print(f"Ingested batch {i // batch_size + 1}: {len(batch_docs)} articles")

        return ingested_count

    def query_documents(self, query: str, n_results: int = 5) -> list:
        """
        Query the collection for relevant documents.

        Args:
            query: The search query
            n_results: Number of results to return

        Returns:
            List of matching documents with metadata
        """
        if self.collection is None:
            raise ValueError("Collection not initialized. Call create_collection() first.")

        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )

        # Format results for easier consumption
        formatted_results = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                formatted_results.append({
                    "document": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results.get("distances") else None
                })

        return formatted_results

    def get_collection_info(self) -> dict:
        """
        Get information about the current collection.

        Returns:
            Dictionary with collection statistics
        """
        if self.collection is None:
            return {"error": "Collection not initialized"}

        return {
            "name": self.collection.name,
            "count": self.collection.count(),
            "metadata": self.collection.metadata
        }


if __name__ == "__main__":
    # Quick test of the ChromaManager
    manager = ChromaManager()
    manager.create_collection("test_collection")
    print(f"Collection info: {manager.get_collection_info()}")
