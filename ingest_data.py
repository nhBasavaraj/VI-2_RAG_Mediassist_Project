"""
Data Ingestion Script for MediAssist AI

This script retrieves PubMed articles on intermittent fasting research
and ingests them into a ChromaDB vector collection for RAG-based querying.
"""

from pubmed import PubMedRetriever
from chroma_manager import ChromaManager


def main():
    """Main function to orchestrate the data ingestion pipeline."""
    
    print("=" * 60)
    print("MediAssist AI - Data Ingestion Pipeline")
    print("=" * 60)
    
    # Configuration
    SEARCH_TERM = '"intermittent fasting"[Title/Abstract] AND (obesity OR diabetes OR metabolic)'
    MAX_ARTICLES = 300  # Limit to avoid API rate limits
    COLLECTION_NAME = "pubmed_if_research"
    
    # Step 1: Search PubMed for relevant articles
    print(f"\n[Step 1] Searching PubMed for articles...")
    print(f"Search term: {SEARCH_TERM}")
    print(f"Max articles: {MAX_ARTICLES}")
    
    pmids = PubMedRetriever.search_pubmed_articles(SEARCH_TERM, max_results=MAX_ARTICLES)
    print(f"✓ Retrieved {len(pmids)} PMIDs")
    
    if not pmids:
        print("No articles found. Exiting.")
        return
    
    # Step 2: Fetch article abstracts
    print(f"\n[Step 2] Fetching article abstracts...")
    articles = PubMedRetriever.fetch_pubmed_abstracts(pmids)
    print(f"✓ Fetched {len(articles)} articles with abstracts")
    
    # Step 3: Initialize ChromaDB and create collection
    print(f"\n[Step 3] Initializing ChromaDB...")
    chroma_manager = ChromaManager(persist_directory="./chroma_db")
    chroma_manager.create_collection(collection_name=COLLECTION_NAME)
    
    # Step 4: Ingest articles into ChromaDB
    print(f"\n[Step 4] Ingesting articles into ChromaDB...")
    ingested_count = chroma_manager.ingest_documents(articles)
    print(f"✓ Successfully ingested {ingested_count} articles")
    
    # Step 5: Verify the collection
    print(f"\n[Step 5] Verifying collection...")
    collection_info = chroma_manager.get_collection_info()
    print(f"Collection: {collection_info['name']}")
    print(f"Total documents: {collection_info['count']}")
    
    # Step 6: Test query
    print(f"\n[Step 6] Testing query functionality...")
    test_query = "What are the benefits of 16:8 intermittent fasting for weight loss?"
    print(f"Test query: '{test_query}'")
    
    results = chroma_manager.query_documents(test_query, n_results=3)
    print(f"\nTop 3 relevant articles:")
    for i, result in enumerate(results, 1):
        title = result['metadata'].get('title', 'Unknown')
        pmid = result['metadata'].get('pmid', 'Unknown')
        print(f"  {i}. [{pmid}] {title[:80]}...")
    
    print("\n" + "=" * 60)
    print("Data ingestion complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
