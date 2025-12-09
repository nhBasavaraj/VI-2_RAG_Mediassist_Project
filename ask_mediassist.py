"""
MediAssist AI - Interactive Q&A Interface

This script provides a command-line interface for asking healthcare
questions about intermittent fasting research.
"""

import sys
from rag_pipeline import RAGPipeline


def print_header():
    """Print the application header."""
    print("\n" + "=" * 60)
    print("🏥 MediAssist AI - Healthcare Research Assistant")
    print("=" * 60)
    print("Ask questions about intermittent fasting research.")
    print("Type 'quit' or 'exit' to end the session.\n")


def print_response(result: dict):
    """Print the response in a formatted way."""
    print("\n" + "-" * 60)
    print("📋 ANSWER:")
    print("-" * 60)
    print(result['answer'])
    
    print("\n" + "-" * 60)
    print(f"📚 SOURCES ({result['num_sources']} articles referenced):")
    print("-" * 60)
    for i, source in enumerate(result['sources'], 1):
        print(f"  [{i}] PMID: {source['pmid']}")
        print(f"      Title: {source['title']}")
        print(f"      Journal: {source['journal']}")
        print()


def main():
    """Main function to run the interactive Q&A."""
    print_header()
    
    # Check for command line argument
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        try:
            pipeline = RAGPipeline()
            print(f"🔍 Query: {query}")
            result = pipeline.answer_query(query)
            print_response(result)
        except ValueError as e:
            print(f"❌ Error: {e}")
        return
    
    # Interactive mode
    try:
        pipeline = RAGPipeline()
        print("✅ RAG Pipeline initialized successfully!\n")
    except ValueError as e:
        print(f"❌ Error: {e}")
        print("\nPlease set your Groq API key:")
        print("  export GROQ_API_KEY='your-key-here'")
        return
    
    while True:
        try:
            query = input("🔍 Your question: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thank you for using MediAssist AI. Goodbye!")
                break
            
            print("\n⏳ Searching research articles and generating response...")
            result = pipeline.answer_query(query)
            print_response(result)
            
        except KeyboardInterrupt:
            print("\n\n👋 Session ended. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again with a different question.\n")


if __name__ == "__main__":
    main()
