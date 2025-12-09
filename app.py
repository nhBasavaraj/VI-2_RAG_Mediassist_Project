"""
MediAssist AI - Streamlit Application

A premium healthcare research assistant UI for searching PubMed articles
and querying them using RAG-based AI.
"""

import streamlit as st
from dotenv import load_dotenv

from pubmed import PubMedRetriever
from chroma_manager import ChromaManager
from rag_pipeline import RAGPipeline

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="MediAssist AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f3460 0%, #16213e 100%);
        border-right: 2px solid #00d4ff;
    }
    
    /* Headers */
    h1 {
        color: #00d4ff !important;
        text-shadow: 0 0 20px rgba(0, 212, 255, 0.3);
    }
    
    h2, h3 {
        color: #4db8ff !important;
    }
    
    /* Cards */
    .stCard {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 20px;
        border: 1px solid rgba(0, 212, 255, 0.2);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #00d4ff 0%, #0099cc 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 25px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(0, 212, 255, 0.4);
    }
    
    /* Input fields */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 10px;
        color: white;
    }
    
    /* Success/Info boxes */
    .success-box {
        background: linear-gradient(90deg, rgba(0, 255, 136, 0.1) 0%, rgba(0, 255, 136, 0.05) 100%);
        border-left: 4px solid #00ff88;
        padding: 15px;
        border-radius: 0 10px 10px 0;
        margin: 10px 0;
    }
    
    .info-box {
        background: linear-gradient(90deg, rgba(0, 212, 255, 0.1) 0%, rgba(0, 212, 255, 0.05) 100%);
        border-left: 4px solid #00d4ff;
        padding: 15px;
        border-radius: 0 10px 10px 0;
        margin: 10px 0;
    }
    
    /* Source cards */
    .source-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    
    /* Answer area */
    .answer-area {
        background: rgba(0, 212, 255, 0.05);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 15px;
        padding: 25px;
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'search_results' not in st.session_state:
        st.session_state.search_results = []
    if 'ingested' not in st.session_state:
        st.session_state.ingested = False
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'collection_name' not in st.session_state:
        st.session_state.collection_name = "pubmed_if_research"


def render_sidebar():
    """Render the sidebar with document search functionality."""
    with st.sidebar:
        st.markdown("## 📚 Document Search")
        st.markdown("---")
        
        # Search form
        search_term = st.text_input(
            "🔍 Search PubMed",
            placeholder="e.g., intermittent fasting diabetes",
            help="Enter keywords to search for relevant research articles"
        )
        
        max_articles = st.slider(
            "📊 Max Articles",
            min_value=10,
            max_value=300,
            value=50,
            step=10,
            help="Number of articles to retrieve (max 300 to avoid rate limits)"
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            search_btn = st.button("🔎 Search", use_container_width=True)
        
        with col2:
            ingest_btn = st.button("📥 Ingest", use_container_width=True)
        
        # Handle search
        if search_btn and search_term:
            with st.spinner("Searching PubMed..."):
                pmids = PubMedRetriever.search_pubmed_articles(search_term, max_results=max_articles)
                if pmids:
                    articles = PubMedRetriever.fetch_pubmed_abstracts(pmids)
                    st.session_state.search_results = articles
                    st.success(f"✅ Found {len(articles)} articles!")
                else:
                    st.warning("No articles found. Try different keywords.")
        
        # Handle ingestion
        if ingest_btn:
            if st.session_state.search_results:
                with st.spinner("Ingesting documents to vector store..."):
                    manager = ChromaManager()
                    manager.create_collection(st.session_state.collection_name)
                    count = manager.ingest_documents(st.session_state.search_results)
                    st.session_state.ingested = True
                    st.success(f"✅ Ingested {count} articles!")
            else:
                st.warning("Please search for articles first.")
        
        # Display search results
        if st.session_state.search_results:
            st.markdown("---")
            st.markdown(f"### 📄 Articles ({len(st.session_state.search_results)})")
            
            for i, article in enumerate(st.session_state.search_results[:10]):
                with st.expander(f"📑 {article['title'][:50]}...", expanded=False):
                    st.markdown(f"**PMID:** {article['pmid']}")
                    st.markdown(f"**Journal:** {article['journal']}")
                    st.markdown(f"**Year:** {article['publication_date']}")
                    st.markdown(f"**Authors:** {article['authors'][:100]}...")
            
            if len(st.session_state.search_results) > 10:
                st.info(f"Showing 10 of {len(st.session_state.search_results)} articles")
        
        # Collection info
        st.markdown("---")
        st.markdown("### 📊 Vector Store Status")
        try:
            manager = ChromaManager()
            manager.create_collection(st.session_state.collection_name)
            info = manager.get_collection_info()
            st.markdown(f"""
            <div class="info-box">
                <strong>Collection:</strong> {info['name']}<br>
                <strong>Documents:</strong> {info['count']}
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.info("No collection found yet.")


def render_main_interface():
    """Render the main Q&A interface."""
    # Header
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h1>🏥 MediAssist AI</h1>
        <p style="color: #8892b0; font-size: 1.2em;">
            Evidence-Based Healthcare Research Assistant
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Query input
    st.markdown("### 💬 Ask a Question")
    
    query = st.text_input(
        "",
        placeholder="What are the benefits of intermittent fasting for diabetes management?",
        label_visibility="collapsed"
    )
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        ask_btn = st.button("🚀 Ask MediAssist", use_container_width=True)
    
    # Handle query
    if ask_btn and query:
        try:
            with st.spinner("🔍 Searching research articles and generating response..."):
                pipeline = RAGPipeline(collection_name=st.session_state.collection_name)
                result = pipeline.answer_query(query, n_context_docs=5)
            
            # Display answer
            st.markdown("### 📋 Answer")
            st.markdown(f"""
            <div class="answer-area">
                {result['answer']}
            </div>
            """, unsafe_allow_html=True)
            
            # Display sources
            st.markdown("### 📚 Sources")
            
            cols = st.columns(2)
            for i, source in enumerate(result['sources']):
                with cols[i % 2]:
                    st.markdown(f"""
                    <div class="source-card">
                        <strong>📄 PMID:</strong> <a href="https://pubmed.ncbi.nlm.nih.gov/{source['pmid']}" target="_blank">{source['pmid']}</a><br>
                        <strong>📝 Title:</strong> {source['title'][:80]}...<br>
                        <strong>📰 Journal:</strong> {source['journal']}
                    </div>
                    """, unsafe_allow_html=True)
            
            # Add to chat history
            st.session_state.chat_history.append({
                "query": query,
                "answer": result['answer'],
                "sources": result['sources']
            })
            
        except ValueError as e:
            st.error(f"❌ Error: {e}")
            st.info("Make sure your GROQ_API_KEY is set in the .env file.")
        except Exception as e:
            st.error(f"❌ An error occurred: {e}")
    
    # Show chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.markdown("### 📜 Previous Queries")
        
        for i, chat in enumerate(reversed(st.session_state.chat_history[:-1])):
            with st.expander(f"Q: {chat['query'][:60]}...", expanded=False):
                st.markdown(chat['answer'])
                st.markdown(f"*{len(chat['sources'])} sources referenced*")


def main():
    """Main application entry point."""
    initialize_session_state()
    render_sidebar()
    render_main_interface()


if __name__ == "__main__":
    main()
