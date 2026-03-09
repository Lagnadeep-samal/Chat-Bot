"""Streamlit UI for Agentic RAG System"""

import streamlit as st
from pathlib import Path
import sys
import time

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorestore import VectorStore
from src.graphbuilder.graph_builder import GraphBuilder


# Page configuration
st.set_page_config(
    page_title="🤖 RAG Search",
    page_icon="🔍",
    layout="centered"
)

# Simple CSS
st.markdown("""
<style>
.stButton > button {
    width: 100%;
    background-color: #4CAF50;
    color: white;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables"""
    
    if "rag_system" not in st.session_state:
        st.session_state.rag_system = None

    if "initialized" not in st.session_state:
        st.session_state.initialized = False

    if "history" not in st.session_state:
        st.session_state.history = []


@st.cache_resource
def initialize_rag():
    """Initialize RAG system (runs once)"""

    try:
        llm = Config.get_llm()

        doc_processor = DocumentProcessor(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )

        vector_store = VectorStore()

        urls = Config.DEFAULT_URLS

        # Load documents
        documents = doc_processor.process_urls(urls)

        # Create embeddings
        vector_store.create_vectorstore(documents)

        # Build graph
        graph_builder = GraphBuilder(
            retriever=vector_store.get_retriever(),
            llm=llm
        )

        graph_builder.build()

        return graph_builder, len(documents)

    except Exception as e:
        st.error(f"❌ Failed to initialize system: {e}")
        return None, 0


def main():

    init_session_state()

    # Title
    st.title("🔍 Agentic RAG Document Search")
    st.write("Ask questions about the indexed documents.")

    # Initialize system
    if not st.session_state.initialized:

        with st.spinner("⚙️ Initializing system..."):

            rag_system, num_chunks = initialize_rag()

            if rag_system:
                st.session_state.rag_system = rag_system
                st.session_state.initialized = True

                st.success(f"✅ System ready! ({num_chunks} chunks indexed)")

            else:
                st.stop()

    st.divider()

    # Search form
    with st.form("search_form"):

        question = st.text_input(
            "Enter your question",
            placeholder="Example: What is LangGraph?"
        )

        submit = st.form_submit_button("🔍 Search")

    # Run query
    if submit and question.strip():

        with st.spinner("🤖 Thinking..."):

            start = time.time()

            try:
                result = st.session_state.rag_system.run(question)

                answer = result.get("answer", "No answer generated.")
                docs = result.get("retrieved_docs", [])

            except Exception as e:
                st.error(f"Error during search: {e}")
                return

            elapsed = time.time() - start

        # Save history
        st.session_state.history.append(
            {
                "question": question,
                "answer": answer,
                "time": elapsed
            }
        )

        # Show answer
        st.subheader("💡 Answer")
        st.success(answer)

        # Sources
        if docs:
            with st.expander("📄 Source Documents"):

                for i, doc in enumerate(docs, 1):

                    content = doc.page_content[:400]

                    st.text_area(
                        f"Document {i}",
                        content + "...",
                        height=120,
                        disabled=True
                    )

        st.caption(f"⏱ Response time: {elapsed:.2f} seconds")

    # Search history
    if st.session_state.history:

        st.divider()
        st.subheader("📜 Recent Searches")

        for item in reversed(st.session_state.history[-3:]):

            with st.container():
                st.markdown(f"**Q:** {item['question']}")
                st.markdown(f"**A:** {item['answer'][:200]}...")
                st.caption(f"⏱ {item['time']:.2f}s")


if __name__ == "__main__":
    main()