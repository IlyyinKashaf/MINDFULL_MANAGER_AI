# frontend.py
import streamlit as st
import requests
import json
from datetime import datetime
import time
import pandas as pd
import plotly.express as px
from streamlit_option_menu import option_menu
import os

# ============================================
# Configuration
# ============================================

API_URL = "http://localhost:8000"  # Your FastAPI backend URL

# Page configuration
st.set_page_config(
    page_title="MindFull Manager.ai - Toxic Positivity RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #4CAF50;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2196F3;
        margin-bottom: 1rem;
    }
    .response-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 10px 0;
    }
    .metadata-box {
        background-color: #e3f2fd;
        padding: 10px;
        border-radius: 5px;
        font-size: 0.9rem;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 10px;
        border-radius: 5px;
        border-left: 5px solid #ffc107;
    }
    .success-box {
        background-color: #d4edda;
        padding: 10px;
        border-radius: 5px;
        border-left: 5px solid #28a745;
    }
    .stButton button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .stTextInput input {
        font-size: 1.1rem;
    }
    .mindfull-title {
        background: linear-gradient(90deg, #4CAF50, #2196F3);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
    }
    .tagline {
        text-align: center;
        color: #666;
        font-style: italic;
        margin-bottom: 2rem;
    }
    /* Fix for chat input */
    .stChatInput {
        position: fixed;
        bottom: 20px;
        width: 70%;
        z-index: 100;
    }
    .main-content {
        margin-bottom: 100px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# Session State Initialization
# ============================================

if "session_id" not in st.session_state:
    st.session_state.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "api_healthy" not in st.session_state:
    st.session_state.api_healthy = False
if "page" not in st.session_state:
    st.session_state.page = "Chat"

# ============================================
# API Helper Functions
# ============================================

def check_api_health():
    """Check if API is running"""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

def send_query(query, session_id=None, stream=False):
    """Send query to API"""
    try:
        payload = {
            "query": query,
            "session_id": session_id or st.session_state.session_id,
            "top_k": 5,
            "stream": stream
        }
        
        response = requests.post(
            f"{API_URL}/query",
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code}")
            return None
    except Exception as e:
        st.error(f"Connection Error: {str(e)}")
        return None

def create_session(session_id=None):
    """Create new session"""
    try:
        payload = {"session_id": session_id} if session_id else {}
        response = requests.post(f"{API_URL}/session/create", json=payload)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

def get_sessions():
    """Get all sessions"""
    try:
        response = requests.get(f"{API_URL}/sessions")
        if response.status_code == 200:
            return response.json()
        return []
    except:
        return []

def get_stats():
    """Get system statistics"""
    try:
        response = requests.get(f"{API_URL}/stats")
        if response.status_code == 200:
            return response.json()
        return {}
    except:
        return {}

def submit_feedback(session_id, query, response, rating, feedback_text=""):
    """Submit user feedback"""
    try:
        payload = {
            "session_id": session_id,
            "query": query,
            "response": response,
            "rating": rating,
            "feedback_text": feedback_text
        }
        response = requests.post(f"{API_URL}/feedback", json=payload)
        return response.status_code == 200
    except:
        return False

# ============================================
# Sidebar
# ============================================

with st.sidebar:
    st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🧠 MindFull Manager.ai</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 0.9rem;'>Toxic Positivity Research Assistant</p>", unsafe_allow_html=True)
    st.divider()
    
    # API Health Status
    health_data = check_api_health()
    if health_data:
        st.session_state.api_healthy = True
        st.success(f"✅ Connected - {health_data.get('documents_indexed', 0)} docs")
    else:
        st.session_state.api_healthy = False
        st.error("❌ Backend Not Connected")
        st.info(f"Start backend: `python backend.py`")
    
    st.divider()
    
    # Navigation
    st.subheader("📌 Navigation")
    
    # Simple radio buttons instead of option_menu for reliability
    page = st.radio(
        "Go to",
        options=["💬 Chat", "📜 History", "📊 Analytics", "⚙️ Settings"],
        index=0,
        label_visibility="collapsed"
    )
    
    # Map to page names
    if page == "💬 Chat":
        st.session_state.page = "Chat"
    elif page == "📜 History":
        st.session_state.page = "History"
    elif page == "📊 Analytics":
        st.session_state.page = "Analytics"
    elif page == "⚙️ Settings":
        st.session_state.page = "Settings"
    
    st.divider()
    
    # Session Management
    st.subheader("💬 Session")
    
    # Display current session
    st.info(f"ID: `{st.session_state.session_id[:8]}...`")
    
    # Session actions
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🆕 New", use_container_width=True):
            new_session = create_session()
            if new_session:
                st.session_state.session_id = new_session["session_id"]
                st.session_state.messages = []
                st.rerun()
    
    with col2:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()
    
    # Session selector
    sessions = get_sessions()
    if sessions and len(sessions) > 0:
        selected_session = st.selectbox(
            "Switch Session",
            options=sessions,
            index=0
        )
        if selected_session != st.session_state.session_id and selected_session:
            st.session_state.session_id = selected_session
            st.session_state.messages = []
            st.rerun()
    
    st.divider()
    
    # System Info
    stats = get_stats()
    if stats:
        st.metric("Documents", stats.get("documents_indexed", 0))
    
    # Footer
    st.divider()
    st.caption("© 2026 MindFull Manager.ai")

# ============================================
# Main Content Area
# ============================================

# Chat Page
if st.session_state.page == "Chat":
    # Header
    st.markdown("<h1 class='mindfull-title'>🧠 MindFull Manager.ai</h1>", unsafe_allow_html=True)
    st.markdown("<p class='tagline'>Understanding Toxic Positivity in the Workplace Through Research</p>", unsafe_allow_html=True)
    
    # Check API connection
    if not st.session_state.api_healthy:
        st.warning("⚠️ Backend API is not connected. Please start the FastAPI server.")
        
        with st.expander("🔧 How to start the backend"):
            st.code("""
# Open a new terminal and run:
cd C:\\Users\\HD\\Desktop\\toxic_positivity
.venv\\Scripts\\activate
python backend.py
            """)
    else:
        # Display welcome message if no messages
        if len(st.session_state.messages) == 0:
            st.info("👋 Ask me anything about toxic positivity in the workplace!")
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "metadata" in message:
                    with st.expander("📊 Details"):
                        st.json(message["metadata"])
        
        # Chat input - this should always be visible
        prompt = st.chat_input("Ask about toxic positivity in the workplace...")
        
        if prompt:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Get response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = send_query(prompt, st.session_state.session_id)
                    
                    if result:
                        response_text = result.get("response", "No response")
                        grounding_score = result.get("grounding_score", 0)
                        processing_time = result.get("processing_time", 0)
                        
                        # Display response
                        st.markdown(response_text)
                        
                        # Display metrics
                        col1, col2 = st.columns(2)
                        with col1:
                            st.caption(f"Grounding: {grounding_score:.2f}")
                        with col2:
                            st.caption(f"Time: {processing_time:.2f}s")
                        
                        # Save to session
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response_text,
                            "metadata": {
                                "grounding_score": grounding_score,
                                "processing_time": processing_time
                            }
                        })
                    else:
                        st.error("Failed to get response")
                        
                        # Add error message to chat
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": "I'm having trouble connecting to the backend. Please make sure it's running.",
                            "metadata": {"error": True}
                        })
            
            # Rerun to update chat
            st.rerun()

# History Page
elif st.session_state.page == "History":
    st.markdown("<h1 class='sub-header'>📜 Conversation History</h1>", unsafe_allow_html=True)
    
    if st.session_state.messages:
        # Create history display
        for i, msg in enumerate(st.session_state.messages):
            role_icon = "👤" if msg["role"] == "user" else "🤖"
            st.markdown(f"**{role_icon} {msg['role'].title()}:** {msg['content']}")
            if i < len(st.session_state.messages) - 1:
                st.divider()
        
        # Export options
        if st.button("📥 Export as JSON"):
            export_data = {
                "session_id": st.session_state.session_id,
                "timestamp": datetime.now().isoformat(),
                "messages": st.session_state.messages
            }
            st.download_button(
                "Download",
                data=json.dumps(export_data, indent=2),
                file_name=f"mindfull_{st.session_state.session_id}.json",
                mime="application/json"
            )
    else:
        st.info("No conversation history yet. Start chatting!")

# Analytics Page
elif st.session_state.page == "Analytics":
    st.markdown("<h1 class='sub-header'>📊 Analytics</h1>", unsafe_allow_html=True)
    
    stats = get_stats()
    
    if stats:
        # Display metrics
        st.metric("Documents Indexed", stats.get("documents_indexed", 0))
        
        # Sample chart
        if st.session_state.messages:
            msg_count = len([m for m in st.session_state.messages if m["role"] == "user"])
            st.metric("Messages in this session", msg_count)
    else:
        st.info("Connect to backend to see analytics")

# Settings Page
elif st.session_state.page == "Settings":
    st.markdown("<h1 class='sub-header'>⚙️ Settings</h1>", unsafe_allow_html=True)
    
    with st.expander("🔌 API Configuration", expanded=True):
        api_url = st.text_input("Backend URL", value=API_URL)
        if st.button("Test Connection"):
            try:
                test = requests.get(f"{api_url}/health", timeout=3)
                if test.status_code == 200:
                    st.success("✅ Connected!")
                else:
                    st.error("❌ Connection failed")
            except:
                st.error("❌ Cannot reach backend")
    
    with st.expander("ℹ️ About"):
        st.markdown("""
        **MindFull Manager.ai** v1.0.0
        
        A research assistant for understanding toxic positivity in the workplace.
        
        - Documents: 4,794 research papers
        - Model: Llama-3.3-70b
        - Embeddings: BAAI/bge-small-en-v1.5
        """)

# ============================================
# Run
# ============================================
if __name__ == "__main__":
    # The app is already running
    pass