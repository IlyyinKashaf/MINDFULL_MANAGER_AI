# backend.py
import os
import sys
import warnings
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
import uvicorn
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import json
import asyncio
from dotenv import load_dotenv

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ["LANGCHAIN_TRACING_V2"] = "false"

load_dotenv()

# Import your RAG system
from rag_engine import CompleteRAGSystem

# ============================================
# Pydantic Models
# ============================================

class QueryRequest(BaseModel):
    """Query request model"""
    query: str = Field(..., description="User query", min_length=1, max_length=1000)
    session_id: Optional[str] = Field(None, description="Session ID for conversation memory")
    top_k: Optional[int] = Field(5, description="Number of sources to retrieve", ge=1, le=20)
    stream: Optional[bool] = Field(False, description="Stream response token by token")

class QueryResponse(BaseModel):
    """Query response model"""
    response: str
    grounding_score: float
    processing_time: float
    sources_used: int
    total_retrieved: int
    timestamp: str
    session_id: Optional[str] = None
    error: Optional[bool] = False
    error_message: Optional[str] = None

class SessionCreate(BaseModel):
    """Create new session"""
    session_id: Optional[str] = None

class SessionResponse(BaseModel):
    """Session response model"""
    session_id: str
    message_count: int
    created_at: str
    last_active: str

class FeedbackRequest(BaseModel):
    """User feedback on response"""
    session_id: str
    query: str
    response: str
    rating: int = Field(..., ge=1, le=5)
    feedback_text: Optional[str] = None

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str = "1.0.0"
    components: Dict[str, str]
    documents_indexed: int
    timestamp: str

# ============================================
# Global RAG System Instance
# ============================================

# Configuration - UPDATE THESE PATHS
CHROMA_PATH = r"C:\Users\HD\Desktop\toxic_positivity\vector_db\vector_database\chroma_persist"
MEMORY_PATH = r"C:\Users\HD\Desktop\toxic_positivity\memory_storage"

# Global variable to hold RAG system
rag_system = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan manager for startup and shutdown events"""
    global rag_system
    
    # Startup
    print("🚀 Starting FastAPI server...")
    print("="*60)
    
    try:
        # Initialize RAG system
        rag_system = CompleteRAGSystem(
            chroma_path=CHROMA_PATH,
            memory_path=MEMORY_PATH,
            collection_name="my_documents",
            groq_model="llama-3.3-70b-versatile"
        )
        print("✅ RAG System initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize RAG system: {e}")
        rag_system = None
    
    yield
    
    # Shutdown
    print("👋 Shutting down FastAPI server...")
    if rag_system and hasattr(rag_system, 'memory') and rag_system.memory:
        try:
            if hasattr(rag_system.memory, 'save'):
                rag_system.memory.save()
            print("✅ Memory saved")
        except:
            pass

# Initialize FastAPI
app = FastAPI(
    title="Toxic Positivity RAG API",
    description="RAG system for analyzing toxic positivity in workplace research",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# Dependency
# ============================================

def get_rag_system():
    """Dependency to get RAG system instance"""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    return rag_system

# ============================================
# API Endpoints
# ============================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "Toxic Positivity RAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    global rag_system
    
    components = {
        "rag_system": "uninitialized",
        "retriever": "unavailable",
        "reranker": "unavailable",
        "generator": "unavailable",
        "memory": "unavailable"
    }
    
    doc_count = 0
    
    if rag_system:
        components["rag_system"] = "initialized"
        
        if hasattr(rag_system, 'retriever') and rag_system.retriever:
            components["retriever"] = "available"
            
        if hasattr(rag_system, 'reranker') and rag_system.reranker:
            components["reranker"] = "available"
            
        if hasattr(rag_system, 'generator') and rag_system.generator:
            components["generator"] = "available"
            
        if hasattr(rag_system, 'memory') and rag_system.memory:
            components["memory"] = "available"
            
        if hasattr(rag_system, 'retriever_builder') and hasattr(rag_system.retriever_builder, 'nodes'):
            doc_count = len(rag_system.retriever_builder.nodes)
    
    return HealthResponse(
        status="healthy" if rag_system else "degraded",
        components=components,
        documents_indexed=doc_count,
        timestamp=datetime.now().isoformat()
    )

@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_endpoint(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    rag: CompleteRAGSystem = Depends(get_rag_system)
):
    """Process a query through the RAG system"""
    
    try:
        # Set session if provided
        if request.session_id and hasattr(rag, 'memory') and rag.memory:
            if hasattr(rag.memory, 'switch_session'):
                rag.memory.switch_session(request.session_id)
        
        # Process query
        result = rag.process_query(request.query)
        
        # Build response
        response = QueryResponse(
            response=result.get("response", "No response generated"),
            grounding_score=result.get("grounding_score", 0.0),
            processing_time=result.get("processing_time", 0.0),
            sources_used=result.get("sources_used", 0),
            total_retrieved=result.get("total_retrieved", 0),
            timestamp=result.get("timestamp", datetime.now().isoformat()),
            session_id=request.session_id,
            error=result.get("error", False),
            error_message=result.get("error_message", None)
        )
        
        # Add feedback collection task
        background_tasks.add_task(log_query, request, response)
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query/stream", tags=["Query"])
async def query_stream_endpoint(
    request: QueryRequest,
    rag: CompleteRAGSystem = Depends(get_rag_system)
):
    """Stream a query response token by token"""
    
    if not request.stream:
        raise HTTPException(status_code=400, detail="Stream must be enabled")
    
    async def generate_stream():
        try:
            # Process query
            result = rag.process_query(request.query)
            response_text = result.get("response", "")
            
            # Stream tokens
            words = response_text.split()
            for i, word in enumerate(words):
                yield json.dumps({
                    "token": word + (" " if i < len(words)-1 else ""),
                    "finished": False
                }) + "\n"
                await asyncio.sleep(0.05)  # Simulate streaming
            
            # Send metadata
            yield json.dumps({
                "finished": True,
                "metadata": {
                    "grounding_score": result.get("grounding_score", 0.0),
                    "processing_time": result.get("processing_time", 0.0),
                    "sources_used": result.get("sources_used", 0)
                }
            }) + "\n"
            
        except Exception as e:
            yield json.dumps({"error": str(e), "finished": True}) + "\n"
    
    return StreamingResponse(generate_stream(), media_type="application/x-ndjson")

@app.post("/session/create", response_model=SessionResponse, tags=["Sessions"])
async def create_session(
    request: SessionCreate,
    rag: CompleteRAGSystem = Depends(get_rag_system)
):
    """Create a new conversation session"""
    
    if not rag.memory:
        raise HTTPException(status_code=503, detail="Memory system not available")
    
    try:
        session_id = request.session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        if hasattr(rag.memory, 'create_session'):
            rag.memory.create_session(session_id)
        elif hasattr(rag.memory, 'switch_session'):
            rag.memory.switch_session(session_id)
        
        return SessionResponse(
            session_id=session_id,
            message_count=0,
            created_at=datetime.now().isoformat(),
            last_active=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/session/{session_id}", response_model=SessionResponse, tags=["Sessions"])
async def get_session_info(
    session_id: str,
    rag: CompleteRAGSystem = Depends(get_rag_system)
):
    """Get information about a session"""
    
    if not rag.memory:
        raise HTTPException(status_code=503, detail="Memory system not available")
    
    try:
        # Switch to session to get info
        if hasattr(rag.memory, 'switch_session'):
            rag.memory.switch_session(session_id)
        
        # Get message count
        message_count = 0
        if hasattr(rag.memory, 'get_history'):
            history = rag.memory.get_history()
            message_count = len(history) if history else 0
        elif hasattr(rag.memory, 'get_message_count'):
            message_count = rag.memory.get_message_count()
        
        return SessionResponse(
            session_id=session_id,
            message_count=message_count,
            created_at=datetime.now().isoformat(),  # You might want to store this
            last_active=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions", response_model=List[str], tags=["Sessions"])
async def list_sessions(
    rag: CompleteRAGSystem = Depends(get_rag_system)
):
    """List all available sessions"""
    
    if not rag.memory:
        raise HTTPException(status_code=503, detail="Memory system not available")
    
    try:
        if hasattr(rag.memory, 'list_sessions'):
            return rag.memory.list_sessions()
        else:
            return ["default"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/session/{session_id}", tags=["Sessions"])
async def delete_session(
    session_id: str,
    rag: CompleteRAGSystem = Depends(get_rag_system)
):
    """Delete a session"""
    
    if not rag.memory:
        raise HTTPException(status_code=503, detail="Memory system not available")
    
    try:
        if hasattr(rag.memory, 'delete_session'):
            rag.memory.delete_session(session_id)
            return {"message": f"Session {session_id} deleted"}
        else:
            raise HTTPException(status_code=400, detail="Delete session not supported")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feedback", tags=["Feedback"])
async def submit_feedback(
    feedback: FeedbackRequest,
    background_tasks: BackgroundTasks
):
    """Submit user feedback on responses"""
    
    # Save feedback to file
    background_tasks.add_task(save_feedback, feedback)
    
    return {"message": "Feedback received", "status": "success"}

@app.get("/stats", tags=["Statistics"])
async def get_stats(
    rag: CompleteRAGSystem = Depends(get_rag_system)
):
    """Get system statistics"""
    
    stats = {
        "documents_indexed": 0,
        "total_queries": 0,
        "average_grounding_score": 0,
        "active_sessions": 0
    }
    
    if rag:
        if hasattr(rag, 'retriever_builder') and hasattr(rag.retriever_builder, 'nodes'):
            stats["documents_indexed"] = len(rag.retriever_builder.nodes)
        
        if rag.memory:
            if hasattr(rag.memory, 'list_sessions'):
                stats["active_sessions"] = len(rag.memory.list_sessions())
    
    return stats

# ============================================
# Helper Functions
# ============================================

async def log_query(request: QueryRequest, response: QueryResponse):
    """Log queries for analytics"""
    try:
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": request.query,
            "session_id": request.session_id,
            "grounding_score": response.grounding_score,
            "processing_time": response.processing_time,
            "sources_used": response.sources_used
        }
        
        # Append to log file
        log_file = Path("query_log.jsonl")
        with open(log_file, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
            
    except:
        pass  # Silently fail for logging

async def save_feedback(feedback: FeedbackRequest):
    """Save user feedback"""
    try:
        feedback_entry = {
            "timestamp": datetime.now().isoformat(),
            **feedback.dict()
        }
        
        # Append to feedback file
        feedback_file = Path("feedback.jsonl")
        with open(feedback_file, "a") as f:
            f.write(json.dumps(feedback_entry) + "\n")
            
    except:
        pass  # Silently fail for feedback

# ============================================
# Run the application
# ============================================

if __name__ == "__main__":
    uvicorn.run(
        "backend:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )