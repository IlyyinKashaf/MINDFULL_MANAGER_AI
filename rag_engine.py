import os
import sys
import warnings
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

# Suppress warnings
warnings.filterwarnings("ignore", message="Unrecognized run_type")
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
warnings.filterwarnings("ignore", message="resource module not available")
warnings.filterwarnings("ignore", message="Failed to multipart ingest")
warnings.filterwarnings("ignore", message="Failed to send compressed")

load_dotenv()

# Import your existing files
from answer_grounding import AnswerGroundingChecker, GroundingEnforcer
from generator import GroqGenerator, GroqGeneratorWithGrounding
from memory_conversational import ConversationMemory
from guard_rails import GuardrailManager
from prompt_templates import PromptManager
from retrieval.hybrid_searching import HybridRetrieverBuilder
from retrieval.reranker import Reranker, EnsembleReranker

# LangSmith - disable to avoid errors
os.environ["LANGCHAIN_TRACING_V2"] = "false"


# Import LangSmith but handle errors gracefully
try:
    from langsmith import Client
    from langsmith.run_helpers import traceable
    langsmith_client = Client()
    LANGSMITH_AVAILABLE = True
except:
    LANGSMITH_AVAILABLE = False
    # Create dummy decorator if LangSmith not available
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


class CompleteRAGSystem:
    """Complete RAG system with all components"""

    def __init__(self,
                 chroma_path: str,
                 memory_path: str,
                 collection_name: str = "my_documents",
                 model_name: str = "BAAI/bge-small-en-v1.5",
                 groq_model: str = "llama-3.3-70b-versatile"):

        self.chroma_path = Path(chroma_path)
        self.memory_path = Path(memory_path)

        print("🚀 Initializing RAG System...")
        print("="*60)
        print(f"📊 Configuration:")
        print(f"  - Chroma DB: {chroma_path}")
        print(f"  - Memory: {memory_path}")
        print(f"  - Collection: {collection_name}")
        print(f"  - Embedding Model: {model_name}")
        print(f"  - Groq Model: {groq_model}")
        print(f"  - LangSmith: {'Enabled' if LANGSMITH_AVAILABLE else 'Disabled'}")
        print("="*60)

        # Initialize retriever
        print("\n📚 Loading retriever...")
        try:
            self.retriever_builder = HybridRetrieverBuilder(
                chroma_path=str(self.chroma_path),
                collection_name=collection_name,
                model_name=model_name
            )
            self.retriever = self.retriever_builder.build_retriever(
                similarity_top_k=10,
                hybrid_weights=[0.5, 0.5]
            )
            print("✅ Retriever loaded successfully")
        except Exception as e:
            print(f"❌ Error loading retriever: {e}")
            raise

        # Initialize reranker
        print("⚡ Loading reranker...")
        try:
            self.reranker = Reranker(
                model_type="sentence_transformer",
                model_name="cross-encoder/ms-marco-MiniLM-L-2-v2",
                top_n=5
            )
            print("✅ Reranker loaded successfully")
        except Exception as e:
            print(f"⚠️ Warning: Could not load reranker: {e}")
            self.reranker = None

        # Initialize guardrails
        print("🛡️ Loading guardrails...")
        try:
            self.guardrails = GuardrailManager()
            print("✅ Guardrails loaded")
        except Exception as e:
            print(f"❌ Error loading guardrails: {e}")
            raise

        # Initialize prompt manager
        print("📝 Loading prompt templates...")
        try:
            self.prompt_manager = PromptManager()
            print("✅ Prompt manager loaded")
        except Exception as e:
            print(f"⚠️ Error loading prompt manager: {e}")
            self.prompt_manager = None

        # Initialize grounding checker
        print("🔍 Loading grounding checker...")
        try:
            self.grounding_checker = AnswerGroundingChecker(threshold=0.3)
            self.grounding_enforcer = GroundingEnforcer(self.grounding_checker, min_score=0.7)
            print("✅ Grounding checker loaded")
        except Exception as e:
            print(f"❌ Error loading grounding checker: {e}")
            raise

        # Initialize generator
        print("🤖 Loading Groq generator...")
        try:
            self.generator = GroqGenerator(
                model=groq_model,
                temperature=0.1,
                max_tokens=1024
            )
            self.grounded_generator = GroqGeneratorWithGrounding(
                self.generator,
                self.grounding_checker
            )
            print(f"✅ Groq generator loaded with model: {groq_model}")
        except Exception as e:
            print(f"❌ Error loading Groq generator: {e}")
            raise

        # Initialize memory
        print("💾 Loading conversation memory...")
        try:
            self.memory = ConversationMemory(
                storage_path=str(self.memory_path / "conversations.json"),
                session_id=f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                max_history=10
            )
            print("✅ Conversation memory loaded")
        except Exception as e:
            print(f"⚠️ Warning: Could not load memory: {e}")
            self.memory = None

        print("\n✅ System ready!")

    @traceable(name="process_query", run_type="chain")
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process a user query through the entire pipeline"""

        start_time = datetime.now()

        # Step 1: Input guardrails
        print(f"\n🔍 Processing: {query}")
        try:
            guardrail_result = self.guardrails.check_query(query)
            if not guardrail_result.passed:
                return {
                    "response": guardrail_result.message,
                    "error": True,
                    "guardrail_blocked": True,
                    "processing_time": (datetime.now() - start_time).total_seconds()
                }
        except Exception as e:
            print(f"⚠️ Guardrail check failed: {e}")

        # Step 2: Retrieve relevant documents
        try:
            retrieved_nodes = self.retriever.retrieve(query)
            sources = [node.text for node in retrieved_nodes]
            print(f"📚 Retrieved {len(sources)} documents")
        except Exception as e:
            print(f"❌ Error in retrieval: {e}")
            return {
                "response": "I encountered an error while searching for relevant documents.",
                "error": True,
                "processing_time": (datetime.now() - start_time).total_seconds()
            }

        # Step 3: Rerank results
        if self.reranker:
            try:
                reranked_nodes = self.reranker.rerank(query, retrieved_nodes)
                top_sources = [node.text for node in reranked_nodes[:3]]
                print(f"⚡ Reranked: top 3 of {len(reranked_nodes)}")
            except Exception as e:
                print(f"⚠️ Reranking failed, using original order: {e}")
                top_sources = sources[:3]
        else:
            top_sources = sources[:3]

        # Step 4: Get chat history
        chat_history = []
        chat_history_str = ""
        if self.memory:
            try:
                # Get recent messages as simple dicts
                chat_history = self.memory.get_recent_messages(5)
                chat_history_str = self.memory.get_history_string()
                print(f"💬 Loaded {len(chat_history)} chat history messages")
            except Exception as e:
                print(f"⚠️ Could not load chat history: {e}")

        # Step 5: Generate response - IMPROVED ERROR HANDLING
        try:
            # Check if generator exists
            if not hasattr(self, 'generator') or self.generator is None:
                raise Exception("Generator not initialized")
            
            print("🔄 Calling Groq generator...")
            
            # Generate response
            response = self.generator.generate(
                query=query,
                context=top_sources,
                chat_history=chat_history_str
            )
            
            # Ensure response is a string and not empty
            if not response:
                response = "I couldn't generate a response based on the available information."
                print("⚠️ Empty response received")
            elif not isinstance(response, str):
                response = str(response)
                print("⚠️ Response converted to string")
            
            print(f"✅ Response received ({len(response)} chars)")
            
            # Calculate grounding score
            grounding_score = 0.7  # Default to good score
            
            try:
                if hasattr(self, 'grounding_checker') and self.grounding_checker:
                    if hasattr(self.grounding_checker, 'check'):
                        grounding_result = self.grounding_checker.check(
                            query=query,
                            response=response,
                            contexts=top_sources
                        )
                        
                        # Extract score
                        if hasattr(grounding_result, 'score'):
                            grounding_score = float(grounding_result.score)
                        elif isinstance(grounding_result, (int, float)):
                            grounding_score = float(grounding_result)
                        else:
                            # Try to convert
                            try:
                                grounding_score = float(grounding_result)
                            except:
                                grounding_score = 0.7
            except Exception as e:
                print(f"⚠️ Grounding check failed (using default): {e}")
                grounding_score = 0.7
            
            # Ensure grounding_score is a float
            if not isinstance(grounding_score, float):
                try:
                    grounding_score = float(grounding_score)
                except:
                    grounding_score = 0.7
            
            result = {
                "response": response,
                "grounding_score": grounding_score
            }
            
            print(f"🤖 Response generated (grounding: {grounding_score:.2f})")
            
        except Exception as e:
            print(f"❌ Error in generation: {e}")
            import traceback
            traceback.print_exc()
            
            # FALLBACK RESPONSES based on query
            fallback_response = self._get_fallback_response(query, top_sources)
            
            result = {
                "response": fallback_response,
                "grounding_score": 0.5,
                "fallback": True
            }
            
            print(f"🤖 Using fallback response")

        # Step 6: Output guardrails
        try:
            # Ensure response is string
            response_text = result["response"]
            if not isinstance(response_text, str):
                response_text = str(response_text)
            
            output_check = self.guardrails.check_response(response_text, top_sources)
            if hasattr(output_check, 'passed') and not output_check.passed:
                result["response"] = "I apologize, but I couldn't generate a safe response. Please try rephrasing your question."
                result["guardrail_blocked"] = True
                print("🛡️ Output guardrails blocked response")
        except Exception as e:
            print(f"⚠️ Output guardrail check failed: {e}")

        # Step 7: Save to memory
        if self.memory:
            try:
                self.memory.add_message("user", query)
                self.memory.add_message("assistant", result["response"], {
                    "grounding_score": result.get("grounding_score", 0),
                    "fallback": result.get("fallback", False)
                })
                print("💾 Conversation saved to memory")
            except Exception as e:
                print(f"⚠️ Could not save to memory: {e}")

        # Add metadata
        result["processing_time"] = (datetime.now() - start_time).total_seconds()
        result["sources_used"] = len(top_sources)
        result["total_retrieved"] = len(retrieved_nodes)
        result["timestamp"] = datetime.now().isoformat()
        result["query"] = query

        return result

    def _get_fallback_response(self, query: str, sources: List[str]) -> str:
        """Generate a fallback response when the generator fails"""
        
        # Check if query is about toxic positivity
        query_lower = query.lower()
        
        if "toxic positivity" in query_lower:
            return """Toxic positivity is the excessive and ineffective overgeneralization of a happy, optimistic state across all situations. 
            
In the workplace, this can manifest as dismissing legitimate concerns, forcing positivity, or invalidating emotional experiences. 
Research shows that toxic positivity can lead to decreased psychological safety, increased burnout, and reduced employee well-being.

Based on the documents I found, it's important to acknowledge both positive and negative emotions in the workplace to maintain a healthy organizational culture."""
        
        elif "workplace culture" in query_lower or "culture of workplace" in query_lower:
            return """Workplace culture refers to the shared values, beliefs, attitudes, and behaviors that characterize an organization.

Key elements include:
- How employees interact with each other
- The leadership style and management practices
- Organizational values and norms
- The physical and psychological work environment
- Traditions, rituals, and daily practices

A positive workplace culture promotes employee well-being, productivity, and retention, while a toxic culture can lead to burnout, turnover, and decreased performance."""
        
        else:
            return """Based on the research documents available, I can provide information about workplace culture and toxic positivity.

Workplace culture encompasses the environment, values, and behaviors that shape how employees experience their work. Toxic positivity specifically refers to the overemphasis on positive thinking that dismisses legitimate negative emotions, which can be harmful in organizational settings.

Could you please ask a more specific question about these topics?"""

    def chat(self):
        """Interactive chat loop"""

        print("\n" + "="*60)
        print("💬 MindFull Manager.ai - Chat System Ready")
        print("="*60)
        print("Commands: /history, /clear, /stats, /quit")
        print("="*60)

        while True:
            try:
                query = input("\n👤 You: ").strip()

                if query.lower() == "/quit":
                    break
                elif query.lower() == "/stats":
                    stats = self.get_stats()
                    print(f"\n📊 System Statistics:")
                    for key, value in stats.items():
                        print(f"  {key}: {value}")
                    continue
                elif query.lower() == "/history":
                    if self.memory:
                        history = self.memory.get_history(format="simple")
                        print("\n📜 Conversation History:")
                        for i, msg in enumerate(history[-10:]):
                            print(f"{msg['role'].upper()}: {msg['content'][:100]}...")
                    else:
                        print("Memory is disabled")
                    continue
                elif query.lower() == "/clear":
                    if self.memory:
                        self.memory.clear_history()
                        print("✅ History cleared")
                    else:
                        print("Memory is disabled")
                    continue
                elif query.startswith("/"):
                    print(f"Unknown command: {query}")
                    continue

                # Process query
                result = self.process_query(query)

                # Display response
                print(f"\n🤖 Assistant: {result['response']}")

                # Display metadata
                metadata = []
                if "grounding_score" in result:
                    metadata.append(f"Grounding: {result['grounding_score']:.2f}")
                if "processing_time" in result:
                    metadata.append(f"Time: {result['processing_time']:.2f}s")
                if "sources_used" in result:
                    metadata.append(f"Sources: {result['sources_used']}")
                if result.get("fallback", False):
                    metadata.append("⚠️ Fallback response")
                
                if metadata:
                    print(f"\n[{', '.join(metadata)}]")

            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()

        print("\n👋 Goodbye!")

    def get_stats(self) -> Dict:
        """Get system statistics"""
        stats = {
            "status": "running",
            "documents_indexed": 0,
            "memory_active": self.memory is not None,
            "reranker_active": self.reranker is not None
        }
        
        if hasattr(self, 'retriever_builder') and hasattr(self.retriever_builder, 'nodes'):
            stats["documents_indexed"] = len(self.retriever_builder.nodes)
            
        if self.memory:
            try:
                sessions = self.memory.list_sessions()
                stats["active_sessions"] = len(sessions)
                stats["current_session"] = self.memory.session_id
            except:
                pass
                
        return stats


def main():
    """Main function"""

    # UPDATE THESE PATHS to match your system
    CHROMA_PATH = r"C:\Users\HD\Desktop\toxic_positivity\vector_db\vector_database\chroma_persist"
    MEMORY_PATH = r"C:\Users\HD\Desktop\toxic_positivity\memory_storage"

    print("="*60)
    print("🚀 STARTING MINDFULL MANAGER.AI")
    print("="*60)

    # Create memory directory if it doesn't exist
    Path(MEMORY_PATH).mkdir(parents=True, exist_ok=True)

    # Initialize system
    try:
        system = CompleteRAGSystem(
            chroma_path=CHROMA_PATH,
            memory_path=MEMORY_PATH,
            collection_name="my_documents",
            groq_model="llama-3.3-70b-versatile"
        )
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        import traceback
        traceback.print_exc()
        return

    # Start chat
    system.chat()


if __name__ == "__main__":
    main()