import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()
# LlamaIndex imports
from llama_index.llms.groq import Groq
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core import PromptTemplate
from llama_index.core.response_synthesizers import TreeSummarize
from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler
from llama_index.core import Settings

# LangSmith
from langsmith import Client
from langsmith.run_helpers import traceable

# Initialize LangSmith
langsmith_client = Client()

class GroqGenerator:
    """Generate responses using Groq LLM with latest models"""
    
    # Updated model registry with latest supported models
    AVAILABLE_MODELS = {
        # Latest models (as of 2025)
        "llama-3.3-70b": "llama-3.3-70b-versatile",      # Best quality
        "llama-3.1-8b": "llama-3.1-8b-instant",          # Fastest
        "mixtral": "mixtral-8x7b-32768",                  # Good balance
        "gemma2": "gemma2-9b-it",                         # Good for instructions
        "llama3-70b": "llama3-70b-8192",                  # Legacy
        "llama3-8b": "llama3-8b-8192"                     # Legacy
    }

    def __init__(self,
                 model: str = "llama-3.3-70b-versatile",  # Updated default
                 temperature: float = 0.1,
                 max_tokens: int = 1024,
                 streaming: bool = False,
                 timeout: int = 60):
        """
        Initialize Groq generator

        Args:
            model: Groq model name (use AVAILABLE_MODELS keys or full name)
            temperature: Controls randomness (0-1)
            max_tokens: Maximum tokens in response
            streaming: Whether to stream responses
            timeout: Request timeout in seconds
        """
        self.model = self._resolve_model_name(model)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.streaming = streaming
        self.timeout = timeout
        
        print(f"🚀 Initializing Groq generator with model: {self.model}")

        # Initialize Groq LLM with error handling
        try:
            self.llm = Groq(
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout
                # API key automatically picked up from environment
            )
            print("✅ Groq LLM initialized successfully")
        except Exception as e:
            print(f"❌ Error initializing Groq: {e}")
            raise

        # Set as default LLM
        Settings.llm = self.llm

        # Initialize response synthesizer
        self.synthesizer = TreeSummarize(
            llm=self.llm,
            streaming=streaming
        )

        # Track usage stats
        self.stats = {
            "total_requests": 0,
            "total_tokens": 0,
            "errors": 0
        }
    
    def _resolve_model_name(self, model: str) -> str:
        """Resolve model name to full Groq model name"""
        return self.AVAILABLE_MODELS.get(model, model)

    @traceable(name="generate_response", run_type="llm")
    def generate(self,
                 query: str,
                 context: List[str],
                 chat_history: Optional[List[Dict]] = None) -> str:
        """Generate response based on context"""
        self.stats["total_requests"] += 1

        # Prepare messages
        messages = self._prepare_messages(query, context, chat_history)

        try:
            # Generate response
            response = self.llm.chat(messages)
            
            # Track tokens if available
            if hasattr(response, 'additional_kwargs') and 'usage' in response.additional_kwargs:
                self.stats["total_tokens"] += response.additional_kwargs['usage'].get('total_tokens', 0)
            
            return response.message.content
        except Exception as e:
            self.stats["errors"] += 1
            print(f"❌ Error generating response: {e}")
            return "I encountered an error while generating a response. Please try again."

    @traceable(name="generate_stream", run_type="llm")
    def generate_stream(self, query: str, context: List[str], chat_history: Optional[List[Dict]] = None):
        """Stream generated response"""
        self.stats["total_requests"] += 1

        messages = self._prepare_messages(query, context, chat_history)

        try:
            # Stream response
            response = self.llm.stream_chat(messages)
            for chunk in response:
                yield chunk.delta
        except Exception as e:
            self.stats["errors"] += 1
            print(f"❌ Error streaming response: {e}")
            yield "I encountered an error while generating a response. Please try again."

    def _prepare_messages(self, query: str, context: List[str], chat_history: Optional[List[Dict]]) -> List[ChatMessage]:
        """Prepare chat messages"""

        messages = []

        # System message with grounding instruction
        system_msg = ChatMessage(
            role=MessageRole.SYSTEM,
            content="""You are a helpful assistant that answers questions based strictly on the provided context. 
            
Guidelines:
1. ONLY use information from the provided context documents
2. If the answer cannot be found in the context, say: "I cannot find this information in the provided documents."
3. Do not make up or infer information not explicitly stated
4. Be concise but thorough
5. Cite specific parts of the context when relevant"""
        )
        messages.append(system_msg)

        # Add chat history if provided
        if chat_history:
            for msg in chat_history:
                role = MessageRole.USER if msg["role"] == "user" else MessageRole.ASSISTANT
                messages.append(ChatMessage(role=role, content=msg["content"]))

        # Format context
        context_str = "\n\n".join([f"Document {i+1}: {c}" for i, c in enumerate(context)])

        # User message with context
        user_msg = ChatMessage(
            role=MessageRole.USER,
            content=f"Context:\n{context_str}\n\nQuestion: {query}"
        )
        messages.append(user_msg)

        return messages

    @traceable(name="summarize", run_type="llm")
    def summarize(self, text: str, max_length: int = 200) -> str:
        """Summarize text"""
        self.stats["total_requests"] += 1

        prompt = f"Summarize the following text in {max_length} words or less:\n\n{text}"

        try:
            response = self.llm.complete(prompt)
            return response.text
        except Exception as e:
            self.stats["errors"] += 1
            print(f"❌ Error summarizing: {e}")
            return "Error generating summary."

    @traceable(name="rewrite_query", run_type="llm")
    def rewrite_query(self, query: str) -> str:
        """Rewrite query for better retrieval"""
        self.stats["total_requests"] += 1

        prompt = f"Rewrite this query to be more specific and searchable: {query}"

        try:
            response = self.llm.complete(prompt)
            return response.text.strip()
        except Exception as e:
            self.stats["errors"] += 1
            print(f"❌ Error rewriting query: {e}")
            return query  # Return original query as fallback

    def get_stats(self) -> Dict:
        """Get usage statistics"""
        return self.stats

    def reset_stats(self):
        """Reset usage statistics"""
        self.stats = {
            "total_requests": 0,
            "total_tokens": 0,
            "errors": 0
        }

class GroqGeneratorWithGrounding:
    """Groq generator with answer grounding"""

    def __init__(self,
                 generator: GroqGenerator,
                 grounding_checker):
        self.generator = generator
        self.grounding_checker = grounding_checker

    @traceable(name="generate_grounded", run_type="chain")
    def generate(self, query: str, context: List[str], chat_history: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """Generate grounded response"""

        # Generate response
        response = self.generator.generate(query, context, chat_history)

        # Check grounding
        grounding_score = self.grounding_checker.check(response, context, query)

        # Add grounding metadata
        result = {
            "response": response,
            "grounding_score": grounding_score.overall_score,
            "factual_accuracy": grounding_score.factual_accuracy,
            "source_coverage": grounding_score.source_coverage,
            "hallucination_risk": grounding_score.hallucination_risk,
            "model": self.generator.model,
            "temperature": self.generator.temperature,
            "timestamp": datetime.now().isoformat()
        }

        # If grounding is low, add warning
        if grounding_score.overall_score < 0.5:
            result["warning"] = "This response may not be fully grounded in the provided documents."
            result["unsupported_claims"] = grounding_score.unsupported_claims

        return result

def main():
    """Test Groq generator with updated models"""
    
    print("="*60)
    print("🚀 TESTING GROQ GENERATOR")
    print("="*60)

    # Initialize generator with Llama 3.3 70B (latest)
    generator = GroqGenerator(
        model="llama-3.3-70b-versatile",  # Best quality
        temperature=0.1,
        max_tokens=1024
    )

    # Example context and query
    context = [
        "Workplace culture refers to the shared values, beliefs, and behaviors in an organization.",
        "Employee health and well-being can be significantly impacted by workplace stress and environment.",
        "Companies with strong positive cultures see higher productivity and lower turnover rates."
    ]

    query = "How does workplace culture affect employee health and productivity?"

    # Generate response
    print(f"\n🔍 Query: {query}")
    print("="*50)

    response = generator.generate(query, context)
    print(f"\n📝 Response:\n{response}")

    # Test streaming
    print("\n🔄 Streaming response:")
    for chunk in generator.generate_stream(query, context):
        print(chunk, end="", flush=True)
    print()

    # Test summarization
    text_to_summarize = """
    Workplace culture is a complex phenomenon that encompasses the shared values, beliefs, 
    behaviors, and practices that characterize an organization. It influences how employees 
    interact, make decisions, and approach their work. A positive workplace culture has been 
    linked to numerous benefits including increased job satisfaction, better employee retention, 
    and improved productivity. Conversely, toxic workplace cultures can lead to stress, burnout, 
    and high turnover rates.
    """
    
    print(f"\n📋 Testing Summarization:")
    summary = generator.summarize(text_to_summarize, max_length=50)
    print(f"Summary: {summary}")

    # Test query rewriting
    print(f"\n📝 Testing Query Rewriting:")
    rewritten = generator.rewrite_query("Tell me about workplace culture")
    print(f"Original: Tell me about workplace culture")
    print(f"Rewritten: {rewritten}")

    # Show stats
    print(f"\n📊 Generator Stats:")
    print(json.dumps(generator.get_stats(), indent=2))

    print("\n" + "="*60)
    print("✅ GROQ GENERATOR TEST COMPLETE")
    print("="*60)
    print(f"LangSmith Project: {os.environ['LANGCHAIN_PROJECT']}")
    print(f"Groq Model: {generator.model}")

if __name__ == "__main__":
    main()