import os
from dotenv import load_dotenv
from typing import List, Optional
from llama_index.core import QueryBundle
from llama_index.core.postprocessor import (
    LLMRerank,
    SentenceTransformerRerank,
    FixedRecencyPostprocessor,
    MetadataReplacementPostProcessor
)
from llama_index.core.schema import NodeWithScore
from llama_index.llms.groq import Groq
from langsmith.run_helpers import traceable
from llama_index.core.schema import TextNode, NodeWithScore
load_dotenv()
class Reranker:
    """Multi-model reranker with Llama-3.3-70b support"""

    # Available Groq models - UPDATED with currently supported models
    GROQ_MODELS = {
        "llama-3.3-70b": "llama-3.3-70b-versatile",  # Latest Llama 3.3
        "llama-3.1-8b": "llama-3.1-8b-instant",
        "mixtral": "mixtral-8x7b-32768",
        "gemma2": "gemma2-9b-it",
        "llama3-70b": "llama3-70b-8192",
        "llama3-8b": "llama3-8b-8192",
        "llama2-70b": "llama2-70b-4096"
    }

    def __init__(
        self,
        model_type: str = "sentence_transformer",
        model_name: Optional[str] = None,
        top_n: int = 5,
        llm: Optional[Groq] = None,
        groq_model: str = "llama-3.3-70b-versatile",  
        api_key: Optional[str] = None
    ):
        """
        Initialize reranker

        Args:
            model_type: "sentence_transformer", "llm"
            model_name: Specific model name
            top_n: Number of results to return after reranking
            llm: Groq LLM for LLM-based reranking
            groq_model: Groq model to use (default: llama-3.3-70b-versatile)
            api_key: Groq API key (optional, uses env var if not provided)
        """
        self.model_type = model_type
        self.top_n = top_n
        self.groq_model = groq_model
        
        # Set API key if provided
        if api_key:
            groq_api_key = os.environ.get("GROQ_API_KEY")
            
        self.reranker = self._create_reranker(model_name, llm)
        print(f"Initialized {model_type} reranker with top_n={top_n}")

    def _create_reranker(self, model_name: Optional[str], llm: Optional[Groq]):
        """Create reranker based on type"""

        if self.model_type == "sentence_transformer":
            return SentenceTransformerRerank(
                model=model_name or "cross-encoder/ms-marco-MiniLM-L-2-v2",
                top_n=self.top_n
            )

        elif self.model_type == "llm":
            try:
                if not llm:
                    print(f"  Initializing Groq with model: {self.groq_model}")
                    llm = Groq(
                        model=self.groq_model,
                        temperature=0.0,
                        max_tokens=100
                    )
                
                return LLMRerank(
                    llm=llm,
                    top_n=self.top_n,
                    choice_batch_size=5
                )
            except Exception as e:
                print(f"  Error initializing Groq: {e}")
                print(f"  Falling back to sentence transformer reranker")
                # Fallback to sentence transformer
                return SentenceTransformerRerank(
                    model="cross-encoder/ms-marco-MiniLM-L-2-v2",
                    top_n=self.top_n
                )

        else:
            raise ValueError(f"Unknown reranker type: {self.model_type}")

    @traceable(name="rerank", run_type="chain")
    def rerank(self, query: str, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """Rerank nodes"""
        print(f"\n Reranking {len(nodes)} nodes for query: '{query[:50]}...'")

        try:
            query_bundle = QueryBundle(query_str=query)
            reranked_nodes = self.reranker.postprocess_nodes(
                nodes, query_bundle=query_bundle
            )
            print(f"  Returned top {len(reranked_nodes[:self.top_n])} reranked nodes")
            return reranked_nodes[:self.top_n]
        except Exception as e:
            print(f"  Error during reranking: {e}")
            return nodes[:self.top_n]  # Return original nodes as fallback

    @traceable(name="rerank_with_scores", run_type="chain")
    def rerank_with_scores(self, query: str, nodes: List[NodeWithScore]) -> List[tuple]:
        """Rerank nodes and return with scores"""
        reranked = self.rerank(query, nodes)

        results = []
        for node in reranked:
            score = getattr(node, 'score', 0.0)
            # Convert numpy float to Python float to avoid warnings
            if hasattr(score, 'item'):
                score = score.item()
            results.append((node, score))

        return results

class EnsembleReranker:
    """Ensemble multiple rerankers"""

    def __init__(
        self,
        rerankers: List[Reranker],
        weights: Optional[List[float]] = None,
        name: str = "ensemble"
    ):
        self.rerankers = rerankers
        self.weights = weights or [1.0/len(rerankers)] * len(rerankers)
        self.name = name
        print(f"Initialized EnsembleReranker with {len(rerankers)} rerankers")

    @traceable(name="ensemble_rerank", run_type="chain")
    def rerank(self, query: str, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """Apply multiple rerankers and combine scores"""
        
        print(f"\n Ensemble reranking {len(nodes)} nodes with {len(self.rerankers)} models")

        all_scores = {}
        node_map = {node.node_id: node for node in nodes}

        for idx, (reranker, weight) in enumerate(zip(self.rerankers, self.weights)):
            print(f"  Running reranker {idx+1}: {reranker.model_type}")
            
            try:
                reranked = reranker.rerank(query, nodes)

                for rank, node in enumerate(reranked):
                    score = weight * (1.0 / (rank + 1))

                    if node.node_id in all_scores:
                        all_scores[node.node_id] += score
                    else:
                        all_scores[node.node_id] = score
            except Exception as e:
                print(f"  Error in reranker {idx+1}: {e}")

        if not all_scores:
            print("  No scores generated, returning original nodes")
            return nodes[:3]

        # Sort by combined score
        sorted_node_ids = sorted(
            all_scores.keys(),
            key=lambda x: all_scores[x],
            reverse=True
        )

        # Create result nodes with combined scores
        result_nodes = []
        for node_id in sorted_node_ids:
            node = node_map[node_id]
            node.score = all_scores[node_id]
            result_nodes.append(node)

        print(f"  Ensemble returned top {len(result_nodes)} nodes")
        return result_nodes

    @traceable(name="ensemble_rerank_with_details", run_type="chain")
    def rerank_with_details(self, query: str, nodes: List[NodeWithScore]) -> dict:
        """Rerank and return detailed scores"""

        all_scores = {}
        node_map = {node.node_id: node for node in nodes}
        model_scores = {f"model_{i}": {} for i in range(len(self.rerankers))}

        for idx, (reranker, weight) in enumerate(zip(self.rerankers, self.weights)):
            try:
                reranked = reranker.rerank(query, nodes)

                for rank, node in enumerate(reranked):
                    score = weight * (1.0 / (rank + 1))
                    
                    # Convert numpy float to Python float
                    raw_score = getattr(node, 'score', 0.0)
                    if hasattr(raw_score, 'item'):
                        raw_score = raw_score.item()
                    
                    model_scores[f"model_{idx}"][node.node_id] = {
                        "rank": rank + 1,
                        "raw_score": raw_score,
                        "fused_score": score
                    }

                    if node.node_id in all_scores:
                        all_scores[node.node_id] += score
                    else:
                        all_scores[node.node_id] = score
            except Exception as e:
                print(f"  Error in reranker {idx+1}: {e}")
                model_scores[f"model_{idx}"]["error"] = str(e)

        # Prepare detailed results
        results = []
        if all_scores:
            for node_id, total_score in sorted(all_scores.items(), key=lambda x: x[1], reverse=True):
                node = node_map[node_id]
                node.score = total_score

                # Collect scores from each model
                model_details = {}
                for i in range(len(self.rerankers)):
                    if node_id in model_scores[f"model_{i}"]:
                        model_details[f"model_{i}"] = model_scores[f"model_{i}"][node_id]

                results.append({
                    "node": node,
                    "total_score": total_score,
                    "text": node.text[:200] + "..." if len(node.text) > 200 else node.text,
                    "model_scores": model_details
                })

        return {
            "query": query,
            "total_nodes": len(nodes),
            "results": results
        }

def test_groq_connection():
    """Test Groq API connection with latest model"""
    try:
        from groq import Groq as GroqClient
        client = GroqClient(api_key=os.environ["GROQ_API_KEY"])
        
        # Test with Llama 3.3 70B (latest supported)
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "Say 'test'"}],
            max_tokens=10
        )
        print("Groq API connection successful (using Llama 3.3 70B)")
        return True
    except Exception as e:
        print(f"Groq API connection failed: {e}")
        return False

def create_llm_reranker_with_llama33(
    top_n: int = 5,
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.0,
    fallback: bool = True
) -> Reranker:
    """Helper function to create Llama-3.3 reranker with fallback"""
    
    try:
        return Reranker(
            model_type="llm",
            top_n=top_n,
            groq_model=model
        )
    except Exception as e:
        print(f" Could not create LLM reranker: {e}")
        if fallback:
            print("  Falling back to sentence transformer reranker")
            return Reranker(
                model_type="sentence_transformer",
                top_n=top_n
            )
        raise

def main():
    """Test reranker with Llama-3.3-70b"""
    
    print("="*60)
    print("TESTING RERANKER WITH LLAMA-3.3-70B")
    print("="*60)
    
    # Test Groq connection first
    print("\n Testing Groq API connection...")
    groq_working = test_groq_connection()
    
    # Example nodes
   
    
    raw_nodes = [
        TextNode(
            text="Workplace culture encompasses the values, beliefs, and behaviors that shape how employees interact and work together.",
            id_="1",
            metadata={"source": "doc1"}
        ),
        TextNode(
            text="Employee health and well-being are directly impacted by workplace stress, environment, and management practices.",
            id_="2",
            metadata={"source": "doc2"}
        ),
        TextNode(
            text="Effective management styles, including transformational and servant leadership, improve team productivity and satisfaction.",
            id_="3",
            metadata={"source": "doc3"}
        ),
        TextNode(
            text="Mental health in the workplace has become a critical concern, with burnout and anxiety affecting performance.",
            id_="4",
            metadata={"source": "doc4"}
        ),
        TextNode(
            text="Communication and trust are fundamental to building a positive organizational culture.",
            id_="5",
            metadata={"source": "doc5"}
        ),
    ]

    nodes = [NodeWithScore(node=n, score=1.0) for n in raw_nodes]
    
    print("\n Initializing rerankers...")
    
    # 1. Sentence transformer reranker (always works)
    reranker1 = Reranker(
        model_type="sentence_transformer",
        model_name="cross-encoder/ms-marco-MiniLM-L-2-v2",
        top_n=3
    )
    
    # 2. Llama-3.3-70b reranker (with fallback)
    reranker2 = create_llm_reranker_with_llama33(
        top_n=3,
        model="llama-3.3-70b-versatile",
        fallback=True
    )
    
    query = "How does workplace culture affect employee health and well-being?"
    print(f"\n Query: {query}")
    
    # Test single reranker (sentence transformer)
    print("\n" + "="*40)
    print(" SENTENCE TRANSFORMER RERANKER")
    print("="*40)
    
    results1 = reranker1.rerank_with_scores(query, nodes)
    
    for i, (node, score) in enumerate(results1):
        print(f"\n{i+1}. Score: {score:.4f}")
        print(f"   Text: {node.text[:150]}...")
        print(f"   Source: {node.metadata.get('source', 'unknown')}")
    
    # Test single reranker (Llama-3.3 or fallback)
    print("\n" + "="*40)
    print(f" {'LLAMA-3.3-70B' if groq_working else 'FALLBACK'} RERANKER")
    print("="*40)
    
    results2 = reranker2.rerank_with_scores(query, nodes)
    
    for i, (node, score) in enumerate(results2):
        print(f"\n{i+1}. Score: {score:.4f}")
        print(f"   Text: {node.text[:150]}...")
        print(f"   Source: {node.metadata.get('source', 'unknown')}")
    
    # Test ensemble
    print("\n" + "="*40)
    print(" ENSEMBLE RERANKER (Combined)")
    print("="*40)
    
    ensemble = EnsembleReranker(
        [reranker1, reranker2],
        weights=[0.4, 0.6],
        name="hybrid_ensemble"
    )
    
    detailed_results = ensemble.rerank_with_details(query, nodes)
    
    for i, result in enumerate(detailed_results["results"][:3]):
        print(f"\n{i+1}. Total Score: {result['total_score']:.4f}")
        print(f"   Text: {result['text']}")
        print(f"   Model Scores: {result['model_scores']}")
    
    print("\n" + "="*60)
    print(" RERANKER TEST COMPLETE")
    print("="*60)
    print(f"LangSmith Project: {os.environ['LANGCHAIN_PROJECT']}")

if __name__ == "__main__":
    main()