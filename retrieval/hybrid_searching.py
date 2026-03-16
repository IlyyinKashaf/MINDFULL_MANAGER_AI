import os
from dotenv import load_dotenv
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import chromadb
# LlamaIndex imports
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.retrievers import VectorIndexRetriever, BaseRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.schema import IndexNode, NodeWithScore, QueryBundle
from llama_index.core import get_response_synthesizer
from llama_index.core.postprocessor import (
    LLMRerank,
    SentenceTransformerRerank,
    FixedRecencyPostprocessor,
    MetadataReplacementPostProcessor
)
from llama_index.vector_stores.chroma import ChromaVectorStore
# CHANGE THIS IMPORT:
# from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings
from llama_index.core.node_parser import SimpleNodeParser
load_dotenv()

# For BM25
import Stemmer
from rank_bm25 import BM25Okapi

# LangSmith
from langsmith import Client
from langsmith.run_helpers import traceable


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining vector search and BM25"""

    def __init__(
        self,
        vector_retriever: VectorIndexRetriever,
        bm25_retriever: BM25Retriever,
        weights: List[float] = [0.5, 0.5],
        top_k: int = 10
    ):
        self._vector_retriever = vector_retriever
        self._bm25_retriever = bm25_retriever
        self._weights = weights
        self._top_k = top_k
        super().__init__()

    @traceable(name="hybrid_retrieve", run_type="retriever")
    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        # Get results from both retrievers
        vector_nodes = self._vector_retriever.retrieve(query_bundle)
        bm25_nodes = self._bm25_retriever.retrieve(query_bundle)

        # Combine and normalize scores
        all_nodes = {}

        # Add vector nodes
        for node in vector_nodes:
            all_nodes[node.node_id] = {
                "node": node,
                "vector_score": node.score,
                "bm25_score": 0.0
            }

        # Add BM25 nodes
        for node in bm25_nodes:
            if node.node_id in all_nodes:
                all_nodes[node.node_id]["bm25_score"] = node.score
            else:
                all_nodes[node.node_id] = {
                    "node": node,
                    "vector_score": 0.0,
                    "bm25_score": node.score
                }

        # Calculate hybrid scores
        hybrid_nodes = []
        for node_id, scores in all_nodes.items():
            # Normalize scores to [0,1] range
            hybrid_score = (
                self._weights[0] * scores["vector_score"] +
                self._weights[1] * scores["bm25_score"]
            )

            node = scores["node"]
            node.score = hybrid_score
            hybrid_nodes.append(node)

        # Sort by hybrid score and return top_k
        hybrid_nodes.sort(key=lambda x: x.score, reverse=True)
        return hybrid_nodes[:self._top_k]

class HybridRetrieverBuilder:
    """Build hybrid retriever from ChromaDB"""

    def __init__(
        self,
        chroma_path: str,
        collection_name: str = "my_documents",
        model_name: str = "BAAI/bge-small-en-v1.5"):

        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name

        # CHANGE THIS LINE:
        # Initialize embedding model
        self.embed_model = HuggingFaceEmbedding(model_name=model_name)
        Settings.embed_model = self.embed_model

        self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_path))
        self.chroma_collection = self.chroma_client.get_collection(collection_name)

        # Create vector store
        self.vector_store = ChromaVectorStore(
            chroma_collection=self.chroma_collection
        )

        # Load nodes for BM25
        self.nodes = self._load_nodes()

    def _load_nodes(self) -> List[IndexNode]:
        """Load nodes from ChromaDB for BM25"""
        nodes = []
        results = self.chroma_collection.get(include=["documents", "metadatas"])

        for i, (doc, metadata) in enumerate(zip(results['documents'], results['metadatas'])):
            node = IndexNode(
                text=doc,
                index_id=results['ids'][i],
                metadata=metadata or {}
            )
            nodes.append(node)

        return nodes

    def build_retriever(
        self,
        similarity_top_k: int = 10,
        hybrid_weights: List[float] = [0.5, 0.5]) -> HybridRetriever:
        """Build hybrid retriever"""

        # Create index
        index = VectorStoreIndex.from_vector_store(
            self.vector_store,
            embed_model=self.embed_model
        )

        # Vector retriever
        vector_retriever = VectorIndexRetriever(
            index=index,
            similarity_top_k=similarity_top_k * 2  # Get more for reranking
        )

        # BM25 retriever
        bm25_retriever = BM25Retriever.from_defaults(
            nodes=self.nodes,
            similarity_top_k=similarity_top_k * 2,
            stemmer=Stemmer.Stemmer("english")
        )

        # Hybrid retriever
        hybrid_retriever = HybridRetriever(
            vector_retriever=vector_retriever,
            bm25_retriever=bm25_retriever,
            weights=hybrid_weights,
            top_k=similarity_top_k * 2
        )

        return hybrid_retriever

def main():
    """Test hybrid retriever"""

    # Configuration
    chroma_path = r"C:\Users\HD\Desktop\toxic_positivity\vector_db\vector_database\chroma_persist"

    # Build retriever
    builder = HybridRetrieverBuilder(
        chroma_path=chroma_path,
        collection_name="my_documents"
    )

    retriever = builder.build_retriever(
        similarity_top_k=10,
        hybrid_weights=[0.5, 0.5]
    )

    # Test retrieval
    query = "What is workplace culture?"
    results = retriever.retrieve(query)

    print(f"\n🔍 Query: {query}")
    print("="*50)
    for i, node in enumerate(results):
        print(f"\nResult {i+1} (score: {node.score:.4f}):")
        print(f"Text: {node.text[:150]}...")

if __name__ == "__main__":
    main()