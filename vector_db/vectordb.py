import os
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()
# ChromaDB
import chromadb
from chromadb.config import Settings
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

# FastEmbed for query embedding
from fastembed import TextEmbedding

# LangSmith
from langsmith import Client
from langsmith.run_helpers import traceable

# Initialize LangSmith
langsmith_client = Client()

class FastEmbedChromaEmbeddingFunction(EmbeddingFunction):
    """Custom embedding function for ChromaDB using FastEmbed"""
    
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        print(f"Loading FastEmbed model for ChromaDB: {model_name}")
        self._model_name = model_name
        self._embedder = TextEmbedding(model_name=model_name)
    
    @traceable(name="embed_query", run_type="embedding")
    def __call__(self, input: Documents) -> Embeddings:
        """
        Convert input texts to embeddings
        input: List[str] - texts to embed
        returns: List[List[float]] - embeddings as lists
        """
        try:
            # Generate embeddings (returns numpy arrays)
            embeddings = list(self._embedder.embed(input))
            # Convert numpy arrays to lists for ChromaDB
            return [embedding.tolist() for embedding in embeddings]
        except Exception as e:
            print(f"Error in embedding function: {e}")
            # Return zero vectors as fallback
            return [[0.0] * 384 for _ in range(len(input))]

class ChromaVectorStore:
    """Vector database using ChromaDB"""
    
    def __init__(self,
                 embeddings_folder: str,
                 db_folder: str,
                 collection_name: str = "documents",
                 persist_directory: Optional[str] = None):
        
        self.embeddings_folder = Path(embeddings_folder)
        self.db_folder = Path(db_folder)
        self.collection_name = collection_name

        # Create db folder
        self.db_folder.mkdir(parents=True, exist_ok=True)

        # Set persist directory
        if persist_directory:
            self.persist_directory = Path(persist_directory)
        else:
            self.persist_directory = self.db_folder / "chroma_db"

        self.persist_directory.mkdir(exist_ok=True)

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # Initialize embedding function for queries
        self.embedding_fn = FastEmbedChromaEmbeddingFunction(
            model_name="BAAI/bge-small-en-v1.5"
        )

        # Statistics
        self.stats = {
            "collection": collection_name,
            "total_vectors": 0,
            "dimension": None,
            "persist_directory": str(self.persist_directory)
        }

    @traceable(name="verify_embeddings", run_type="chain")
    def _verify_embeddings(self, embeddings: np.ndarray, expected_count: int) -> np.ndarray:
        """Verify and fix embeddings shape if needed"""
        
        print(f"\nVerifying embeddings...")
        print(f"Input shape: {embeddings.shape}")
        
        # Case 1: Already correct shape (n, 384)
        if len(embeddings.shape) == 2 and embeddings.shape[1] == 384:
            if embeddings.shape[0] == expected_count:
                print(f"✅ Embeddings shape is correct: {embeddings.shape}")
                return embeddings
            else:
                print(f"⚠️ Count mismatch: {embeddings.shape[0]} vs expected {expected_count}")
                # Trim to expected count
                embeddings = embeddings[:expected_count]
                print(f"   Trimmed to: {embeddings.shape}")
                return embeddings
        
        # Case 2: Flattened array (need to reshape)
        elif len(embeddings.shape) == 1:
            total_elements = embeddings.shape[0]
            expected_elements = expected_count * 384
            
            if total_elements == expected_elements:
                embeddings = embeddings.reshape(expected_count, 384)
                print(f"✅ Reshaped to: {embeddings.shape}")
                return embeddings
            else:
                print(f"⚠️ Element count mismatch: {total_elements} vs expected {expected_elements}")
                # Try to salvage what we can
                possible_count = total_elements // 384
                if possible_count > 0:
                    embeddings = embeddings[:possible_count * 384].reshape(possible_count, 384)
                    print(f"   Reshaped to: {embeddings.shape}")
                    return embeddings
        
        # Case 3: Other shape
        else:
            print(f"⚠️ Unexpected shape: {embeddings.shape}")
            
        return embeddings

    @traceable(name="load_embeddings", run_type="chain")
    def load_embeddings(self) -> tuple:
        """Load embeddings from files with validation"""
        
        npy_file = self.embeddings_folder / "embeddings.npy"
        mapping_file = self.embeddings_folder / "text_mapping.json"

        if not npy_file.exists() or not mapping_file.exists():
            raise FileNotFoundError(f"Embedding files not found in {self.embeddings_folder}")

        print("\nLoading embeddings from numpy files...")
        
        # Load embeddings
        embeddings = np.load(npy_file)
        print(f"Raw embeddings shape: {embeddings.shape}")
        
        # Load mapping
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping = json.load(f)

        texts = mapping["texts"]
        metadata = mapping["metadata"]
        ids = mapping["ids"]

        # Verify and fix embeddings shape
        embeddings = self._verify_embeddings(embeddings, len(texts))
        
        # Update texts/metadata if counts changed
        if embeddings.shape[0] < len(texts):
            print(f"⚠️ Truncating texts/metadata to match embeddings count")
            texts = texts[:embeddings.shape[0]]
            metadata = metadata[:embeddings.shape[0]]
            ids = ids[:embeddings.shape[0]]

        print(f"\n✅ Final loaded data:")
        print(f"   Embeddings: {embeddings.shape}")
        print(f"   Texts: {len(texts)}")
        print(f"   Dimension: {embeddings.shape[1]}")

        self.stats["total_vectors"] = embeddings.shape[0]
        self.stats["dimension"] = embeddings.shape[1]

        return embeddings, texts, metadata, ids

    @traceable(name="sanitize_metadata", run_type="chain")
    def _sanitize_metadata(self, metadata: List[Dict]) -> List[Dict]:
        """Sanitize metadata for ChromaDB"""
        sanitized = []
        
        for md in metadata:
            clean_md = {}
            if md is None:
                sanitized.append({})
                continue
                
            for key, value in md.items():
                if value is None:
                    continue
                    
                str_key = str(key)
                
                if isinstance(value, (str, int, float, bool)):
                    clean_md[str_key] = value
                elif isinstance(value, (list, dict)):
                    clean_md[str_key] = json.dumps(value)
                else:
                    clean_md[str_key] = str(value)
            
            sanitized.append(clean_md)
        
        return sanitized

    @traceable(name="create_collection", run_type="chain")
    def create_collection(self):
        """Create ChromaDB collection"""
        
        # Delete existing collection if it exists
        try:
            self.client.delete_collection(self.collection_name)
            print(f"Deleted existing collection: {self.collection_name}")
        except:
            pass

        print(f"Creating collection: {self.collection_name}")

        collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedding_fn
        )

        return collection

    @traceable(name="add_documents", run_type="chain")
    def add_documents_to_collection(self,
                                   collection,
                                   embeddings: np.ndarray,
                                   texts: List[str],
                                   metadata: List[Dict],
                                   ids: List[str],
                                   batch_size: int = 100):
        """Add documents to collection in batches"""
        
        print(f"\nAdding {len(embeddings)} documents to collection...")
        
        # Sanitize metadata
        sanitized_metadata = self._sanitize_metadata(metadata)
        
        # Process in batches
        for i in range(0, len(embeddings), batch_size):
            end_idx = min(i + batch_size, len(embeddings))
            
            # Get batch data
            batch_ids = ids[i:end_idx]
            batch_texts = texts[i:end_idx]
            batch_metadata = sanitized_metadata[i:end_idx]
            
            # CRITICAL: Convert numpy arrays to lists for ChromaDB
            batch_embeddings = embeddings[i:end_idx].tolist()
            
            # Verify batch embeddings are lists
            print(f"  Batch {i//batch_size + 1}: first embedding type = {type(batch_embeddings[0])}")
            
            try:
                collection.add(
                    embeddings=batch_embeddings,
                    documents=batch_texts,
                    metadatas=batch_metadata,
                    ids=batch_ids
                )
                print(f"  ✅ Added batch {i//batch_size + 1}/{(len(embeddings)-1)//batch_size + 1}: {len(batch_ids)} documents")
                
            except Exception as e:
                print(f"  ❌ Error adding batch {i//batch_size + 1}: {e}")
                # Try one by one
                for j, (emb, text, md, id_) in enumerate(zip(batch_embeddings, batch_texts, batch_metadata, batch_ids)):
                    try:
                        collection.add(
                            embeddings=[emb],
                            documents=[text],
                            metadatas=[md],
                            ids=[id_]
                        )
                        print(f"    Added document {id_}")
                    except Exception as e2:
                        print(f"    Failed to add document {id_}: {e2}")

        print(f"\n✅ Successfully added documents to collection")
        self.stats["total_vectors"] = collection.count()
        
        return collection

    @traceable(name="search", run_type="chain")
    def search(self,
              collection,
              query: str,
              n_results: int = 5,
              filter_metadata: Optional[Dict] = None) -> Dict:
        """Search for similar documents"""
        
        print(f"\n🔍 Searching for: '{query}'")
        
        query_params = {
            "query_texts": [query],
            "n_results": n_results
        }
        
        if filter_metadata:
            query_params["where"] = filter_metadata
        
        try:
            results = collection.query(**query_params)
            return results
        except Exception as e:
            print(f"  Error during search: {e}")
            return {
                "ids": [[]],
                "distances": [[]],
                "metadatas": [[]],
                "documents": [[]]
            }

    @traceable(name="build_vector_store", run_type="chain")
    def build_vector_store(self):
        """Build complete vector store"""
        
        print("\n" + "="*60)
        print("🚀 BUILDING CHROMADB VECTOR STORE")
        print("="*60)
        print(f"LangSmith Project: {os.environ['LANGCHAIN_PROJECT']}")
        print("="*60)
        
        # Load and validate embeddings
        embeddings, texts, metadata, ids = self.load_embeddings()
        
        # Create collection
        collection = self.create_collection()
        
        # Add documents
        collection = self.add_documents_to_collection(
            collection, embeddings, texts, metadata, ids
        )
        
        # Save collection info
        info = {
            "name": self.collection_name,
            "count": collection.count(),
            "metadata": collection.metadata,
            "dimension": self.stats["dimension"],
            "persist_directory": str(self.persist_directory),
            "timestamp": datetime.now().isoformat()
        }
        
        info_file = self.db_folder / "collection_info.json"
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2)
        
        print(f"\n" + "="*60)
        print("✅ VECTOR STORE BUILT SUCCESSFULLY!")
        print("="*60)
        print(f"Collection: {self.collection_name}")
        print(f"Vectors: {collection.count()}")
        print(f"Dimension: {self.stats['dimension']}")
        print(f"Persist directory: {self.persist_directory}")
        print(f"LangSmith traces: https://smith.langchain.com/projects/{os.environ['LANGCHAIN_PROJECT']}")
        
        return collection

    @traceable(name="test_search", run_type="chain")
    def test_search(self, collection):
        """Test search functionality"""
        
        print("\n" + "="*60)
        print("🔍 TESTING SEARCH FUNCTIONALITY")
        print("="*60)
        
        test_queries = [
            "What is the main topic?",
            "Tell me about workplace culture",
            "How does this affect health?",
            "What are the key findings?"
        ]
        
        for query in test_queries:
            results = self.search(collection, query, n_results=3)
            
            print(f"\n📝 Query: '{query}'")
            print("-" * 40)
            
            if results and results.get('documents') and results['documents'][0]:
                for i, (doc, distance, metadata) in enumerate(zip(
                    results['documents'][0],
                    results['distances'][0],
                    results['metadatas'][0]
                )):
                    print(f"\n  Result {i+1} (distance: {distance:.4f}):")
                    print(f"  Text: {doc[:150]}...")
                    if metadata:
                        source = metadata.get('source_file', 'unknown')
                        print(f"  Source: {source}")
            else:
                print("  No results found")

def main():
    """Main execution function"""
    
    # Configuration
    embeddings_folder = "/content/embeddings"   # Folder with embeddings
    db_folder = "/content/vector_db"            # Output folder for DB
    
    # Initialize vector store
    vector_store = ChromaVectorStore(
        embeddings_folder=embeddings_folder,
        db_folder=db_folder,
        collection_name="my_documents",
        persist_directory=os.path.join(db_folder, "chroma_persist")
    )
    
    # Build vector store
    collection = vector_store.build_vector_store()
    
    # Test search
    vector_store.test_search(collection)

if __name__ == "__main__":
    main()