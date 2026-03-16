import os
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from fastembed import TextEmbedding
from dotenv import load_dotenv
load_dotenv()
# LangSmith imports
from langsmith import Client
from langsmith.run_helpers import traceable
from langsmith.wrappers import wrap_openai

# Initialize LangSmith client
langsmith_client = Client()

class EmbeddingGenerator:
    """Generate embeddings using FastEmbed with correct format for ChromaDB"""
    
    def __init__(self, 
                 chunks_folder: str,
                 output_folder: str,
                 model_name: str = "BAAI/bge-small-en-v1.5",
                 batch_size: int = 32):
        
        self.chunks_folder = Path(chunks_folder)
        self.output_folder = Path(output_folder)
        self.model_name = model_name
        self.batch_size = batch_size
        
        # Create output folder
        self.output_folder.mkdir(parents=True, exist_ok=True)
        
        # Initialize embedder
        print(f"Loading FastEmbed model: {model_name}")
        self.embedder = TextEmbedding(model_name=model_name)
        
        # Statistics
        self.stats = {
            "model": model_name,
            "total_chunks": 0,
            "embedding_dimension": None,
            "batches_processed": 0
        }
    
    @traceable(name="load_chunks", run_type="chain")
    def load_chunks(self) -> List[Dict]:
        """Load chunks from JSON files"""
        all_chunks = []
        
        # Find all chunk JSON files
        chunk_files = list(self.chunks_folder.glob("*.json"))
        
        if not chunk_files:
            raise FileNotFoundError(f"No JSON files found in {self.chunks_folder}")
        
        for file_path in chunk_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Handle different JSON structures
                if isinstance(data, dict):
                    if "chunks" in data:
                        chunks = data["chunks"]
                    elif "nodes" in data:
                        chunks = data["nodes"]
                    else:
                        chunks = [data] if "text" in data else []
                elif isinstance(data, list):
                    chunks = data
                else:
                    chunks = []
                
                # Extract text and metadata
                for i, chunk in enumerate(chunks):
                    if isinstance(chunk, dict):
                        # Get text
                        if "text" in chunk:
                            text = chunk["text"]
                        elif "content" in chunk:
                            text = chunk["content"]
                        else:
                            continue
                        
                        # Get metadata
                        metadata = chunk.get("metadata", {})
                        
                        # Get or create ID
                        chunk_id = chunk.get("id") or chunk.get("chunk_id") or f"{file_path.stem}_{i}"
                        
                        all_chunks.append({
                            "id": chunk_id,
                            "text": text,
                            "metadata": metadata,
                            "source_file": file_path.name
                        })
                
                print(f"Loaded {len(chunks)} chunks from {file_path.name}")
                
            except Exception as e:
                print(f"Error loading {file_path.name}: {e}")
        
        print(f"\nTotal chunks loaded: {len(all_chunks)}")
        self.stats["total_chunks"] = len(all_chunks)
        return all_chunks
    
    @traceable(name="generate_embeddings", run_type="chain")
    def generate_embeddings(self, chunks: List[Dict]) -> np.ndarray:
        """Generate embeddings and return as numpy array with correct shape"""
        
        print(f"\nGenerating embeddings for {len(chunks)} chunks...")
        
        texts = [chunk["text"] for chunk in chunks]
        all_embeddings = []
        
        # Process in batches
        num_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            
            # FastEmbed returns iterator of numpy arrays
            batch_embeddings = list(self.embedder.embed(batch_texts))
            
            # Each embedding is a numpy array of shape (384,)
            all_embeddings.extend(batch_embeddings)
            
            print(f"  Batch {i//self.batch_size + 1}/{num_batches}: generated {len(batch_embeddings)} embeddings")
            self.stats["batches_processed"] += 1
        
        # Convert list of arrays to single numpy array with shape (n_chunks, dimension)
        embeddings_array = np.array(all_embeddings)
        
        print(f"\n✅ Generated embeddings array with shape: {embeddings_array.shape}")
        
        self.stats["embedding_dimension"] = embeddings_array.shape[1]
        
        return embeddings_array
    
    @traceable(name="save_embeddings", run_type="chain")
    def save_embeddings(self, 
                       embeddings: np.ndarray, 
                       chunks: List[Dict]):
        """Save embeddings in correct format for ChromaDB"""
        
        # 1. Save embeddings as numpy array (for fast loading)
        npy_file = self.output_folder / "embeddings.npy"
        np.save(npy_file, embeddings)
        print(f"Saved embeddings array to: {npy_file}")
        print(f"  Shape: {embeddings.shape}")
        print(f"  Type: {embeddings.dtype}")
        
        # 2. Save text mapping (ids, texts, metadata)
        mapping = {
            "ids": [chunk["id"] for chunk in chunks],
            "texts": [chunk["text"] for chunk in chunks],
            "metadata": [chunk["metadata"] for chunk in chunks]
        }
        
        mapping_file = self.output_folder / "text_mapping.json"
        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)
        print(f"Saved text mapping to: {mapping_file}")
        
        # 3. Save complete data with embeddings as lists (for debugging)
        complete_data = []
        for i, chunk in enumerate(chunks):
            complete_data.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "embedding": embeddings[i].tolist(),  # Convert to list for JSON
                "metadata": chunk["metadata"]
            })
        
        complete_file = self.output_folder / "embeddings_complete.json"
        with open(complete_file, 'w', encoding='utf-8') as f:
            json.dump({
                "model": self.model_name,
                "dimension": embeddings.shape[1],
                "total": len(complete_data),
                "embeddings": complete_data
            }, f, indent=2, ensure_ascii=False)
        print(f"Saved complete data to: {complete_file}")
        
        # 4. Save statistics
        stats_file = self.output_folder / "generation_stats.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, indent=2)
        
        print(f"\n✅ All files saved to: {self.output_folder}")
    
    @traceable(name="run_pipeline", run_type="chain")
    def run(self):
        """Run complete embedding generation pipeline"""
        
        print("="*60)
        print("🚀 GENERATING EMBEDDINGS WITH FASTEMBED")
        print("="*60)
        print(f"LangSmith Project: {os.environ['LANGCHAIN_PROJECT']}")
        print("="*60)
        
        # Load chunks
        chunks = self.load_chunks()
        
        # Generate embeddings
        embeddings = self.generate_embeddings(chunks)
        
        # Verify shape
        print(f"\nVerifying embeddings shape...")
        print(f"Expected: ({len(chunks)}, 384)")
        print(f"Actual: {embeddings.shape}")
        
        if embeddings.shape != (len(chunks), 384):
            print(f"⚠️ Warning: Unexpected shape! Check your data.")
        
        # Save everything
        self.save_embeddings(embeddings, chunks)
        
        print("\n" + "="*60)
        print("✅ EMBEDDING GENERATION COMPLETE")
        print("="*60)
        print(f"Total chunks: {len(chunks)}")
        print(f"Embedding dimension: {embeddings.shape[1]}")
        print(f"Batches processed: {self.stats['batches_processed']}")
        print(f"Output folder: {self.output_folder}")
        print(f"LangSmith traces: https://smith.langchain.com/projects/{os.environ['LANGCHAIN_PROJECT']}")
        
        return embeddings

def main():
    """Main function"""
    
    # Configuration - UPDATE THESE PATHS
    chunks_folder = "/content/chunks"        # Folder with chunk JSON files
    output_folder = "/content/embeddings"    # Output folder for embeddings
    
    # Generate embeddings
    generator = EmbeddingGenerator(
        chunks_folder=chunks_folder,
        output_folder=output_folder,
        model_name="BAAI/bge-small-en-v1.5",
        batch_size=32
    )
    
    generator.run()

if __name__ == "__main__":
    main()