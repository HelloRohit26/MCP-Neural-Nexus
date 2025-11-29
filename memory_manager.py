import os
import time
import uuid
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "memory-store"

class MemoryManager:
    def __init__(self):
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index = self.pc.Index(INDEX_NAME)
        print("🤖 Loading Embedding Model...")
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        print("✅ Model Loaded.")

    def save_memory(self, content: str, category: str = "general"):
        """Stores a memory with a unique ID."""
        vector = self.embeddings.embed_query(content)
        unique_id = str(uuid.uuid4())
        metadata = {
            "text": content,
            "category": category,
            "timestamp": time.time(),
            "date_readable": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        self.index.upsert(vectors=[(unique_id, vector, metadata)])
        return unique_id

    def search_memory(self, query: str, top_k: int = 3):
        """Semantic search."""
        query_vector = self.embeddings.embed_query(query)
        results = self.index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True
        )
        memories = []
        for match in results['matches']:
            if match['score'] > 0.1: # Low threshold for demo purposes
                memories.append({
                    "id": match['id'],
                    "text": match['metadata']['text'],
                    "category": match['metadata'].get('category', 'general'),
                    "score": match['score'],
                    "timestamp": match['metadata'].get('date_readable', 'N/A')
                })
        return memories

    def get_recent_memories(self, limit: int = 20):
        """
        Retrieves 'recent' memories by querying for a generic concept.
        Since Vector DBs don't support 'SELECT *', we search for '.' to find anything.
        """
        # Create a dummy vector (searching for 'generic context' usually grabs a mix)
        dummy_vector = self.embeddings.embed_query(".")
        results = self.index.query(
            vector=dummy_vector,
            top_k=limit,
            include_metadata=True
        )
        memories = []
        for match in results['matches']:
            memories.append({
                "id": match['id'],
                "text": match['metadata']['text'],
                "category": match['metadata'].get('category', 'general'),
                "score": match['score'],
                "timestamp": match['metadata'].get('date_readable', 'N/A')
            })
        return memories

    def delete_memory(self, memory_id: str):
        """Deletes a memory by ID."""
        self.index.delete(ids=[memory_id])
        return True