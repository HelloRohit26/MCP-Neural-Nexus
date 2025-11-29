import os
import time
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load Config
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "memory-store"

# 2. Connect
print("🔌 Connecting to Pinecone...")
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 3. Check Index Stats (The Truth Teller)
print("\n📊 Checking Index Stats...")
stats = index.describe_index_stats()
print(f"Stats: {stats}")

total_count = stats.get('total_vector_count', 0)
print(f"👉 Total Memories in DB: {total_count}")

if total_count == 0:
    print("⚠️ ALERT: Your database is EMPTY. The Save step didn't work or is lagging.")
    print("Attempting to save one test memory now...")
    
    # Force save a test memory
    vector = embeddings.embed_query("This is a test memory.")
    index.upsert(vectors=[("test-id-1", vector, {"text": "This is a test memory.", "category": "test"})])
    print("💾 Test memory upserted. Waiting 10 seconds for indexing...")
    time.sleep(10)
else:
    print("✅ Database has data! Proceeding to search...")

# 4. Raw Search (No Thresholds)
print("\n🔍 Running RAW search (No score filter)...")
query_vector = embeddings.embed_query("Who am I?")
results = index.query(
    vector=query_vector,
    top_k=5,
    include_metadata=True
)

print("\n--- RAW RESULTS ---")
if not results['matches']:
    print("❌ STILL NO RESULTS. This is a connection or dimension issue.")
else:
    for match in results['matches']:
        print(f"📄 Score: {match['score']:.4f} | Text: {match['metadata'].get('text', 'No Text Found')}")