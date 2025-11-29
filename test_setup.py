import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load API Key
load_dotenv()
api_key = os.getenv("PINECONE_API_KEY")

if not api_key:
    print("❌ Error: PINECONE_API_KEY not found in .env file")
else:
    print("✅ API Key found!")

# 2. Test Pinecone Connection
try:
    pc = Pinecone(api_key=api_key)
    indexes = pc.list_indexes()
    # Check if our index exists in the list
    index_names = [i.name for i in indexes]
    print(f"✅ Connected to Pinecone! Found indexes: {index_names}")
except Exception as e:
    print(f"❌ Pinecone Connection Failed: {e}")

# 3. Test Embedding Model (Local)
try:
    print("⏳ Loading Embedding Model (this might take a moment)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    test_vector = embeddings.embed_query("Hello World")
    print(f"✅ Model Loaded! Vector dimension: {len(test_vector)}")
    if len(test_vector) == 384:
        print("✅ Dimension match (384) - Ready for Pinecone!")
    else:
        print(f"⚠️ Warning: Model dimension is {len(test_vector)}, but Pinecone expects 384.")
except Exception as e:
    print(f"❌ Embedding Model Failed: {e}")