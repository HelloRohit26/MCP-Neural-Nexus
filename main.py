import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from memory_manager import MemoryManager

# --- NEW: Import Google Gemini ---
from langchain_google_genai import ChatGoogleGenerativeAI
# --- FIX: Updated Import Path for modern LangChain ---
from langchain_core.messages import SystemMessage, HumanMessage

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

app = FastAPI(title="MCP Memory Engine", version="3.0")

# --- ENABLE CORS (Crucial for UI) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows all browsers/files to access
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- INITIALIZE MEMORY MANAGER ---
memory_manager = MemoryManager()

# --- INITIALIZE GEMINI LLM ---
# Check for key just in case
if not os.getenv("GOOGLE_API_KEY"):
    print("⚠️ WARNING: GOOGLE_API_KEY not found in .env file. Chat will fail.")

# We use 'gemini-1.5-flash' for speed. 
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7,
    convert_system_message_to_human=True
)

# --- DATA MODELS ---
class MemoryInput(BaseModel):
    content: str
    category: str = "general"

class ChatInput(BaseModel):
    message: str

# --- ENDPOINTS ---

@app.get("/")
def health_check():
    return {"status": "online", "message": "Neural Interface Ready (Gemini Powered)"}

@app.get("/memories/all")
def get_all_memories():
    """Fetch recent memories for the UI list"""
    return memory_manager.get_recent_memories(limit=20)

@app.post("/memories/")
def add_memory(memory: MemoryInput):
    """Save a new memory to Pinecone"""
    try:
        mem_id = memory_manager.save_memory(memory.content, memory.category)
        return {"status": "success", "id": mem_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: str):
    """Delete a specific memory"""
    try:
        memory_manager.delete_memory(memory_id)
        return {"status": "deleted", "id": memory_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
def chat_with_ai(chat: ChatInput):
    """
    Chat endpoint with HUMAN-LIKE Persona (Natural, Fluid, Context-Aware).
    """
    try:
        user_message = chat.message
        
        # 1. Retrieve Context
        relevant_memories = memory_manager.search_memory(user_message, top_k=5)
        
        # Format memories
        context_str = "\n".join([f"- {mem['text']} (Category: {mem['category']})" for mem in relevant_memories])
        
        if not context_str:
            context_str = "No relevant past memories found."

        # 2. Construct the Prompt (HUMAN STYLE)
        system_prompt = f"""You are a helpful, conversational assistant who knows the user well.
        
        MEMORY CONTEXT:
        {context_str}
        
        GUIDELINES FOR SPEAKING LIKE A HUMAN:
        1. **Tone:** Be warm, natural, and slightly casual. Use contractions (e.g., use "You're" instead of "You are", "It's" instead of "It is").
        2. **Flow:** Do NOT output a list of facts. Weave the information into a smooth, cohesive paragraph. Connect ideas logically using transition words (e.g., "also," "plus," "currently").
        3. **Perspective:** - If asked about "me/I", speak directly to the user ("You live in...").
           - If asked about a name ("Rohit"), speak about them in the third person ("Rohit is...", "He lives...").
        4. **No Robot Talk:** NEVER say "According to my records," "I retrieved," or "Based on memory." Just say it as if you know it.
        5. **Variety:** If you have multiple facts, don't just list them sentence by sentence. Combine them. (e.g., instead of "You are Rohit. You live in Varanasi.", say "You're Rohit, currently living in Varanasi.")
        """

        # 3. Call Gemini
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
        ])

        return {
            "response": response.content,
            "context_used": relevant_memories
        }

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
