# libraries for web app
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("IDIAP_API_KEY")
# libraries for normal RAG pipeline
import sys
sys.path.append("..")
from src.D_RAG.rag_pipeline import *

app = FastAPI()

# to avoid errors: allow communication from browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
def home():
    return "<h1>Welcome to the European Migration Network chatbot!</h1><form>...</form>"

# when someone uses the website and types a question, the browser sends the backend JSON message 
# that must be turned into a normal python variable (str), for that we use pydantic:
class Question(BaseModel):
    text: str

@app.post("/ask")
def ask_question(q: Question):
    query = q.text

    _, answer, context = run_rag(user_question=query, 
                        collection_name="emn_final", 
                        emb_function="intfloat/e5-large-v2", 
                        generation_model="llama3.1", 
                        prompt_version="v8", 
                        embed_idiap=False, 
                        gen_idiap=True, 
                        filter_context=True,
                        top_k=10,
                        rewrite=False, 
                        verbose=False,
                        idiap_token = api_key) # INSERT YOUR GPUSTACK TOKEN IN A .ENV AS 
                                               # IDIAP_API_KEY="<your-token>"   

    #answer = answer or ""
    #if answer.startswith("<|channel|>final<|message|>"):
     #   answer = answer[len("<|channel|>final<|message|>"):]
    return {"answer": answer, "context": context}
