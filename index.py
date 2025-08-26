# import requests
# import faiss
# import numpy as np
# import google.generativeai as genai
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# import uvicorn
# from contextlib import asynccontextmanager

# # ✅ Configure Gemini API Key
# genai.configure(api_key="AIzaSyAABilePoN0mrdsUOCX5nSfzXrtAMa_yvY")

# # -----------------------------
# # 1. Fetch Products (limit 10)
# # -----------------------------
# def fetch_products(limit: int = 10):
#     url = f"https://dummyjson.com/products?limit={limit}"
#     response = requests.get(url)
#     response.raise_for_status()
#     return response.json()["products"]

# # -----------------------------
# # 2. Create Embeddings
# # -----------------------------
# def create_embeddings(products):
#     embeddings_list = []
#     for prod in products:
#         text = f"{prod['title']}: {prod['description']}"
#         resp = genai.embed_content(
#             model="models/embedding-001",
#             content=text
#         )
#         vec = resp["embedding"]
#         embeddings_list.append((prod["id"], vec, prod))
#     return embeddings_list

# # -----------------------------
# # 3. Build FAISS Index
# # -----------------------------
# def build_faiss_index(embeddings_list):
#     dim = len(embeddings_list[0][1])
#     index = faiss.IndexFlatL2(dim)
#     ids, vecs, prod_map = [], [], {}

#     for pid, vec, prod in embeddings_list:
#         ids.append(pid)
#         vecs.append(vec)
#         prod_map[pid] = prod

#     index.add(np.array(vecs, dtype="float32"))
#     return index, ids, prod_map

# # -----------------------------
# # 4. Query Chatbot
# # -----------------------------
# def chatbot_reply(user_message, index, ids, prod_map, k: int = 3):
#     # Embed query
#     qvec = genai.embed_content(
#         model="models/embedding-001",
#         content=user_message
#     )["embedding"]

#     # Search FAISS
#     D, I = index.search(np.array([qvec], dtype="float32"), k)
#     recs = [prod_map[ids[i]] for i in I[0]]

#     # Build context
#     context = "\n".join(
#         [f"- {p['title']}: {p['description']} (Price: ${p['price']})" for p in recs]
#     )

#     # Gemini prompt
#     prompt = f"""
#     You are a helpful shopping assistant.
#     User asked: "{user_message}"
#     Here are some relevant products:
#     {context}
#     Provide the best recommendation in a conversational style.
#     """

#     # model = genai.GenerativeModel("gemini-1.5-pro-latest")
#     model = genai.GenerativeModel("gemini-1.5-flash")
#     response = model.generate_content(prompt)
#     return response.text

# # -----------------------------
# # 5. FastAPI Setup with Lifespan
# # -----------------------------
# index, ids, prod_map = None, None, None  # Global FAISS objects

# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     global index, ids, prod_map
#     print("📦 Fetching products...")
#     products = fetch_products(limit=10)

#     print("🔎 Creating embeddings...")
#     embeddings_list = create_embeddings(products)

#     print("📂 Building FAISS index...")
#     index, ids, prod_map = build_faiss_index(embeddings_list)
#     print("✅ FAISS index ready!")

#     yield  # <-- app runs here

# app = FastAPI(title="Shopping Assistant Bot", lifespan=lifespan)

# class QuestionRequest(BaseModel):
#     question: str

# @app.post("/ask")
# def ask_question(request: QuestionRequest):
#     global index, ids, prod_map
#     if not index:
#         raise HTTPException(status_code=500, detail="Index not loaded")

#     answer = chatbot_reply(request.question, index, ids, prod_map)
#     return {"answer": answer}


# if __name__ == "__main__":
#     uvicorn.run("index:app", host="127.0.0.1", port=8000, reload=True)





import vector_utlis
import requests
import faiss
import numpy as np
import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from contextlib import asynccontextmanager
import re
import spacy
import os
from dotenv import load_dotenv
import json
from fastapi.middleware.cors import CORSMiddleware

# -----------------------------
# 0. Config
# -----------------------------
load_dotenv()  # load .env file
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("❌ GEMINI_API_KEY not found. Please set it in your .env file.")

genai.configure(api_key=api_key)
nlp = spacy.load("en_core_web_sm")  # python -m spacy download en_core_web_sm

# -----------------------------
# 1. Fetch Products
# -----------------------------
def fetch_products(limit: int = 20):
    url = f"https://dummyjson.com/products?limit={limit}"
    response = requests.get(url)
    response.raise_for_status()
    return response.json()["products"]

# -----------------------------
# 2. NLP-based Filter Extraction
# -----------------------------
def extract_filters_nlp(user_message):
    filters = {}
    doc = nlp(user_message.lower())

    # price range extraction
    price_match = re.findall(r'(\d+)[ ]*[-to]*[ ]*(\d+)?', user_message)
    if price_match:
        filters["price_min"] = int(price_match[0][0])
        if price_match[0][1]:
            filters["price_max"] = int(price_match[0][1])
        else:
            filters["price_max"] = filters["price_min"]

    # brand/category keywords
    keywords = []
    for token in doc:
        if token.pos_ in ["NOUN", "PROPN", "ADJ"]:  # allow descriptive keywords
            keywords.append(token.text)
    filters["keywords"] = keywords
    return filters

# -----------------------------
# 3. Embedding Utility
# -----------------------------
def embed_text(text):
    try:
        resp = genai.embed_content(
            model="models/embedding-001",
            content=text
        )
        return resp["embedding"]
    except Exception as e:
        print("⚠️ Embedding error:", e)
        return np.zeros(768).tolist()  # fallback vector

# -----------------------------
# 4. Build FAISS Index
# -----------------------------
def build_faiss_index(products):
    embeddings_list = []
    for prod in products:
        text = f"{prod.get('title','')} {prod.get('brand','')} {prod.get('category','')} {prod.get('description','')}"
        vec = embed_text(text)
        embeddings_list.append((prod.get('id', 0), vec, prod))

    dim = len(embeddings_list[0][1])
    index = faiss.IndexFlatL2(dim)
    index = faiss.IndexIDMap(index)

    ids, vecs, prod_map = [], [], {}
    for cid, vec, prod in embeddings_list:
        ids.append(cid)
        vecs.append(vec)
        # store embedding inside product dict
        prod_map[cid] = {**prod, "embedding": vec}

    index.add_with_ids(np.array(vecs, dtype="float32"), np.array(ids, dtype="int64"))
    return index, ids, prod_map

# -----------------------------
# 5. Hybrid Search
# -----------------------------
def hybrid_search(user_message, index, ids, prod_map, k: int = 5):
    filters = extract_filters_nlp(user_message)
    candidates = list(prod_map.values())

    # filter by price
    if "price_min" in filters:
        candidates = [
            p for p in candidates
            if p.get("price", 0) >= filters["price_min"] and (
                "price_max" not in filters or p.get("price", 0) <= filters["price_max"]
            )
        ]

    # filter by keywords
    keyword_hits = []
    for p in candidates:
        for kw in filters["keywords"]:
            if kw in p.get("brand","").lower() or kw in p.get("category","").lower() or kw in p.get("title","").lower():
                keyword_hits.append(p)
                break
    if keyword_hits:
        candidates = keyword_hits

    # semantic search on filtered candidates
    qvec = embed_text(user_message)
    if not candidates:
        return []

    dim = len(qvec)
    temp_index = faiss.IndexFlatL2(dim)
    temp_index = faiss.IndexIDMap(temp_index)

    temp_ids, vecs = [], []
    id_map = {}
    for i, prod in enumerate(candidates):
        vec = prod["embedding"]  # reuse cached embeddings
        temp_ids.append(i)
        vecs.append(vec)
        id_map[i] = prod

    temp_index.add_with_ids(np.array(vecs, dtype="float32"), np.array(temp_ids, dtype="int64"))
    D, I = temp_index.search(np.array([qvec], dtype="float32"), k)

    return [id_map[i] for i in I[0] if i in id_map]

# -----------------------------
# 6. Chatbot Reply
# -----------------------------
def chatbot_reply(user_message, index, ids, prod_map, k: int = 5):
    recs = hybrid_search(user_message, index, ids, prod_map, k)

    context=vector_utlis.search(query=user_message, k=3)
    print("Context from vectorstore:", context) 
    if not recs:
        return {"question": user_message, "answer": "Sorry, I couldn't find any products matching your request."}

    context = "\n".join(
        [
            f"- {p.get('title','')} | Brand: {p.get('brand','N/A')} | Category: {p.get('category','N/A')} | "
            f"Price: ${p.get('price','?')} | Rating: {p.get('rating','?')} | Stock: {p.get('stock','?')}"
            for p in recs
        ]
    )

    prompt = f"""
    You are a product Q&A assistant. 
    The user asked: "{user_message}"

    Product data:
    {context}

    ❗ Returlp;.n ONLY a JSON object in this format:
    {{
      "question": "{user_message}",
      "answer": "<short, direct answer with no explanation>"
    }}
    """

    model = genai.GenerativeModel("gemini-2.5-flash")
    try:
        response = model.generate_content(prompt)
        # extract JSON safely
        match = re.search(r'\{.*\}', response.text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        else:
            return {"question": user_message, "answer": response.text.strip()}
    except Exception as e:
        print("⚠️ Gemini error:", e)
        return {"question": user_message, "answer": "Sorry, I had trouble processing your request."}

# -----------------------------
# 7. FastAPI Setup
# -----------------------------
index, ids, prod_map = None, None, None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global index, ids, prod_map
    print("📦 Fetching products...")
    products = fetch_products(limit=20)

    print("🔎 Building FAISS index...")
    index, ids, prod_map = build_faiss_index(products)
    print("✅ FAISS index ready!")

    yield

app = FastAPI(title="Shopping Assistant Bot", lifespan=lifespan)

# Enable CORS for frontend calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict to frontend domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    global index, ids, prod_map
    if not index:
        raise HTTPException(status_code=500, detail="Index not loaded")

    result = chatbot_reply(request.question, index, ids, prod_map)
    return result

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run("index:app", host="127.0.0.1", port=8000, reload=True)
