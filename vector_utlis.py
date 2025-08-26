# file: vectorstore_utils.py
import os
import pickle
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document


# ==========================
# File paths
# ==========================
ID_TO_TEXT_PKL = "id_to_text.pkl"
FAISS_INDEX_PATH = "faiss_langchain.index"

# ==========================
# Embeddings (singleton-style)
# ==========================
_embeddings = None
def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _embeddings

# ==========================
# Load Documents
# ==========================
def load_documents() -> List[Document]:
    """Load id_to_text.pkl into LangChain Documents."""
    if os.path.exists(ID_TO_TEXT_PKL):
        with open(ID_TO_TEXT_PKL, "rb") as f:
            id_to_text = pickle.load(f)
    else:
        id_to_text = {}
    return [
        Document(page_content=text, metadata={"id": id_})
        for id_, text in id_to_text.items()
    ]

# ==========================
# Vectorstore load/create
# ==========================
def get_vectorstore():
    """Load existing FAISS vectorstore or create a new one."""
    embeddings = get_embeddings()
    docs = load_documents()

    if os.path.exists(FAISS_INDEX_PATH):
        vs = FAISS.load_local(
            FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )
        print("📂 Loaded existing FAISS vectorstore")
    else:
        vs = FAISS.from_documents(docs, embeddings)
        vs.save_local(FAISS_INDEX_PATH)
        print("🆕 Created new FAISS vectorstore and saved")
    return vs

# ==========================
# Query helper
# ==========================
def search(query: str, k: int = 3) -> List[Document]:
    """Perform similarity search and return top-k documents."""
    vs = get_vectorstore()
    return vs.similarity_search(query, k=k)


# ==========================
# Example run (only if executed directly)
# ==========================
if __name__ == "__main__":
    query_text = "Eyeshadow Palette with Mirror"
    results = search(query_text, k=2)

    print("🔍 Query:", query_text)
    for i, doc in enumerate(results, start=1):
        print(f"Result {i}: {doc.page_content}")
