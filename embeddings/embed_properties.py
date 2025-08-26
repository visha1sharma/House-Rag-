import os
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import GooglePalmEmbeddings
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatGooglePalm

# --- Load Dataset ---
df = pd.read_csv("data/house_data.csv")  # Make sure this path is correct

# --- Combine all fields into one text column for embedding ---
df["text"] = df.apply(
    lambda row: f"{row['description']}. Location: {row['location']}. "
                f"Price: {row['price']}. Bedrooms: {row['bedrooms']}. "
                f"Bathrooms: {row['bathrooms']}. Type: {row['type']}",
    axis=1
)

# --- Create Embeddings ---
embeddings = GooglePalmEmbeddings(api_key=os.environ.get("GOOGLE_API_KEY"))

# --- Create FAISS Vector Store ---
vector_store = FAISS.from_texts(df["text"].tolist(), embeddings)

# --- Create RetrievalQA Chain ---
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
chat_model = ChatGooglePalm(model_name="chat-bison-001", api_key=os.environ.get("GOOGLE_API_KEY"))

qa_chain = RetrievalQA.from_chain_type(
    llm=chat_model,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# --- Chat Loop ---
print("Welcome to House RAG Agent! Type 'exit' to quit.")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    result = qa_chain.run(user_input)
    print("Bot:", result)
