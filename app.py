
import chromadb
import ollama

# STEP 1: Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="it_book")

print("Local RAG Chatbot Started!")

# STEP 2: Ask user question
question = input("\nAsk your question: ")

# STEP 3: Create question embedding
response = ollama.embeddings(
    model="nomic-embed-text",
    prompt=question
)

question_embedding = response["embedding"]

# STEP 4: Retrieve relevant chunks
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

# STEP 5: Prepare context
documents = results["documents"][0]

context = "\n\n".join(documents)

# STEP 6: Send context to Llama AI
prompt = f"""
You are a helpful assistant.

Answer the user's question using ONLY the
information provided in the context.

If the answer is not available in the context,
clearly say that the information is not available
in the provided document.

Context:
{context}

User Question:
{question}

Answer:
"""

# STEP 7: Generate final answer
answer = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

# STEP 8: Display answer
print("\nAI Answer:\n")

print(answer["message"]["content"])

print("\n--------------------------")
print("Answer generated using Local RAG!")
