
import streamlit as st
import chromadb
import ollama

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="My Local RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------
# CONNECT TO CHROMADB
# -----------------------------

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="it_book"
)

# -----------------------------
# SIDEBAR
# -----------------------------

with st.sidebar:
    st.title("🤖 Local RAG Bot")

    st.caption("Your personal AI document assistant")

    st.divider()

    st.success("Ollama: Connected")
    st.success("ChromaDB: Connected")

    st.write("**AI Model:** llama3.2:3b")
    st.write("**Embedding:** nomic-embed-text")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("100% Local AI • No API Key")


# -----------------------------
# CHAT HISTORY
# -----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# -----------------------------
# CHATBOT HEADER
# -----------------------------

st.title("💬 Ask Your Documents")

st.write(
    "Ask questions about your uploaded IT book. "
    "Your answers are generated locally using Ollama."
)

st.divider()


# -----------------------------
# DISPLAY OLD MESSAGES
# -----------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# -----------------------------
# USER INPUT
# -----------------------------

question = st.chat_input(
    "Ask something about your IT book..."
)


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):

        with st.spinner("Searching your documents..."):

            try:
                # Create question embedding
                response = ollama.embeddings(
                    model="nomic-embed-text",
                    prompt=question
                )

                question_embedding = response["embedding"]

                # Retrieve relevant chunks
                results = collection.query(
                    query_embeddings=[question_embedding],
                    n_results=min(3, collection.count())
                )

                documents = results["documents"][0]

                context = "\n\n".join(documents)

                # Prepare prompt
                prompt = f"""
You are a helpful document assistant.

Answer the question using only the information
available in the provided document context.

If the answer is not present in the context,
say: "Sorry, this information is not available
in your uploaded document."

Do not invent facts.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

                # Generate AI answer
                answer = ollama.chat(
                    model="llama3.2:3b",
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                )

                final_answer = answer["message"]["content"]

                st.markdown(final_answer)

                # Save answer
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_answer
                })

                # Show retrieved sources
                with st.expander("📚 View retrieved document chunks"):
                    for i, doc in enumerate(documents):
                        st.write(f"**Source {i+1}**")
                        st.write(doc)
                        st.divider()

            except Exception as e:
                st.error(f"Something went wrong: {e}")
