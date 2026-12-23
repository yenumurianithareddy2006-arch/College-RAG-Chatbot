


import os
import streamlit as st

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# Step 1: Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# Step 2: Streamlit page configuration
st.set_page_config(
    page_title="College FAQ Chatbot",
    page_icon="🎓",
    layout="centered"
)


# Step 3: Chatbot title
st.title("🎓 College FAQ Chatbot")

st.write(
    "Welcome! Ask any question about our college. "
    "I am here to help you."
)


# Step 4: Check API key
if not GROQ_API_KEY:
    st.error("Groq API key not found. Please check your .env file.")
    st.stop()


# Step 5: Load RAG components only once
@st.cache_resource
def load_rag_components():

    # Load college information
    loader = TextLoader(
        "data/college_info.txt",
        encoding="utf-8"
    )

    documents = loader.load()

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    # Generate embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS vector database
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Create retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2}
    )

    # Initialize Groq AI model
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_tokens=300
    )

    return retriever, llm


# Step 6: Load chatbot components
with st.spinner("Loading college information..."):
    try:
        retriever, llm = load_rag_components()

    except Exception as e:
        st.error(f"Error loading chatbot: {e}")
        st.stop()


# Step 7: Initialize chat history
if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 Welcome to the College FAQ Chatbot.\n\n"
                "Ask me anything about our college, such as "
                "courses, admissions, facilities, and timings."
            )
        }
    ]


# Step 8: Sidebar
st.sidebar.title("🎓 College FAQ Chatbot")

st.sidebar.write("Ask questions about our college.")

if st.sidebar.button("🗑️ Clear Chat"):

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 Welcome to the College FAQ Chatbot. "
                "How can I help you?"
            )
        }
    ]

    st.rerun()


# Step 9: Display previous chat messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# Step 10: Accept student question
question = st.chat_input(
    "Ask your college-related question..."
)


if question:

    # Display student question
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.write(question)


    # Step 11: Retrieve relevant college information
    with st.chat_message("assistant"):

        with st.spinner("Finding the answer..."):

            try:

                results = retriever.invoke(question)

                # Combine retrieved information
                context = "\n".join(
                    result.page_content
                    for result in results
                )


                # Step 12: Create prompt
                prompt = f"""
You are a College FAQ Chatbot.

Answer the question using only the given context.

Do not make up any information.

If the answer is not available in the context,
clearly say that the information is not available.

Context:
{context}

Question:
{question}

Answer:
"""


                # Step 13: Generate chatbot answer
                response = llm.invoke(prompt)

                answer = response.content


            except Exception as e:

                answer = f"Error generating answer: {e}"


        # Display chatbot answer
        st.write(answer)


    # Step 14: Save answer in chat history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )
