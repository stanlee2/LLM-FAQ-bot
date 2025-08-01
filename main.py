from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import Chroma
from transformers import pipeline
import streamlit as st

loader = TextLoader("faq wfpm.txt")
docs = loader.load()
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(docs)

# Embeddings using sentence-transformers
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embedding_model)

# Step 3: Create Chroma vector store
#vectorstore = Chroma.from_documents(
    #documents=chunks,
    #embedding=embedding_model,
    #persist_directory="chroma_db"  # Optional for persistence
#)

# Load Hugging Face LLM using pipeline
hf_pipelines = {
    "Text2Text Generation": pipeline("text2text-generation", model="google/flan-t5-base"),
    "Text Generation": pipeline("text-generation", model="gpt2"),
    "Summarization": pipeline("summarization", model="facebook/bart-large-cnn"),
}

# Wrap all with LangChain's HuggingFacePipeline
llm_wrapped_pipelines = {
    task: HuggingFacePipeline(pipeline=pipe)
    for task, pipe in hf_pipelines.items()
}

# Wrap all with LangChain's HuggingFacePipeline
llm_wrapped_pipelines = {
    task: HuggingFacePipeline(pipeline=pipe)
    for task, pipe in hf_pipelines.items()
}

retriever = vectorstore.as_retriever()

qa_chain = RetrievalQA.from_chain_type(
    llm=llm_wrapped_pipelines["Text2Text Generation"],  # could be switched later
    retriever=retriever
)

st.title("🤖 Smart Multi-Task Chatbot")

task_choice = st.selectbox(
    "Choose task type:",
    ["FAQ Retrieval", "Text2Text Generation", "Text Generation", "Summarization"]
)

user_input = st.text_area("Enter your input text or question:")

if st.button("Run"):
    if not user_input.strip():
        st.warning("Please enter some text.")
    elif task_choice == "FAQ Retrieval":
        answer = qa_chain.run(user_input)
        st.write("📄 Answer:", answer)
    elif task_choice in llm_wrapped_pipelines:
        result = llm_wrapped_pipelines[task_choice](user_input)
        # Extract correct key
        if isinstance(result, list):
            result = result[0]
        output = result.get("generated_text") or result.get("summary_text") or str(result)
        st.write("🧠 Output:", output)
    else:
        st.warning("Unsupported task selected.")
