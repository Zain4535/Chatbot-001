import streamlit as st
from rag import build_vectorstore
from langchain_huggingface import HuggingFaceEndpoint
from langchain_classic.chains import RetrievalQA
import os

os.environ["HUGGINGFACEHUB_API_TOKEN"] = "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"

st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("📄 PDF Chatbot (Zain's Version)")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")

    vectorstore = build_vectorstore("temp.pdf")

    llm = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.2",
        temperature=0.2,
        max_new_tokens=300
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        chain_type="stuff"
    )

    query = st.text_input("Ask a question from the PDF:")

    if query:
        with st.spinner("Thinking..."):
            result = qa_chain.invoke(query)
        st.markdown("### Answer:")
        st.write(result["result"])
