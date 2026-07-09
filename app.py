import asyncio
import os
import tempfile

import streamlit as st

# Streamlit Community Cloud only exposes secrets via st.secrets, not the
# process environment, but langchain/huggingface_hub read API keys from
# os.environ - bridge them across when a secrets.toml is configured.
try:
    for _key in ("MISTRAL_API_KEY", "HUGGINGFACEHUB_API_TOKEN"):
        if _key in st.secrets:
            os.environ[_key] = st.secrets[_key]
except FileNotFoundError:
    pass

from config_entity.config import load_config
from main import ingestion, retrival, generation


st.set_page_config(page_title="Study Material Q&A")
st.title("📚 Study Material Q&A")

config = load_config()

# ------------------------------------------------------------
# s-1: User Uploads Study Material
# ------------------------------------------------------------
uploaded_files = st.file_uploader(
    "Upload your study material (PDF or DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True,
)

if uploaded_files:
    if st.button("Process Documents"):
        with st.spinner("Loading, chunking and embedding documents..."):
            # save the uploaded files to disk since the loader needs filepaths
            filepaths = []
            for uploaded_file in uploaded_files:
                suffix = os.path.splitext(uploaded_file.name)[1].lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.read())
                    filepaths.append(tmp.name)

            chunks = asyncio.run(ingestion(config, filepaths))

            if not chunks:
                st.error("Failed to load/chunk the documents. Check the terminal logs.")
            else:
                retriver = asyncio.run(retrival(config, chunks))

                if not retriver:
                    st.error("Failed to build the retriever. Check the terminal logs.")
                else:
                    st.session_state["retriver"] = retriver
                    st.success(
                        f"{len(uploaded_files)} document(s) processed into {len(chunks)} chunks. Ready for questions!"
                    )

# ------------------------------------------------------------
# s-6 -> s-10: User asks a Question -> Answer
# ------------------------------------------------------------
if "retriver" in st.session_state:
    query = st.text_input("Ask a question about the document")

    if st.button("Ask") and query.strip():
        with st.spinner("Thinking..."):
            answer = asyncio.run(generation(config, st.session_state["retriver"], query.strip().lower()))

        if not answer:
            st.error("Could not generate an answer. Check the terminal logs.")
        else:
            st.markdown("### Answer")
            st.write(answer)
else:
    st.info("Upload and process a document to start asking questions.")