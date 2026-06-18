import asyncio
import tempfile

import streamlit as st

from config_entity.config import load_config
from main import ingestion, retrival, generation


st.set_page_config(page_title="Study Material Q&A")
st.title("📚 Study Material Q&A")

config = load_config()

# ------------------------------------------------------------
# s-1: User Uploads Study Material
# ------------------------------------------------------------
uploaded_file = st.file_uploader("Upload your study material (PDF)", type=["pdf"])

if uploaded_file is not None:
    if st.button("Process Document"):
        with st.spinner("Loading, chunking and embedding document..."):
            # save the uploaded file to disk since the loader needs a filepath
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                config.document.filepath = tmp.name

            chunks = asyncio.run(ingestion(config))

            if not chunks:
                st.error("Failed to load/chunk the document. Check the terminal logs.")
            else:
                retriver = asyncio.run(retrival(config, chunks))

                if not retriver:
                    st.error("Failed to build the retriever. Check the terminal logs.")
                else:
                    st.session_state["retriver"] = retriver
                    st.success(f"Document processed into {len(chunks)} chunks. Ready for questions!")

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