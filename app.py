"""Streamlit UI for the CA Document AI Assistant."""

import streamlit as st
from chatbot import ask_question
from pathlib import Path


# Base folder matching your ingest.py script
BASE_DOCUMENT_FOLDER = Path(r"D:\ca document ai\document")

st.set_page_config(page_title="CA Document Upload", page_icon="📄")
st.title("📄 CA Document AI — Upload Portal")

# 1. Choose or create a category subfolder (maps to metadata["category"])
existing_categories = [
    f.name for f in BASE_DOCUMENT_FOLDER.iterdir() if f.is_dir()
] if BASE_DOCUMENT_FOLDER.exists() else []

if not existing_categories:
  existing_categories = ["income_tax", "gst", "audit", "corporate_law"]

category_choice = st.selectbox(
    "Select Document Category",
    options=existing_categories + ["+ Create new category..."],
)

if category_choice == "+ Create new category...":
  category = (
      st.text_input("Enter new folder name (e.g., tds_returns)")
      .strip()
      .lower()
      .replace(" ", "_")
  )
else:
  category = category_choice

# 2. File uploader widget (supports multiple PDFs at once)
uploaded_files = st.file_uploader(
    "Upload PDF Documents", type=["pdf"], accept_multiple_files=True
)

# 3. Save uploaded files to D:\ca document ai\document\<category>\
if st.button("Save to Document Folder", type="primary"):
  if not category:
    st.error("Please enter a valid category folder name.")
  elif not uploaded_files:
    st.warning("Please select at least one PDF file to upload.")
  else:
    target_folder = BASE_DOCUMENT_FOLDER / category
    target_folder.mkdir(parents=True, exist_ok=True)

    for uploaded_file in uploaded_files:
      save_path = target_folder / uploaded_file.name
      with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
      st.success(f"Saved: `{save_path}`")

def _render_sources(sources) -> None:
    """Render retrieved document references in expandable panels."""
    if not sources:
        return
    st.subheader("📄 Document References")
    for i, doc in enumerate(sources, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        with st.expander(f"Source {i}: {source} | Page {page}"):
            st.write(doc.page_content)


st.set_page_config(
    page_title="CA Document AI",
    page_icon="📚",
    layout="wide",
)

st.title("📚 CA Document AI Assistant")
st.caption("AI-powered Income Tax and GST document research")
st.info("Ask questions based on your uploaded and indexed CA documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            _render_sources(message.get("sources", []))

question = st.chat_input("Ask a GST or Income Tax question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                answer, sources = ask_question(question)
        except Exception as exc:
            st.error(f"Failed to generate an answer: {exc}")
        else:
            st.markdown(answer)
            _render_sources(sources)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
            )

st.divider()
st.caption(
    "For professional research assistance only. "
    "Verify applicable law and amendments before relying on any answer."
)
