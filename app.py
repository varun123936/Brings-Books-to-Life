"""Streamlit chat UI for Bring Books to Life.

Run:  streamlit run app.py
Needs GROQ_API_KEY in the environment / .env (free Groq key).
"""
from io import BytesIO

import streamlit as st

from docx import Document as DocxDocument
from pypdf import PdfReader

from agent import BookChat
from personas import PERSONAS, DEFAULT


def read_upload(file) -> str:
    """Turn an uploaded .txt, .pdf or .docx file into plain text."""
    name = file.name.lower()
    data = file.getvalue()
    if name.endswith(".pdf"):
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        doc = DocxDocument(BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    return data.decode("utf-8", "ignore")


st.set_page_config(page_title="Bring Books to Life", page_icon="🎭", layout="centered")
st.title("🎭 Bring Books to Life")
st.caption("Chat with a character from a book. They stay in character, answer from the text, and remember you.")

with st.sidebar:
    uploaded = st.file_uploader("Upload your own book (.txt, .pdf, .docx)", type=["txt", "pdf", "docx"])
    key = DEFAULT
    if uploaded:
        st.info("You'll chat with The Storyteller, based on your book. Click 'Start / reset conversation' to begin. Remove the file to go back to Sherlock Holmes.")
    else:
        key = st.selectbox("Character", list(PERSONAS), format_func=lambda k: PERSONAS[k].name,
                           index=list(PERSONAS).index(DEFAULT))
    if st.button("Start / reset conversation", type="primary"):
        src = read_upload(uploaded) if uploaded else None
        if uploaded and not src.strip():
            st.error("No readable text found in this file. Scanned PDFs (images) are not supported.")
        else:
            st.session_state.chat = BookChat(key, source_text=src)
            st.session_state.history = []

if "chat" not in st.session_state:
    st.session_state.chat = BookChat(DEFAULT)
    st.session_state.history = []

for entry in st.session_state.history:
    role, text = entry[:2]
    tool_used = entry[2] if len(entry) > 2 else None
    with st.chat_message(role):
        if role == "assistant" and tool_used is not None:
            status = "🔎 Searched the source document" if tool_used else "💬 Answered without source search"
            st.caption(status)
        st.write(text)

if prompt := st.chat_input(f"Say something to {st.session_state.chat.persona.name}…"):
    st.session_state.history.append(("user", prompt))
    st.chat_message("user").write(prompt)
    with st.chat_message("assistant"):
        with st.spinner("thinking in character…"):
            reply = st.session_state.chat.say(prompt)
        status = (
            "🔎 Searched the source document"
            if st.session_state.chat.last_tool_used
            else "💬 Answered without source search"
        )
        st.caption(status)
        st.write(reply)
    st.session_state.history.append(
        ("assistant", reply, st.session_state.chat.last_tool_used)
    )
