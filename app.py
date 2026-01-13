import os
import streamlit as st

from rag import build_or_load_vectorstore, answer_question_with_rag

st.set_page_config(page_title="Chatbot - AI na FER-u")

st.title("Chatbot za FER pravilnik o korištenju AI-ja")
st.caption("Odgovara isključivo na temelju pravilnika.")

if "OPENAI_API_KEY" in st.secrets:
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

@st.cache_resource
def get_vs():
    return build_or_load_vectorstore()

vectorstore = get_vs()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Bok! Postavi pitanje o pravilniku..."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_query = st.chat_input("Upiši pitanje...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Tražim u pravilniku..."):
            answer, sources = answer_question_with_rag(user_query, vectorstore, k=3)

        st.markdown(answer)

        if sources:
            with st.expander("Izvori"):
                st.text(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer})
