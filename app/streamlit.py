import streamlit as st
import requests
import os
import time
from app.tools import load_config

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="LangChain RAG Chatbot",
    layout="wide"
)

config = load_config()

st.title(config["streamlit"]["title"])


def check_api_health(max_retries=5, retry_delay=2):
    for attempt in range(max_retries):
        try:
            response = requests.get(f"{API_URL}/health", timeout=5)
            if response.status_code == 200:
                return True
        except requests.exceptions.RequestException:
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
            continue
    return False


if "api_checked" not in st.session_state:
    with st.spinner("Connecting to API..."):
        if check_api_health():
            st.session_state.api_checked = True
        else:
            st.error("Cannot connect to API. Please check if the API service is running.")
            st.stop()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "default_session"

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    role = "user" if isinstance(message, dict) and message.get("role") == "user" else "assistant"
    content = message.get("content", "")

    with st.chat_message(role):
        st.markdown(content)

if prompt := st.chat_input("Ask about LangChain..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat",
                    json={
                        "content": prompt,
                        "thread_id": st.session_state.thread_id
                    },
                    timeout=180
                )
                response.raise_for_status()
                result = response.json()

                response_content = result["content"]
                used_rag = result["use_rag"]

                if used_rag:
                    st.info("RAG was used to answer this question")
                else:
                    st.info("Answered without RAG")

                st.markdown(response_content)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response_content
                })
            except requests.exceptions.RequestException as e:
                st.error(f"Error connecting to API: {str(e)}")
            except Exception as e:
                st.error(f"Error: {str(e)}")
