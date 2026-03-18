# frontend/app.py

import streamlit as st
from requests.exceptions import RequestException

from api_client import send_message

# ============================================================
# Configuration
# ============================================================

MAX_INPUT_LENGTH = 2000  # Keep aligned with backend


# ============================================================
# Page Setup
# ============================================================

st.set_page_config(
    page_title="Real-Time AI Support Assistant",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 Real-Time AI Support Assistant")
st.caption("Intent-aware • Retrieval-augmented • SaaS-ready architecture")


# ============================================================
# Session State
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_request_id" not in st.session_state:
    st.session_state.last_request_id = None


# ============================================================
# Input Form
# ============================================================

with st.form("chat_form", clear_on_submit=True):
    user_input = st.text_input(
        "Ask your question",
        max_chars=MAX_INPUT_LENGTH,
        placeholder="e.g., How do I upgrade my billing plan?",
    )
    submitted = st.form_submit_button("Send")


# ============================================================
# Submit Handling
# ============================================================

if submitted:

    if not user_input or not user_input.strip():
        st.warning("Please enter a valid question.")
    else:
        placeholder = st.empty()

        try:
            with placeholder.container():
                st.info("Sending request to backend...")

            data = send_message(user_input.strip())

            answer = data.get("response", "No response returned.")
            request_id = data.get("request_id")

            # Store conversation
            st.session_state.history.append(("You", user_input.strip()))
            st.session_state.history.append(("Assistant", answer))
            st.session_state.last_request_id = request_id

        except RequestException as e:
            st.error("Backend request failed.")
            st.exception(e)

        finally:
            placeholder.empty()


# ============================================================
# Chat History Rendering
# ============================================================

if st.session_state.history:
    st.divider()
    st.subheader("Conversation")

    for speaker, text in st.session_state.history:
        if speaker == "You":
            st.markdown(f"**🧑 You:** {text}")
        else:
            st.markdown(f"**🤖 Assistant:** {text}")

# ============================================================
# Footer Info
# ============================================================

if st.session_state.last_request_id:
    st.divider()
    st.caption(f"Request ID: `{st.session_state.last_request_id}`")
