import os
import re
from typing import List, Tuple

import httpx
import streamlit as st
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# -------------------------------------------------------------------
# Guardrails: PII + Profanity
# -------------------------------------------------------------------

EMAIL_REGEX = r"[a-zA-Z0-9.\-_]+@[a-zA-Z0-9\-_]+\.[a-zA-Z0-9\-.]+"
PHONE_REGEX = r"\b\d{10,}\b"
PROFANITY_LIST = ["damn", "shit", "fuck"]


def detect_pii(text: str):
    issues = []
    if re.search(EMAIL_REGEX, text):
        issues.append("Possible email address detected.")
    if re.search(PHONE_REGEX, text):
        issues.append("Possible phone number detected.")
    return issues


def detect_profanity(text: str):
    lowered = text.lower()
    found = [p for p in PROFANITY_LIST if p in lowered]
    return [f"Profanity detected: {', '.join(found)}"] if found else []


# -------------------------------------------------------------------
# Output Schema Wrapper
# -------------------------------------------------------------------

class GuardedResponse(BaseModel):
    answer: str
    safety_notes: str


def apply_output_schema(raw_text: str) -> Tuple[bool, str]:
    try:
        obj = GuardedResponse(
            answer=raw_text,
            safety_notes="Checked by basic guardrails."
        )
        return True, f"{obj.answer}\n\n[Safety Notes: {obj.safety_notes}]"
    except ValidationError as e:
        return False, f"Schema failed: {e}"


# -------------------------------------------------------------------
# LLM Call
# -------------------------------------------------------------------

def call_llm(api_key, base_url, model_name, messages):
    client = httpx.Client(verify=False)

    llm = ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model_name,
        http_client=client,
        temperature=0.4,
    )

    try:
        response = llm.invoke(messages)
        return response.content

    except Exception as e:
        error = str(e)

        # Azure content filter
        if "content_filter" in error or "ResponsibleAIPolicyViolation" in error:
            return (
                "⚠️ I can’t help with that request because it may involve unsafe or restricted content.\n"
                "Please ask something safe or rephrase your question."
            )

        return f"[LLM Error] {error}"


# -------------------------------------------------------------------
# Streamlit UI
# -------------------------------------------------------------------

def main():

    st.set_page_config(page_title="AI Assistant", layout="wide")

    # --- ChatGPT-like CSS ---
    chat_css = """
    <style>

    .chat-container {
        padding: 10px;
        width: 100%;
    }

    .user-msg {
        background-color: #dbeafe;
        padding: 10px 15px;
        border-radius: 10px;
        margin-bottom: 12px;
        width: fit-content;
        max-width: 80%;
        font-size: 16px;
    }

    .ai-msg {
        background-color: #e5e7eb;
        padding: 10px 15px;
        border-radius: 10px;
        margin-bottom: 12px;
        width: fit-content;
        max-width: 80%;
        font-size: 16px;
    }

    </style>
    """
    st.markdown(chat_css, unsafe_allow_html=True)

    st.title("🤖 Universal AI Assistant")
    st.write("Chat naturally — just like ChatGPT, with guardrails included.")

    # ---------------- Sidebar ----------------
    st.sidebar.header("🔐 LLM Connection")

    api_key = st.sidebar.text_input("API Key", type="password", value=os.getenv("API_KEY", ""))
    base_url = st.sidebar.text_input("Base URL", value=os.getenv("BASE_URL", "https://genailab.tcs.in"))
    model_name = st.sidebar.text_input("Model Name", value=os.getenv("MODEL_NAME", "azure_ai/genailab-maas-DeepSeek-V3-0324"))

    st.sidebar.markdown("---")
    enable_pii = st.sidebar.checkbox("PII detection", True)
    enable_profanity = st.sidebar.checkbox("Profanity detection", True)
    enable_schema = st.sidebar.checkbox("Apply output schema", True)

    # ---------------- Chat History ----------------
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Safe input state (fixes Streamlit error)
    if "input_value" not in st.session_state:
        st.session_state.input_value = ""

    st.subheader("💬 Conversation")

    chat_html = "<div class='chat-container'>"

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            chat_html += f"<div class='user-msg'><strong>You:</strong> {msg['content']}</div>"
        else:
            chat_html += f"<div class='ai-msg'><strong>AI:</strong> {msg['content']}</div>"

    chat_html += "</div>"

    st.markdown(chat_html, unsafe_allow_html=True)

    # ---------------- Input box ----------------
    user_query = st.text_area(
        "Your message:",
        value=st.session_state.input_value,
        placeholder="Ask me anything...",
        key="input_box",
        height=80
    )

    if st.button("Send 🚀"):

        # Empty input
        if not user_query.strip():
            st.warning("Please enter a message.")
            return

        # Missing API Key
        if not api_key:
            st.error("API Key required.")
            return

        # ------------- Input Guardrails -------------
        issues = []
        if enable_pii:
            issues.extend(detect_pii(user_query))
        if enable_profanity:
            issues.extend(detect_profanity(user_query))

        if issues:
            st.error("❌ Input Blocked:")
            for i in issues:
                st.write("-", i)
            return

        # Save user message
        st.session_state.chat_history.append({"role": "user", "content": user_query})

        # Build conversation
        messages = [{"role": "system", "content": "You are a helpful and safe AI assistant."}]
        messages.extend(st.session_state.chat_history)

        # LLM Call
        with st.spinner("Thinking..."):
            ai_response = call_llm(api_key, base_url, model_name, messages)

        # Schema
        final_output = ai_response
        if enable_schema:
            ok, processed = apply_output_schema(ai_response)
            final_output = processed if ok else ai_response

        # Add assistant response
        st.session_state.chat_history.append({"role": "assistant", "content": final_output})

        # Clear text box safely
        st.session_state.input_value = ""

        st.rerun()


if __name__ == "__main__":
    main()
