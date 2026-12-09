"""
ISOM5160 Homework 3 — Web-Attack Request & Log Classifier App
Course: ISOM5160-L3 Python Programming for Business Applications, Fall 2026 (PG ICSM)

Loads the fine-tuned web-attack classification model from Hugging Face Hub,
accepts HTTP requests, URLs, query strings, or log-like text, and returns a
human-readable label (benign or payload) with a percentage confidence score.

Note: This application is a teaching prototype, not a production security control.
"""

import os
import streamlit as st
from transformers import pipeline

# Module-level constants
PATCH_NUMBER = "Patch v1"
MODEL_ID = "KyleLeung/web_attack_finetuned"
STUDENT_ID = "21387621"
MAX_CHARS = 2000
MAX_TOKENS = 96
PROTOTYPE_NOTE = (
    "This application is a teaching prototype, not a production security control."
)

LABEL_MAP = {
    "0": "benign",
    "benign": "benign",
    "normal": "benign",
    "legit": "benign",
    "legitimate": "benign",
    "label_0": "benign",
    "1": "payload",
    "payload": "payload",
    "attack": "payload",
    "malicious": "payload",
    "label_1": "payload",
}

SAMPLE_REQUESTS = {
    "Custom input": "",
    "Benign request": "GET /products.php?category=books HTTP/1.1",
    "SQL injection payload": "GET /login.php?user=admin' OR '1'='1'-- HTTP/1.1",
    "XSS payload": "GET /search?q=<img src=x onerror=alert(1)> HTTP/1.1",
}


def get_hf_token():
    """
    Read HF_TOKEN from Streamlit secrets or environment variables if set.

    Returns:
        str or None: Hugging Face access token, or None if not set.
    """
    try:
        if "HF_TOKEN" in st.secrets and st.secrets["HF_TOKEN"]:
            return str(st.secrets["HF_TOKEN"]).strip()
    except Exception:
        pass

    token = os.environ.get("HF_TOKEN")
    if token:
        return token.strip()
    return None


def map_label(raw_label):
    """
    Map a raw model label to a standardized display label ('benign' or 'payload').

    Parameters:
        raw_label (str or int): Raw label returned by the model pipeline.

    Returns:
        str: Standardized label ('benign' or 'payload').
    """
    key = str(raw_label).strip().lower()
    return LABEL_MAP.get(key, key)


def prepare_text(raw_text, max_chars=MAX_CHARS):
    """
    Validate and truncate overly long input text so the app does not crash.

    Parameters:
        raw_text (str): Raw request or log-like text entered by the user.
        max_chars (int): Maximum character length allowed before truncation.

    Returns:
        tuple: (cleaned_text, was_truncated)
    """
    if not isinstance(raw_text, str):
        return "", False

    cleaned = raw_text.strip()
    if not cleaned:
        return "", False

    if len(cleaned) > max_chars:
        return cleaned[:max_chars], True

    return cleaned, False


@st.cache_resource
def load_model(token):
    """
    Load the fine-tuned web-attack classification model once and cache it.

    Parameters:
        token (str or None): Hugging Face access token if available.

    Returns:
        Pipeline or None: Loaded transformers pipeline, or None on error.
    """
    try:
        classifier = pipeline(
            "text-classification",
            model=MODEL_ID,
            tokenizer=MODEL_ID,
            token=token,
            device="cpu",
            truncation=True,
            max_length=MAX_TOKENS,
            model_kwargs={"low_cpu_mem_usage": False},
        )
        return classifier
    except Exception as err:
        st.error(f"Error loading model: {err}")
        return None


def classify_text(classifier, text):
    """
    Classify one request or log string and return (display_label, confidence_score).

    Parameters:
        classifier (Pipeline): Loaded Hugging Face text-classification pipeline.
        text (str): Non-empty request or log-like text.

    Returns:
        tuple: (display_label, confidence_float)
    """
    cleaned, _ = prepare_text(text, MAX_CHARS)
    result = classifier(cleaned, truncation=True, max_length=MAX_TOKENS)[0]
    display_label = map_label(result["label"])
    score = float(result["score"])
    return display_label, score


def display_result(label, score):
    """
    Display a color-coded, plain-English classification result with an
    actionable recommendation for non-technical readers.

    Parameters:
        label (str): Standardized prediction ('benign' or 'payload').
        score (float): Confidence score between 0.0 and 1.0.

    Returns:
        None
    """
    confidence_pct = f"{score:.2%}"

    if label == "payload":
        st.error(
            f"🚨 **DANGER — Potential Web Attack Detected (Payload)**\n\n"
            f"**Confidence:** {confidence_pct}\n\n"
            f"**Recommended action:** Treat this request as suspicious. "
            f"Do not execute it directly; review the source or escalate to IT security."
        )
    else:
        st.success(
            f"✅ **SAFE — Normal Request (Benign)**\n\n"
            f"**Confidence:** {confidence_pct}\n\n"
            f"**Recommended action:** No obvious web-attack pattern was detected. "
            f"Normal handling applies."
        )

    col1, col2 = st.columns(2)
    col1.metric("Predicted Class", label.capitalize())
    col2.metric("Confidence", confidence_pct)
    st.progress(min(max(score, 0.0), 1.0))
    
def main():
    st.title("ISOM5160")
    st.write("Homework 3 — Web Attack Detection Fine Tuning")
    st.write(f"Patch: {PATCH_NUMBER}")
    st.write(f"Student ID: {STUDENT_ID}")
    st.write(f"Model: {MODEL_ID}")
    st.info(PROTOTYPE_NOTE)

    hf_token = get_hf_token()
    if hf_token:
        st.caption("HF_TOKEN loaded from secrets.")
    else:
        st.caption("No HF_TOKEN set; loading public Hub model.")

    classifier = load_model(hf_token)

    preset_choice = st.selectbox(
        "Sample request / log entry",
        options=list(SAMPLE_REQUESTS.keys()),
    )

    request_text = st.text_area(
        "HTTP request line, query string, URL path, or log entry",
        value=SAMPLE_REQUESTS[preset_choice],
        height=140,
        placeholder="Example: GET /login.php?id=1' OR 1=1-- HTTP/1.1",
    )

    if st.button("Classify Request"):
        cleaned_text, was_truncated = prepare_text(request_text, MAX_CHARS)
        if not cleaned_text:
            st.warning("Please enter request or log-like text before classifying.")
        elif classifier is None:
            st.error("Model is not available. Check your Hub repository and settings.")
        else:
            if was_truncated:
                st.warning(
                    f"Input exceeded {MAX_CHARS} characters and was truncated before classification."
                )
            try:
                label, score = classify_text(classifier, cleaned_text)
                display_result(label, score)
            except Exception as err:
                st.error(f"Error running classification: {err}")


if __name__ == "__main__":
    main()