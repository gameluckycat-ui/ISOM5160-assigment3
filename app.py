"""
ISOM5160 Homework 3 — Web-Attack Request & Log Classifier App
Course: ISOM5160-L3 Python Programming for Business Applications, Fall 2026 (PG ICSM)

Loads the fine-tuned web-attack classification model from Hugging Face Hub,
classifies HTTP requests, URLs, query strings, or log-like text into
benign or payload, and allows testing on a sample of validation rows.

Note: This application is a teaching prototype, not a production security control.
"""

import os
import pandas as pd
import streamlit as st
from datasets import load_dataset
from transformers import pipeline

# Module-level constants
PATCH_NUMBER = "Patch v1"
DATASET_ID = "YangYang-Research/web-attack-detection"
MODEL_ID = "KyleLeung/web_attack_finetuned"
STUDENT_ID = "21387621"
SPLIT_SEED = 42
VAL_START_IDX = 10000
N_VAL_SAMPLES = 20
MAX_CHARS = 2000
MAX_TOKENS = 96
PROTOTYPE_NOTE = (
    "This application is a teaching prototype, not a production security control."
)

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
    Map raw model or dataset labels to standardized display labels ('benign' or 'payload').

    Parameters:
        raw_label (str or int): Raw label value from model or dataset.

    Returns:
        str: Standardized label ('benign' or 'payload').
    """
    text = str(raw_label).strip().lower()
    if text in {"0", "benign", "normal", "legit", "legitimate", "label_0"}:
        return "benign"
    if text in {"1", "payload", "attack", "malicious", "label_1"}:
        return "payload"
    return text


def prepare_text(raw_text, max_chars=MAX_CHARS):
    """
    Clean user text and truncate overly long inputs safely.

    Parameters:
        raw_text (str): Raw request or log-like input text.
        max_chars (int): Maximum character length before truncation.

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
        token (str or None): Hugging Face token if needed.

    Returns:
        Pipeline or None: Loaded transformers pipeline, or None if loading fails.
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


@st.cache_data
def load_validation_samples(start_idx=VAL_START_IDX, n_samples=N_VAL_SAMPLES, seed=SPLIT_SEED):
    """
    Load a slice of validation rows from YangYang-Research/web-attack-detection.

    Parameters:
        start_idx (int): Starting index after shuffling.
        n_samples (int): Number of validation rows to return.
        seed (int): Random seed used to shuffle the dataset.

    Returns:
        tuple: (texts_list, labels_list)
    """
    raw = load_dataset(DATASET_ID, split="train")
    if "Sentence" in raw.column_names:
        raw = raw.rename_column("Sentence", "text")
    if "Label" in raw.column_names:
        raw = raw.rename_column("Label", "label")

    raw = raw.filter(lambda row: row["text"] is not None and row["label"] is not None)
    shuffled = raw.shuffle(seed=seed)
    end_idx = min(start_idx + n_samples, len(shuffled))
    subset = shuffled.select(range(start_idx, end_idx))

    texts = [str(item) for item in subset["text"]]
    true_labels = [map_label(item) for item in subset["label"]]
    return texts, true_labels


def classify_text(classifier, text):
    """
    Classify one request or log string and return (display_label, confidence_score).

    Parameters:
        classifier (Pipeline): Loaded Hugging Face text-classification pipeline.
        text (str): Non-empty request or log text.

    Returns:
        tuple: (display_label, confidence_float)
    """
    cleaned, _ = prepare_text(text, MAX_CHARS)
    result = classifier(cleaned, truncation=True, max_length=MAX_TOKENS)[0]
    display_label = map_label(result["label"])
    score = float(result["score"])
    return display_label, score


def compute_accuracy(pred_labels, true_labels):
    """
    Compute prediction accuracy between 0.0 and 1.0.

    Parameters:
        pred_labels (list): Predicted labels.
        true_labels (list): Ground-truth labels.

    Returns:
        float: Accuracy ratio.
    """
    if len(pred_labels) == 0:
        return 0.0

    matches = 0
    for idx in range(len(pred_labels)):
        if pred_labels[idx] == true_labels[idx]:
            matches += 1

    return matches / len(pred_labels)


def shorten_text(text, max_words=6):
    """
    Shorten request or log text to the first few words for table display.

    Parameters:
        text (str): Full request or log string.
        max_words (int): Maximum number of words to display.

    Returns:
        str: Shortened text string.
    """
    words = str(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def main():
    """Run the Streamlit web-attack classification interface."""
    print(f"ISOM5160 Homework 3 — Web-Attack App ({PATCH_NUMBER})")

    st.set_page_config(
        page_title="Web-Attack Detector",
        page_icon="🛡️",
        layout="centered",
    )

    st.title("ISOM5160")
    st.write("Homework 3 — Web-Attack Request & Log Classifier")
    st.write(f"Student ID: {STUDENT_ID}")
    st.write(f"Model: {MODEL_ID}")
    st.info(PROTOTYPE_NOTE)

    hf_token = get_hf_token()
    if hf_token:
        st.caption("HF_TOKEN detected.")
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
        height=130,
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
                col1, col2 = st.columns(2)
                col1.metric("Predicted Label", label)
                col2.metric("Confidence Score", f"{score:.2%}")
            except Exception as err:
                st.error(f"Error running classification: {err}")

    st.subheader("Test on validation sample rows")
    st.write(
        "Click the button to run predictions on a sample of validation rows "
        f"from {DATASET_ID}."
    )

    if st.button("Run validation sample test"):
        if classifier is None:
            st.error("Model is not available. Check your Hub repository and settings.")
        else:
            try:
                sample_texts, ground_truth = load_validation_samples()
                rows = []
                pred_labels = []

                for idx in range(len(sample_texts)):
                    text = sample_texts[idx]
                    gt_label = ground_truth[idx]
                    pred_label, conf_score = classify_text(classifier, text)
                    pred_labels.append(pred_label)

                    rows.append({
                        "#": idx + 1,
                        "Text (short)": shorten_text(text),
                        "Ground truth": gt_label,
                        "Prediction": pred_label,
                        "Confidence": f"{conf_score:.2%}",
                        "Match": "Y" if pred_label == gt_label else "N",
                    })

                acc = compute_accuracy(pred_labels, ground_truth)
                st.metric("Sample Accuracy", f"{acc:.2%}")
                df = pd.DataFrame(rows)
                st.dataframe(df, width="stretch", hide_index=True)
            except Exception as err:
                st.error(f"Error running validation sample test: {err}")


if __name__ == "__main__":
    main()