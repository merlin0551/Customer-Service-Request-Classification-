import os
import re
import json

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "best_model_corrected_27"
)

if not os.path.exists(MODEL_DIR):
    MODEL_DIR = os.path.join(
        BASE_DIR,
        "models",
        "best_model"
    )

MAX_LENGTH = 128


def preprocess_text(text):
    text = str(text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("DISTILBERT CUSTOMER SERVICE PREDICTION")
print("=" * 60)

print("\nDevice:")
print(device)


# ============================================================
# LOAD TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR
)

print("\nTokenizer loaded successfully.")


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

mapping_path = os.path.join(
    MODEL_DIR,
    "label_mapping.json"
)

with open(
    mapping_path,
    "r",
    encoding="utf-8"
) as f:

    label_mapping = json.load(f)


print("\nLabel mapping loaded.")

print(
    f"Number of categories: "
    f"{len(label_mapping)}"
)


# ============================================================
# LOAD MODEL
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)

model.eval()

print(
    "\nBest DistilBERT model loaded successfully."
)


# ============================================================
# FUNCTION: PREDICT ONE TEXT
# ============================================================

def predict_text(text, top_k=3):

    cleaned_text = preprocess_text(text)

    inputs = tokenizer(
        cleaned_text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(
            **inputs
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

    top_probs, top_ids = torch.topk(
        probabilities,
        k=min(top_k, probabilities.shape[1]),
        dim=1
    )

    top_predictions = [
        (
            label_mapping[str(idx.item())],
            prob.item()
        )
        for idx, prob in zip(top_ids[0], top_probs[0])
    ]

    predicted_category, confidence = top_predictions[0]

    return (
        predicted_category,
        confidence,
        top_predictions
    )


# ============================================================
# ENTER CUSTOMER REQUEST
# ============================================================

print("\n" + "=" * 60)
print("ENTER CUSTOMER SERVICE REQUEST")
print("=" * 60)

text = input(
    "\nCustomer Request: "
)


# ============================================================
# PREDICT
# ============================================================

predicted_category, confidence, top_predictions = predict_text(
    text
)


# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

print(
    "\nCustomer Request:"
)

print(text)

print(
    "\nPredicted Category:"
)

print(predicted_category)

print(
    "\nConfidence:"
)

print(
    f"{confidence * 100:.2f}%"
)

print("\nTop-3 Predictions:")
for rank, (cat, prob) in enumerate(top_predictions, start=1):
    print(f"  {rank}. {cat} - {prob * 100:.2f}%")

print("\n" + "=" * 60)