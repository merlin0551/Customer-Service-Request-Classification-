import os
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
    "best_model"
)

MAX_LENGTH = 128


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

def predict_text(text):

    inputs = tokenizer(
        text,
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

    confidence, predicted_id = torch.max(
        probabilities,
        dim=1
    )

    predicted_id = predicted_id.item()

    confidence = confidence.item()

    predicted_category = label_mapping[
        str(predicted_id)
    ]

    return (
        predicted_category,
        confidence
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

predicted_category, confidence = predict_text(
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

print("\n" + "=" * 60)