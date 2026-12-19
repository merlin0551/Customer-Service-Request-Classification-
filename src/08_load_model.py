import torch
from transformers import AutoModelForSequenceClassification

MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 48

print("=" * 60)
print("LOADING DISTILBERT MODEL")
print("=" * 60)

# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nDevice:")
print(device)

# Load pretrained DistilBERT with a classification head
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS
)

# Move model to device
model = model.to(device)

print("\nModel loaded successfully.")
print("Model:", MODEL_NAME)
print("Number of labels:", NUM_LABELS)

# Count parameters
total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nTotal parameters:")
print(f"{total_parameters:,}")

print("\nTrainable parameters:")
print(f"{trainable_parameters:,}")

# Check classification layer
print("\nClassification layer:")
print(model.classifier)

print("\n" + "=" * 60)
print("DISTILBERT MODEL LOADING COMPLETE")
print("=" * 60)