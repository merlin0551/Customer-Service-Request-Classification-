import os
import json

import pandas as pd
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TRAIN_PATH = os.path.join(
    BASE_DIR,
    "data",
    "train.csv"
)

VALIDATION_PATH = os.path.join(
    BASE_DIR,
    "data",
    "validation.csv"
)

# Separate folder so the previous model is not overwritten
MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "best_model_corrected_27"
)

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 128
BATCH_SIZE = 8

LEARNING_RATE = 2e-5
EPOCHS = 5

NUM_LABELS = 48

WARMUP_RATIO = 0.1


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


print("=" * 60)
print("DISTILBERT FINE-TUNING - CORRECTED DATASET")
print("=" * 60)

print("\nDevice:")
print(device)

print("\nModel:")
print(MODEL_NAME)

print("\nConfiguration:")
print(f"Max length:       {MAX_LENGTH}")
print(f"Batch size:       {BATCH_SIZE}")
print(f"Learning rate:    {LEARNING_RATE}")
print(f"Epochs:            {EPOCHS}")
print(f"Number of labels: {NUM_LABELS}")
print(f"Warm-up ratio:    {WARMUP_RATIO}")

print("\nModel output directory:")
print(MODEL_DIR)


# ============================================================
# LOAD DATA
# ============================================================

train_df = pd.read_csv(
    TRAIN_PATH
)

validation_df = pd.read_csv(
    VALIDATION_PATH
)

print("\nDataset sizes:")
print(f"Training:   {len(train_df)}")
print(f"Validation: {len(validation_df)}")


# ============================================================
# LOAD TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("\nTokenizer loaded successfully.")


# ============================================================
# DATASET
# ============================================================

class CustomerServiceDataset(Dataset):

    def __init__(
        self,
        dataframe,
        tokenizer,
        max_length
    ):

        self.labels = dataframe[
            "label"
        ].tolist()

        texts = dataframe[
            "description"
        ].astype(str).tolist()

        # Tokenize the complete dataset once
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length
        )

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        return {
            "input_ids": torch.tensor(
                self.encodings[
                    "input_ids"
                ][index],
                dtype=torch.long
            ),

            "attention_mask": torch.tensor(
                self.encodings[
                    "attention_mask"
                ][index],
                dtype=torch.long
            ),

            "label": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


# ============================================================
# CREATE DATASETS
# ============================================================

print("\nTokenizing datasets...")

train_dataset = CustomerServiceDataset(
    train_df,
    tokenizer,
    MAX_LENGTH
)

validation_dataset = CustomerServiceDataset(
    validation_df,
    tokenizer,
    MAX_LENGTH
)

print("\nPyTorch datasets created.")


# ============================================================
# CREATE DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nDataLoaders created.")

print(
    f"Training batches:   {len(train_loader)}"
)

print(
    f"Validation batches: {len(validation_loader)}"
)


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

print("\nCalculating class weights...")

labels = train_df[
    "label"
].values

classes = np.array(
    sorted(train_df["label"].unique())
)

balanced_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=labels
)

# Smooth the balanced weights
# using square-root transformation.

class_weights = np.sqrt(
    balanced_weights
)

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32
)

print("\nClass weight range:")

print(
    f"Minimum: {class_weights_tensor.min().item():.4f}"
)

print(
    f"Maximum: {class_weights_tensor.max().item():.4f}"
)


# ============================================================
# LOAD DISTILBERT
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS
)

model.to(device)

print("\nDistilBERT model loaded.")

print(
    f"Number of labels: {NUM_LABELS}"
)


# ============================================================
# LOSS FUNCTION
# ============================================================

loss_function = torch.nn.CrossEntropyLoss(
    weight=class_weights_tensor.to(device)
)

print(
    "\nWeighted Cross-Entropy Loss created."
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

print(
    "\nAdamW optimizer created."
)


# ============================================================
# LEARNING-RATE SCHEDULER
# ============================================================

total_training_steps = (
    len(train_loader) * EPOCHS
)

warmup_steps = int(
    total_training_steps * WARMUP_RATIO
)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_training_steps
)

print("\nLearning-rate scheduler created.")

print(
    f"Total training steps: {total_training_steps}"
)

print(
    f"Warm-up steps:        {warmup_steps}"
)


# ============================================================
# TRAINING
# ============================================================

best_macro_f1 = -1.0


for epoch in range(EPOCHS):

    print("\n" + "=" * 60)

    print(
        f"EPOCH {epoch + 1}/{EPOCHS}"
    )

    print("=" * 60)


    # --------------------------------------------------------
    # TRAINING MODE
    # --------------------------------------------------------

    model.train()

    total_training_loss = 0.0


    for batch_idx, batch in enumerate(
        train_loader
    ):

        input_ids = batch[
            "input_ids"
        ].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        labels = batch[
            "label"
        ].to(device)


        # ----------------------------------------------------
        # CLEAR PREVIOUS GRADIENTS
        # ----------------------------------------------------

        optimizer.zero_grad()


        # ----------------------------------------------------
        # FORWARD PASS
        # ----------------------------------------------------

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits


        # ----------------------------------------------------
        # CALCULATE WEIGHTED LOSS
        # ----------------------------------------------------

        loss = loss_function(
            logits,
            labels
        )


        # ----------------------------------------------------
        # BACKPROPAGATION
        # ----------------------------------------------------

        loss.backward()


        # ----------------------------------------------------
        # GRADIENT CLIPPING
        # ----------------------------------------------------

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )


        # ----------------------------------------------------
        # UPDATE MODEL PARAMETERS
        # ----------------------------------------------------

        optimizer.step()


        # ----------------------------------------------------
        # UPDATE LEARNING RATE
        # ----------------------------------------------------

        scheduler.step()


        total_training_loss += (
            loss.item()
        )


        # ----------------------------------------------------
        # PRINT PROGRESS
        # ----------------------------------------------------

        if (
            (batch_idx + 1) % 100 == 0
        ):

            print(
                f"Batch "
                f"{batch_idx + 1}/"
                f"{len(train_loader)} "
                f"- Loss: "
                f"{loss.item():.4f}"
            )


    # ========================================================
    # AVERAGE TRAINING LOSS
    # ========================================================

    average_training_loss = (
        total_training_loss /
        len(train_loader)
    )

    print(
        "\nAverage training loss:"
    )

    print(
        f"{average_training_loss:.4f}"
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()

    validation_loss = 0.0

    all_labels = []
    all_predictions = []


    with torch.no_grad():

        for batch in validation_loader:

            input_ids = batch[
                "input_ids"
            ].to(device)

            attention_mask = batch[
                "attention_mask"
            ].to(device)

            labels = batch[
                "label"
            ].to(device)


            # ------------------------------------------------
            # FORWARD PASS
            # ------------------------------------------------

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits


            # ------------------------------------------------
            # VALIDATION LOSS
            # ------------------------------------------------

            loss = loss_function(
                logits,
                labels
            )

            validation_loss += (
                loss.item()
            )


            # ------------------------------------------------
            # PREDICTIONS
            # ------------------------------------------------

            predictions = torch.argmax(
                logits,
                dim=1
            )


            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )


    # ========================================================
    # VALIDATION METRICS
    # ========================================================

    average_validation_loss = (
        validation_loss /
        len(validation_loader)
    )

    validation_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    validation_macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    validation_weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )


    print("\nValidation results:")

    print(
        f"Validation loss:        "
        f"{average_validation_loss:.4f}"
    )

    print(
        f"Validation accuracy:    "
        f"{validation_accuracy:.4f}"
    )

    print(
        f"Validation Macro-F1:    "
        f"{validation_macro_f1:.4f}"
    )

    print(
        f"Validation Weighted-F1: "
        f"{validation_weighted_f1:.4f}"
    )


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if (
        validation_macro_f1 >
        best_macro_f1
    ):

        best_macro_f1 = (
            validation_macro_f1
        )


        os.makedirs(
            MODEL_DIR,
            exist_ok=True
        )


        model.save_pretrained(
            MODEL_DIR
        )

        tokenizer.save_pretrained(
            MODEL_DIR
        )


        # ----------------------------------------------------
        # SAVE LABEL MAPPING
        # ----------------------------------------------------

        label_mapping = {}

        for label_id in range(
            NUM_LABELS
        ):

            label_mapping[
                str(label_id)
            ] = str(
                train_df[
                    train_df["label"] ==
                    label_id
                ]["category"].iloc[0]
            )


        with open(
            os.path.join(
                MODEL_DIR,
                "label_mapping.json"
            ),
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                label_mapping,
                f,
                indent=4,
                ensure_ascii=False
            )


        print(
            "\nBest model saved."
        )

        print(
            f"Best validation Macro-F1: "
            f"{best_macro_f1:.4f}"
        )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)

print("TRAINING COMPLETE")

print("=" * 60)

print(
    "\nBest validation Macro-F1:"
)

print(
    f"{best_macro_f1:.4f}"
)

print(
    "\nBest model saved to:"
)

print(
    MODEL_DIR
)