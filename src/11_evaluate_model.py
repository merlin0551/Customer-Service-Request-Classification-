import os
import json

import pandas as pd
import torch
import numpy as np

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TEST_PATH = os.path.join(
    BASE_DIR,
    "data",
    "test.csv"
)

# Evaluate the newly trained corrected-27 model
MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "best_model_corrected_27"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "results"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_LENGTH = 128
BATCH_SIZE = 8
NUM_LABELS = 48

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 60)
print("DISTILBERT TEST EVALUATION")
print("=" * 60)

print("\nDevice:")
print(device)

print("\nConfiguration:")
print(f"Max length: {MAX_LENGTH}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Number of labels: {NUM_LABELS}")

print("\nModel directory:")
print(MODEL_DIR)


# ============================================================
# LOAD TEST DATA
# ============================================================

test_df = pd.read_csv(
    TEST_PATH
)

print("\nTest dataset:")
print(f"Samples: {len(test_df)}")
print(f"Classes: {test_df['label'].nunique()}")


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

LABEL_MAPPING_PATH = os.path.join(
    MODEL_DIR,
    "label_mapping.json"
)

with open(
    LABEL_MAPPING_PATH,
    "r",
    encoding="utf-8"
) as f:

    label_mapping_raw = json.load(f)


# Convert string keys to integer keys

label_mapping = {
    int(key): value
    for key, value in label_mapping_raw.items()
}


print("\nLabel mapping loaded.")

print(
    f"Number of labels: {len(label_mapping)}"
)


# ============================================================
# LOAD TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR
)

print("\nTokenizer loaded from:")
print(MODEL_DIR)


# ============================================================
# DATASET CLASS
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

        texts = (
            dataframe[
                "description"
            ]
            .astype(str)
            .tolist()
        )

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
# CREATE TEST DATASET
# ============================================================

print("\nTokenizing test dataset...")

test_dataset = CustomerServiceDataset(
    test_df,
    tokenizer,
    MAX_LENGTH
)

print("Test dataset created.")


# ============================================================
# CREATE TEST DATALOADER
# ============================================================

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nTest DataLoader created.")

print(
    f"Test batches: {len(test_loader)}"
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)

model.eval()

print("Best model loaded successfully.")


# ============================================================
# MODEL EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("RUNNING TEST EVALUATION")
print("=" * 60)


all_labels = []
all_predictions = []
all_probabilities = []


with torch.no_grad():

    for batch_idx, batch in enumerate(
        test_loader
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
        # FORWARD PASS
        # ----------------------------------------------------

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits


        # ----------------------------------------------------
        # CONVERT LOGITS TO PROBABILITIES
        # ----------------------------------------------------

        probabilities = torch.softmax(
            logits,
            dim=1
        )


        # ----------------------------------------------------
        # GET PREDICTED CLASS
        # ----------------------------------------------------

        predictions = torch.argmax(
            probabilities,
            dim=1
        )


        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


        if (
            (batch_idx + 1) % 20 == 0
        ):

            print(
                f"Processed batch "
                f"{batch_idx + 1}/"
                f"{len(test_loader)}"
            )


# ============================================================
# CONVERT RESULTS TO NUMPY
# ============================================================

all_labels = np.array(
    all_labels
)

all_predictions = np.array(
    all_predictions
)

all_probabilities = np.array(
    all_probabilities
)


# ============================================================
# BASIC METRICS
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)


# ============================================================
# TOP-3 ACCURACY
# ============================================================

top_3_predictions = np.argsort(
    all_probabilities,
    axis=1
)[:, -3:]


top_3_correct = 0


for index in range(
    len(all_labels)
):

    if (
        all_labels[index]
        in top_3_predictions[index]
    ):

        top_3_correct += 1


top_3_accuracy = (
    top_3_correct /
    len(all_labels)
)


# ============================================================
# PRINT OVERALL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

print(
    f"\nAccuracy:       {accuracy:.4f}"
)

print(
    f"Macro-F1:       {macro_f1:.4f}"
)

print(
    f"Weighted-F1:    {weighted_f1:.4f}"
)

print(
    f"Top-3 Accuracy: {top_3_accuracy:.4f}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)


target_names = []

for label_id in range(
    NUM_LABELS
):

    target_names.append(
        label_mapping[label_id]
    )


report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_LABELS)),
    target_names=target_names,
    zero_division=0
)

print("\n")
print(report)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_LABELS)),
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(
    report_dict
).transpose()


classification_report_path = os.path.join(
    RESULTS_DIR,
    "test_classification_report.csv"
)

report_df.to_csv(
    classification_report_path,
    encoding="utf-8"
)

print(
    "\nClassification report saved to:"
)

print(
    classification_report_path
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_LABELS))
)


confusion_df = pd.DataFrame(
    cm,
    index=target_names,
    columns=target_names
)


confusion_matrix_path = os.path.join(
    RESULTS_DIR,
    "confusion_matrix.csv"
)

confusion_df.to_csv(
    confusion_matrix_path,
    encoding="utf-8"
)

print(
    "\nConfusion matrix saved to:"
)

print(
    confusion_matrix_path
)


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

actual_counts = np.bincount(
    all_labels,
    minlength=NUM_LABELS
)

predicted_counts = np.bincount(
    all_predictions,
    minlength=NUM_LABELS
)


prediction_distribution = pd.DataFrame({

    "label":
        list(range(NUM_LABELS)),

    "category": [
        label_mapping[i]
        for i in range(NUM_LABELS)
    ],

    "actual_count":
        actual_counts,

    "predicted_count":
        predicted_counts
})


prediction_distribution_path = os.path.join(
    RESULTS_DIR,
    "prediction_distribution.csv"
)

prediction_distribution.to_csv(
    prediction_distribution_path,
    index=False,
    encoding="utf-8"
)

print(
    "\nPrediction distribution saved to:"
)

print(
    prediction_distribution_path
)


# ============================================================
# SAVE INDIVIDUAL PREDICTIONS
# ============================================================

print(
    "\nCreating individual prediction file..."
)


prediction_data = []


for index in range(
    len(test_df)
):

    actual_label = int(
        all_labels[index]
    )

    predicted_label = int(
        all_predictions[index]
    )


    prediction_data.append({

        "description":
            test_df.iloc[index][
                "description"
            ],

        "actual_label":
            actual_label,

        "actual_category":
            label_mapping[
                actual_label
            ],

        "predicted_label":
            predicted_label,

        "predicted_category":
            label_mapping[
                predicted_label
            ],

        "correct":
            actual_label ==
            predicted_label
    })


prediction_df = pd.DataFrame(
    prediction_data
)


prediction_path = os.path.join(
    RESULTS_DIR,
    "test_predictions.csv"
)


prediction_df.to_csv(
    prediction_path,
    index=False,
    encoding="utf-8"
)


print(
    "\nIndividual predictions saved to:"
)

print(
    prediction_path
)


# ============================================================
# PRINT PER-CLASS RESULTS
# ============================================================

print("\n" + "=" * 60)
print("PER-CLASS RESULTS")
print("=" * 60)


for label_id in range(
    NUM_LABELS
):

    category = label_mapping[
        label_id
    ]

    class_report = report_dict.get(
        category,
        {}
    )

    precision = class_report.get(
        "precision",
        0.0
    )

    recall = class_report.get(
        "recall",
        0.0
    )

    f1 = class_report.get(
        "f1-score",
        0.0
    )

    support = class_report.get(
        "support",
        0
    )


    print(
        f"\n{label_id}: {category}"
    )

    print(
        f"   Precision: {precision:.4f}"
    )

    print(
        f"   Recall:    {recall:.4f}"
    )

    print(
        f"   F1-score:  {f1:.4f}"
    )

    print(
        f"   Support:   {int(support)}"
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)

print("\nFinal Test Metrics:")

print(
    f"Accuracy:       "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Macro-F1:       "
    f"{macro_f1:.4f}"
)

print(
    f"Weighted-F1:    "
    f"{weighted_f1:.4f}"
)

print(
    f"Top-3 Accuracy: "
    f"{top_3_accuracy * 100:.2f}%"
)

print("\nSaved result files:")

print(
    f"1. {classification_report_path}"
)

print(
    f"2. {confusion_matrix_path}"
)

print(
    f"3. {prediction_distribution_path}"
)

print(
    f"4. {prediction_path}"
)

print("\n" + "=" * 60)