import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128

TRAIN_PATH = "../data/train.csv"
VALIDATION_PATH = "../data/validation.csv"
TEST_PATH = "../data/test.csv"


print("=" * 60)
print("CREATING DISTILBERT DATASETS")
print("=" * 60)


# ----------------------------------------------------------
# Load tokenizer
# ----------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\nTokenizer loaded:")
print(MODEL_NAME)

print("\nMaximum sequence length:")
print(MAX_LENGTH)


# ----------------------------------------------------------
# Custom PyTorch Dataset
# ----------------------------------------------------------

class CustomerServiceDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length):

        self.labels = dataframe["label"].tolist()

        texts = dataframe["description"].astype(str).tolist()

        # Tokenize the complete dataset once
        self.encodings = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return {
            "input_ids": torch.tensor(
                self.encodings["input_ids"][index],
                dtype=torch.long
            ),

            "attention_mask": torch.tensor(
                self.encodings["attention_mask"][index],
                dtype=torch.long
            ),

            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


# ----------------------------------------------------------
# Load CSV files
# ----------------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

print("\nDataset sizes:")
print(f"Training:   {len(train_df)}")
print(f"Validation: {len(validation_df)}")
print(f"Test:       {len(test_df)}")


# ----------------------------------------------------------
# Create PyTorch datasets
# ----------------------------------------------------------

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

test_dataset = CustomerServiceDataset(
    test_df,
    tokenizer,
    MAX_LENGTH
)


print("\nPyTorch datasets created successfully.")

print("\nDataset lengths:")
print(f"Training:   {len(train_dataset)}")
print(f"Validation: {len(validation_dataset)}")
print(f"Test:       {len(test_dataset)}")


# ----------------------------------------------------------
# Test one sample
# ----------------------------------------------------------

sample = train_dataset[0]

print("\nSample dataset item:")

print("\nInput IDs:")
print(sample["input_ids"])

print("\nAttention mask:")
print(sample["attention_mask"])

print("\nLabel:")
print(sample["labels"])

print("\nInput IDs shape:")
print(sample["input_ids"].shape)

print("\nAttention mask shape:")
print(sample["attention_mask"].shape)

print("\nLabel shape:")
print(sample["labels"].shape)


print("\n" + "=" * 60)
print("DISTILBERT DATASET CREATION COMPLETE")
print("=" * 60)