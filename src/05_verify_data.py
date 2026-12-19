import pandas as pd
import json

TRAIN_PATH = "../data/train.csv"
VALIDATION_PATH = "../data/validation.csv"
TEST_PATH = "../data/test.csv"
LABEL_MAPPING_PATH = "../data/label_mapping.json"

print("=" * 60)
print("VERIFYING PREPARED DATA")
print("=" * 60)

# Load datasets
train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

# Load label mapping
with open(LABEL_MAPPING_PATH, "r", encoding="utf-8") as f:
    label_mapping = json.load(f)

print("\nDataset sizes:")
print(f"Training:   {len(train_df)}")
print(f"Validation: {len(validation_df)}")
print(f"Test:       {len(test_df)}")

print("\nColumns:")
print("Training:", train_df.columns.tolist())

print("\nNumber of classes:")
print(f"Training:   {train_df['label'].nunique()}")
print(f"Validation: {validation_df['label'].nunique()}")
print(f"Test:       {test_df['label'].nunique()}")

print("\nLabel ranges:")
print(f"Training:   {train_df['label'].min()} - {train_df['label'].max()}")
print(f"Validation: {validation_df['label'].min()} - {validation_df['label'].max()}")
print(f"Test:       {test_df['label'].min()} - {test_df['label'].max()}")

print("\nMissing values:")
print("Training:")
print(train_df.isnull().sum())

print("\nValidation:")
print(validation_df.isnull().sum())

print("\nTest:")
print(test_df.isnull().sum())

print("\nClass distribution - Training:")
print(train_df["label"].value_counts().sort_index())

print("\nClass distribution - Validation:")
print(validation_df["label"].value_counts().sort_index())

print("\nClass distribution - Test:")
print(test_df["label"].value_counts().sort_index())

print("\nNumber of labels in mapping:")
print(len(label_mapping["label2id"]))

print("\nSample training records:")
print(train_df[["description", "category", "label"]].head())

print("\n" + "=" * 60)
print("DATA VERIFICATION COMPLETE")
print("=" * 60)