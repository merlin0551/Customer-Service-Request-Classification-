import pandas as pd
import json
from sklearn.model_selection import train_test_split

INPUT_PATH = "../data/preprocessed_dataset.csv"

TRAIN_PATH = "../data/train.csv"
VALIDATION_PATH = "../data/validation.csv"
TEST_PATH = "../data/test.csv"
LABEL_MAPPING_PATH = "../data/label_mapping.json"

print("=" * 60)
print("DATA PREPARATION")
print("=" * 60)

# Load preprocessed dataset
df = pd.read_csv(INPUT_PATH)

print("\nDataset shape:")
print(df.shape)

print("\nNumber of categories:")
print(df["category"].nunique())

# ----------------------------------------------------------
# Create label mapping
# ----------------------------------------------------------

# Sort category names so the mapping is deterministic
categories = sorted(df["category"].unique())

label2id = {
    category: i
    for i, category in enumerate(categories)
}

id2label = {
    str(i): category
    for i, category in enumerate(categories)
}

# Add numerical label
df["label"] = df["category"].map(label2id)

print("\nLabel mapping:")
for label, category in enumerate(categories):
    print(f"{label:2d} -> {category}")

# ----------------------------------------------------------
# First split: 80% training, 20% temporary
# ----------------------------------------------------------

train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

# ----------------------------------------------------------
# Second split: temporary into 10% validation and 10% test
# ----------------------------------------------------------

validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

# Reset indexes
train_df = train_df.reset_index(drop=True)
validation_df = validation_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# ----------------------------------------------------------
# Save datasets
# ----------------------------------------------------------

train_df.to_csv(TRAIN_PATH, index=False)
validation_df.to_csv(VALIDATION_PATH, index=False)
test_df.to_csv(TEST_PATH, index=False)

# Save label mapping
label_mapping = {
    "label2id": label2id,
    "id2label": id2label
}

with open(LABEL_MAPPING_PATH, "w", encoding="utf-8") as f:
    json.dump(label_mapping, f, indent=4, ensure_ascii=False)

# ----------------------------------------------------------
# Display results
# ----------------------------------------------------------

print("\nDataset split:")
print(f"Training set:   {train_df.shape}")
print(f"Validation set: {validation_df.shape}")
print(f"Test set:       {test_df.shape}")

print("\nLabel range:")
print(f"Minimum label: {df['label'].min()}")
print(f"Maximum label: {df['label'].max()}")

print("\nMissing labels:")
print(df["label"].isnull().sum())

print("\nFiles saved:")
print(TRAIN_PATH)
print(VALIDATION_PATH)
print(TEST_PATH)
print(LABEL_MAPPING_PATH)

print("\n" + "=" * 60)
print("DATA PREPARATION COMPLETE")
print("=" * 60)