import pandas as pd
import numpy as np
from transformers import AutoTokenizer

# ============================================================
# PATHS
# ============================================================

DATA_PATH = "../data/preprocessed_dataset.csv"

MODEL_NAME = "distilbert-base-uncased"

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("CUSTOMER SERVICE DATA QUALITY ANALYSIS")
print("=" * 70)

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

# ============================================================
# 1. BASIC DATA CHECK
# ============================================================

print("\n" + "=" * 70)
print("1. BASIC DATA CHECK")
print("=" * 70)

print("\nMissing values:")
print(df[["description", "category"]].isnull().sum())

print("\nEmpty descriptions:")
empty_description = (
    df["description"].astype(str).str.strip() == ""
).sum()

print(empty_description)

print("\nNumber of unique descriptions:")
print(df["description"].nunique())

print("\nNumber of unique categories:")
print(df["category"].nunique())

# ============================================================
# 2. CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("2. CLASS DISTRIBUTION")
print("=" * 70)

class_counts = df["category"].value_counts()

print("\nCategory distribution:")
print(class_counts.to_string())

print("\nSmallest class:")
print(class_counts.min())

print("\nLargest class:")
print(class_counts.max())

print("\nMean samples per class:")
print(round(class_counts.mean(), 2))

print("\nMedian samples per class:")
print(class_counts.median())

# ============================================================
# 3. VERY SMALL CLASSES
# ============================================================

print("\n" + "=" * 70)
print("3. SMALL CLASSES")
print("=" * 70)

print("\nClasses with fewer than 10 samples:")

small_classes = class_counts[class_counts < 10]

print(small_classes.to_string())

print("\nNumber of classes with fewer than 10 samples:")
print(len(small_classes))

print("\nClasses with fewer than 20 samples:")

very_small_classes = class_counts[class_counts < 20]

print(very_small_classes.to_string())

print("\nNumber of classes with fewer than 20 samples:")
print(len(very_small_classes))

# ============================================================
# 4. DUPLICATE DESCRIPTIONS
# ============================================================

print("\n" + "=" * 70)
print("4. DUPLICATE DESCRIPTION ANALYSIS")
print("=" * 70)

duplicate_description_counts = (
    df.groupby("description")["category"]
    .nunique()
    .sort_values(ascending=False)
)

# Descriptions appearing in multiple categories
conflicting_descriptions = duplicate_description_counts[
    duplicate_description_counts > 1
]

print("\nDescriptions assigned to multiple categories:")
print(len(conflicting_descriptions))

if len(conflicting_descriptions) > 0:

    print("\nExamples of conflicting descriptions:")

    conflict_df = df[
        df["description"].isin(conflicting_descriptions.index)
    ].sort_values("description")

    print(
        conflict_df[
            ["description", "category"]
        ].head(30).to_string(index=False)
    )

# ============================================================
# 5. DUPLICATE DESCRIPTION FREQUENCY
# ============================================================

print("\n" + "=" * 70)
print("5. DUPLICATE DESCRIPTION FREQUENCY")
print("=" * 70)

duplicate_descriptions = (
    df["description"].value_counts()
)

duplicate_descriptions = duplicate_descriptions[
    duplicate_descriptions > 1
]

print("\nNumber of descriptions appearing more than once:")
print(len(duplicate_descriptions))

print("\nTop repeated descriptions:")

print(
    duplicate_descriptions.head(20).to_string()
)

# ============================================================
# 6. TOKEN LENGTH ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("6. DISTILBERT TOKEN LENGTH ANALYSIS")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

texts = df["description"].astype(str).tolist()

token_lengths = []

for text in texts:
    tokens = tokenizer(
        text,
        truncation=False,
        add_special_tokens=True
    )

    token_lengths.append(len(tokens["input_ids"]))

df["token_length"] = token_lengths

print("\nToken length statistics:")

print(
    df["token_length"].describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99
        ]
    )
)

# ============================================================
# 7. TRUNCATION ANALYSIS
# ============================================================

MAX_LENGTH = 64

print("\n" + "=" * 70)
print("7. TRUNCATION ANALYSIS")
print("=" * 70)

truncated_count = (
    df["token_length"] > MAX_LENGTH
).sum()

truncated_percentage = (
    truncated_count / len(df) * 100
)

print(
    f"\nRequests longer than {MAX_LENGTH} tokens:"
)

print(truncated_count)

print(
    f"\nPercentage of requests that would be truncated:"
)

print(
    f"{truncated_percentage:.2f}%"
)

# ============================================================
# 8. LENGTH PERCENTILES
# ============================================================

print("\n" + "=" * 70)
print("8. IMPORTANT TOKEN LENGTH PERCENTILES")
print("=" * 70)

for percentile in [50, 75, 90, 95, 99]:

    value = np.percentile(
        token_lengths,
        percentile
    )

    print(
        f"{percentile}th percentile: "
        f"{value:.0f} tokens"
    )

# ============================================================
# 9. RECOMMENDED MAX LENGTH
# ============================================================

print("\n" + "=" * 70)
print("9. MAX LENGTH COMPARISON")
print("=" * 70)

for max_length in [64, 96, 128, 160, 192, 256]:

    count = (
        df["token_length"] > max_length
    ).sum()

    percentage = (
        count / len(df) * 100
    )

    print(
        f"MAX_LENGTH = {max_length:3d} "
        f"→ truncated: {count:5d} "
        f"({percentage:6.2f}%)"
    )

# ============================================================
# 10. SAVE ANALYSIS DATA
# ============================================================

OUTPUT_PATH = "../data/data_quality_analysis.csv"

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

print(
    f"\nSaved analysis file to: {OUTPUT_PATH}"
)