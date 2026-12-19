import pandas as pd
import re

INPUT_PATH = "../data/cleaned_dataset.csv"
OUTPUT_PATH = "../data/preprocessed_dataset.csv"

print("=" * 60)
print("TEXT PREPROCESSING")
print("=" * 60)

# Load cleaned dataset
df = pd.read_csv(INPUT_PATH)

print("\nInput dataset shape:")
print(df.shape)


def preprocess_text(text):
    # Convert to string
    text = str(text)

    # Remove control characters
    text = re.sub(r"[\r\n\t]+", " ", text)

    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing spaces
    text = text.strip()

    return text


# Apply preprocessing
df["description"] = df["description"].apply(preprocess_text)

# Remove empty descriptions after preprocessing
df = df[df["description"] != ""]

# Reset index
df = df.reset_index(drop=True)

# Save preprocessed dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\nFinal dataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nNumber of categories:")
print(df["category"].nunique())

print("\nSample preprocessed descriptions:")
for i in range(min(5, len(df))):
    print(f"\n{i + 1}. {df.loc[i, 'description']}")

print("\nPreprocessed dataset saved to:")
print(OUTPUT_PATH)

print("\n" + "=" * 60)
print("TEXT PREPROCESSING COMPLETE")
print("=" * 60)