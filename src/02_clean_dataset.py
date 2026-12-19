import pandas as pd
import re

INPUT_PATH = "../data/TCC.xlsx"
OUTPUT_PATH = "../data/cleaned_dataset.csv"
CONFLICT_OUTPUT_PATH = "../data/conflicting_records_removed.csv"


print("=" * 70)
print("CUSTOMER SERVICE DATA CLEANING")
print("=" * 70)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = pd.read_excel(INPUT_PATH)

print("\nOriginal dataset shape:")
print(df.shape)


# --------------------------------------------------
# 2. Keep required columns
# --------------------------------------------------

df = df[["description", "category"]].copy()


# --------------------------------------------------
# 3. Remove missing values
# --------------------------------------------------

before_missing = len(df)

df = df.dropna(
    subset=["description", "category"]
)

missing_removed = before_missing - len(df)


# --------------------------------------------------
# 4. Convert to string and strip whitespace
# --------------------------------------------------

df["description"] = df["description"].astype(str).str.strip()
df["category"] = df["category"].astype(str).str.strip()


# --------------------------------------------------
# 5. Remove empty values
# --------------------------------------------------

before_empty = len(df)

df = df[
    (df["description"] != "") &
    (df["category"] != "")
].copy()

empty_removed = before_empty - len(df)


# --------------------------------------------------
# 6. Remove exact duplicate
#    description + category
# --------------------------------------------------

before_duplicates = len(df)

df = df.drop_duplicates(
    subset=["description", "category"]
).copy()

duplicates_removed = (
    before_duplicates - len(df)
)


# --------------------------------------------------
# 7. Normalize descriptions ONLY for
#    conflict detection
# --------------------------------------------------

def normalize_for_comparison(text):

    text = str(text).lower()

    # Replace punctuation with spaces
    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    # Normalize multiple spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


df["normalized_description"] = (
    df["description"]
    .apply(normalize_for_comparison)
)


# --------------------------------------------------
# 8. Find descriptions assigned to
#    multiple categories
# --------------------------------------------------

category_counts = (
    df.groupby("normalized_description")["category"]
    .nunique()
)

conflicting_descriptions = category_counts[
    category_counts > 1
].index


# --------------------------------------------------
# 9. Save conflicting records
# --------------------------------------------------

conflicting_records = df[
    df["normalized_description"]
    .isin(conflicting_descriptions)
].copy()

conflicting_records.to_csv(
    CONFLICT_OUTPUT_PATH,
    index=False,
    encoding="utf-8"
)


# --------------------------------------------------
# 10. Remove conflicting descriptions
# --------------------------------------------------

before_conflict_removal = len(df)

df = df[
    ~df["normalized_description"]
    .isin(conflicting_descriptions)
].copy()

conflicts_removed = (
    before_conflict_removal - len(df)
)


# --------------------------------------------------
# 11. Remove helper column
# --------------------------------------------------

df = df.drop(
    columns=["normalized_description"]
)


# --------------------------------------------------
# 12. Reset index
# --------------------------------------------------

df = df.reset_index(drop=True)


# --------------------------------------------------
# 13. Save cleaned dataset
# --------------------------------------------------

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8"
)


# --------------------------------------------------
# 14. Final statistics
# --------------------------------------------------

print("\n" + "=" * 70)
print("CLEANING SUMMARY")
print("=" * 70)

print("\nOriginal records:")
print(before_missing)

print("\nMissing records removed:")
print(missing_removed)

print("\nEmpty records removed:")
print(empty_removed)

print("\nExact duplicate records removed:")
print(duplicates_removed)

print("\nNormalized conflicting descriptions:")
print(len(conflicting_descriptions))

print("\nRecords removed because of conflicting labels:")
print(conflicts_removed)

print("\nFinal dataset shape:")
print(df.shape)

print("\nUnique descriptions:")
print(df["description"].nunique())

print("\nUnique categories:")
print(df["category"].nunique())

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\n" + "=" * 70)
print("Cleaning complete.")
print(f"Saved cleaned dataset to: {OUTPUT_PATH}")
print(f"Saved conflict records to: {CONFLICT_OUTPUT_PATH}")
print("=" * 70)