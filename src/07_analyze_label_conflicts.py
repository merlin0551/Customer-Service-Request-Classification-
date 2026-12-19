import pandas as pd

INPUT_PATH = "../data/preprocessed_dataset.csv"
OUTPUT_PATH = "../data/conflicting_descriptions.csv"

print("=" * 70)
print("LABEL CONFLICT ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_PATH)

# Find descriptions that have more than one category
category_counts = df.groupby("description")["category"].nunique()

conflicting_descriptions = category_counts[
    category_counts > 1
].index

conflict_df = df[
    df["description"].isin(conflicting_descriptions)
].copy()

# Sort for easier inspection
conflict_df = conflict_df.sort_values(
    by=["description", "category"]
)

print("\nTotal conflicting descriptions:")
print(len(conflicting_descriptions))

print("\nTotal rows involved in conflicts:")
print(len(conflict_df))

print("\nNumber of categories involved in each conflicting description:")

conflict_summary = (
    conflict_df.groupby("description")["category"]
    .nunique()
    .value_counts()
    .sort_index()
)

print(conflict_summary)

print("\nConflicting descriptions and their categories:")
print("-" * 70)

for description, group in conflict_df.groupby("description"):
    print("\nDESCRIPTION:")
    print(description)

    print("CATEGORIES:")
    for category in group["category"].unique():
        print("  -", category)

# Save for inspection
conflict_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("Analysis complete.")
print(f"Saved to: {OUTPUT_PATH}")
print("=" * 70)