import pandas as pd
from transformers import AutoTokenizer

INPUT_PATH = "../data/preprocessed_dataset.csv"
MODEL_NAME = "distilbert-base-uncased"

print("=" * 60)
print("TOKEN LENGTH ANALYSIS")
print("=" * 60)

df = pd.read_csv(INPUT_PATH)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

texts = df["description"].astype(str).tolist()

token_lengths = []

for text in texts:
    tokens = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False
    )
    token_lengths.append(len(tokens))

lengths = pd.Series(token_lengths)

print("\nNumber of records:")
print(len(lengths))

print("\nToken length statistics:")
print(f"Mean:   {lengths.mean():.2f}")
print(f"Median: {lengths.median():.0f}")
print(f"75th:   {lengths.quantile(0.75):.0f}")
print(f"90th:   {lengths.quantile(0.90):.0f}")
print(f"95th:   {lengths.quantile(0.95):.0f}")
print(f"99th:   {lengths.quantile(0.99):.0f}")
print(f"Maximum: {lengths.max()}")

print("\nTruncation analysis:")

for max_length in [64, 96, 128, 160, 192, 256]:
    truncated = (lengths > max_length).sum()
    percentage = truncated / len(lengths) * 100

    print(
        f"MAX_LENGTH={max_length}: "
        f"{truncated} records ({percentage:.2f}%) would be truncated"
    )

print("\n" + "=" * 60)
print("TOKEN LENGTH ANALYSIS COMPLETE")
print("=" * 60)