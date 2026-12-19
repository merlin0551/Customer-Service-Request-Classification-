from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"

print("=" * 60)
print("DISTILBERT TOKENIZER TEST")
print("=" * 60)

# Load pretrained DistilBERT tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\nTokenizer loaded successfully.")
print("Model:", MODEL_NAME)

# Example customer service request
text = "Error exporting the report"

print("\nOriginal text:")
print(text)

# Tokenize the text
encoded = tokenizer(
    text,
    padding="max_length",
    truncation=True,
    max_length=64
)

print("\nToken IDs:")
print(encoded["input_ids"])

print("\nAttention mask:")
print(encoded["attention_mask"])

print("\nNumber of tokens:")
print(len(encoded["input_ids"]))

print("\nTokens:")
print(tokenizer.convert_ids_to_tokens(encoded["input_ids"]))

print("\nDecoded text:")
print(tokenizer.decode(encoded["input_ids"]))

print("\n" + "=" * 60)
print("TOKENIZER TEST COMPLETE")
print("=" * 60)