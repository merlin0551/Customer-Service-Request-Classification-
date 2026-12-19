import pandas as pd

DATA_PATH = "../data/TCC.xlsx"

print("=" * 60)
print("CUSTOMER SERVICE DATASET INSPECTION")
print("=" * 60)

# Load dataset
df = pd.read_excel(DATA_PATH)

# Basic information
print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

# First few records
print("\nFirst 5 rows:")
print(df.head())

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Number of categories
print("\nNumber of unique categories:")
print(df["category"].nunique())

# Category distribution
print("\nCategory distribution:")
print(df["category"].value_counts())