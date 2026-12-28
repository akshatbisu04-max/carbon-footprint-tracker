import pandas as pd

# Load dataset
data = pd.read_csv("dataset/carbon_data.csv")

print("Original Dataset:")
print(data)

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Remove duplicate records
data = data.drop_duplicates()

# Handle missing values
data = data.dropna()

# Convert categorical data into numerical data
data = pd.get_dummies(
    data,
    columns=["transport", "food"],
    dtype=int
)

# Display processed dataset
print("\nProcessed Dataset:")
print(data)

# Save processed dataset
data.to_csv(
    "dataset/processed_data.csv",
    index=False
)

print("\nPreprocessing Completed!")