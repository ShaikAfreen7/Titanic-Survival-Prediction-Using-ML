# 04_feature_encoding.py

import pandas as pd

# ✅ 1. Load the cleaned dataset
df = pd.read_csv("C:/Users/Shaik Afreen/OneDrive/Documents/ML Algorithms/Cleaned_Titanic.csv")

# ✅ 2. Encode categorical columns

# Label encoding for 'Sex' column: male = 1, female = 0
df['Sex'] = df['Sex'].map({'male': 1, 'female': 0})

# One-hot encoding for 'Embarked' (drop_first=True to avoid dummy variable trap)
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# ✅ 3. Save encoded dataset
df.to_csv("C:/Users/Shaik Afreen/OneDrive/Documents/ML Algorithms/encoded_titanic.csv", index=False)

print("✅ Feature encoding complete. Saved as 'encoded_titanic.csv'")
