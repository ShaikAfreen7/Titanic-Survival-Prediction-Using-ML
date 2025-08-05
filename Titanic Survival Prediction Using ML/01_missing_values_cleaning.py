import pandas as pd

# 1. Load the Titanic dataset
import os
df = pd.read_csv(os.path.join(os.path.dirname(__file__), "Titanic-Dataset.csv"))

# 2. Check missing values
print("Missing values before cleaning:\n", df.isnull().sum())

# 3. Fill missing values
df['Age'].fillna(df['Age'].mean(), inplace=True)                # Fill Age with mean
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)   # Fill Embarked with mode
df.drop('Cabin', axis=1, inplace=True)                          # Drop Cabin column

# 4. Show after cleaning
print("\nMissing values after cleaning:\n", df.isnull().sum())

# 5. Save cleaned data
df.to_csv("C:/Users/Shaik Afreen/OneDrive/Documents/ML Algorithms/Cleaned_Titanic.csv", index=False)
print("\n✅ Cleaned data saved as 'Cleaned_Titanic.csv'")
