import pandas as pd

df = pd.read_csv("Cleaned_Titanic.csv")

# Fill missing values (safe version)
df.fillna({'Age': df['Age'].mean(), 'Embarked': df['Embarked'].mode()[0]}, inplace=True)

# Drop Cabin if it exists
if 'Cabin' in df.columns:
    df.drop('Cabin', axis=1, inplace=True)

print("✅ Cleaned and ready for EDA!")
