# 05_model_building.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Load encoded Titanic dataset
df = pd.read_csv("Titanic Survival Prediction Using ML/encoded_titanic.csv")

# Step 2: Drop non-numeric or unnecessary columns
columns_to_drop = ['Name', 'Ticket', 'Cabin']  # you can add more if needed
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

# Step 3: Split into features and target
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Model training
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 6: Predictions and evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("✅ Model Training Complete")
print("📈 Accuracy:", accuracy)
print("📊 Classification Report:\n", report)
