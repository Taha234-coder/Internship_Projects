"""
Titanic Survival Prediction — Data Science Internship Project
Complete Python Script (Convert to .ipynb if needed)
"""

#  1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

#  2. Load Dataset
# Place train.csv inside a folder named 'data' or update the path
try:
    df = pd.read_csv("data/train.csv")
except:
    df = pd.read_csv("train.csv")

print(df.head())
print(df.info())

#  3. Data Cleaning
# Handling missing Age values
df['Age'].fillna(df['Age'].mean(), inplace=True)


# Handling missing Embarked
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Dropping columns that are not useful
columns_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
df.drop(columns=columns_to_drop, inplace=True)

#  Encode Categorical Columns
label = LabelEncoder()
df['Sex'] = label.fit_transform(df['Sex'])  # male=1 female=0
df['Embarked'] = label.fit_transform(df['Embarked'])


#  4. Split Data
X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#  Model Training — Logistic Regression
log_model = LogisticRegression(max_iter=200)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

print("\n===== Logistic Regression Results =====")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print(confusion_matrix(y_test, y_pred_log))
print(classification_report(y_test, y_pred_log))

#  6. Model Training — Random Forest
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\n===== Random Forest Results =====")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

#  7. Feature Importance Plot
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]
plt.figure(figsize=(8,5))
plt.title("Feature Importance")
plt.bar(range(X.shape[1]), importances[indices])
plt.xticks(range(X.shape[1]), X.columns[indices], rotation=45)
plt.tight_layout()
plt.show()

#  Insights Summary
print("\n Observation: Female passengers & higher class survival rate is higher.")
print(" Random Forest usually gives better accuracy than Logistic Regression.")
print(" Key Features: Sex, Pclass, Fare, Age")
