import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("train.csv")

print("Dataset loaded successfully")
print(data.head())

# -------- DATA CLEANING --------
print("\nMissing Values:\n", data.isnull().sum())

# Fill missing Age with median
data['Age'].fillna(data['Age'].median(), inplace=True)

# Fill Embarked with mode
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

# Drop Cabin column (too many missing values)
data.drop('Cabin', axis=1, inplace=True)

print("\nAfter Cleaning:\n", data.isnull().sum())

# -------- EDA VISUALIZATION --------

# 1. Survival Count
plt.figure()
data['Survived'].value_counts().plot(kind='bar')
plt.title("Survival Count")
plt.savefig("chart1_survival.png")

# 2. Gender vs Survival
plt.figure()
pd.crosstab(data['Sex'], data['Survived']).plot(kind='bar')
plt.title("Gender vs Survival")
plt.savefig("chart2_gender.png")

# 3. Passenger Class Count
plt.figure()
data['Pclass'].value_counts().plot(kind='bar')
plt.title("Passenger Class Count")
plt.savefig("chart3_class.png")

# 4. Age Distribution
plt.figure()
data['Age'].plot(kind='hist', bins=20)
plt.title("Age Distribution")
plt.savefig("chart4_age.png")

print("Charts saved successfully")