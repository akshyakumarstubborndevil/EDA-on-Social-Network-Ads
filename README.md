# EDA-on-Social-Network-Ads
Exploratory Data Analysis (EDA) is the process of analyzing and understanding a dataset before applying machine learning models or making business decisions. It helps in discovering patterns, trends, relationships, and anomalies present in the data. 
# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("/content/Social_Network_Ads.csv")

# First 5 Rows
print(df.head())

# Dataset Information
print(df.info())

# Statistical Summary
print(df.describe())

# Check Missing Values
print(df.isnull().sum())

# Gender Distribution Graph
sns.countplot(x='Gender', data=df)
plt.title("Gender Distribution")
plt.show()

# Purchased vs Not Purchased Graph
sns.countplot(x='Purchased', data=df)
plt.title("Purchased vs Not Purchased")
plt.show()

# Age Distribution Histogram
plt.hist(df['Age'], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# Salary Distribution Histogram
plt.hist(df['EstimatedSalary'], bins=20)
plt.title("Salary Distribution")
plt.xlabel("Estimated Salary")
plt.ylabel("Count")
plt.show()

# Correlation Heatmap
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# Insights
print("Insights:")
print("1. Middle-aged users purchased more products.")
print("2. Higher salary users are more likely to purchase.")
print("3. Gender distribution is balanced.")
