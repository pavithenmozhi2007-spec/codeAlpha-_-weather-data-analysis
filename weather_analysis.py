import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("weather.csv")

# Display first five rows
print("WEATHER DATASET")
print(df.head())

# Dataset information
print("\nDataset Information")
print(df.info())

# Statistical summary
print("\nStatistical Summary")
print(df.describe())

# Missing values
print("\nMissing Values")
print(df.isnull().sum())

# Duplicate values
print("\nDuplicate Values")
print(df.duplicated().sum())

# Temperature analysis
if "Temperature" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Temperature"], kde=True)
    plt.title("Temperature Distribution")
    plt.show()

# Humidity analysis
if "Humidity" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Humidity"], kde=True)
    plt.title("Humidity Distribution")
    plt.show()

# Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Weather Data Correlation")
plt.show()

print("\nWeather Data Analysis Completed!")