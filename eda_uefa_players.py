# ================================
# UEFA Nations League 2024/2025
# Exploratory Data Analysis Project
# ================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Improve visuals
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (10,6)

# ================================
# 1. LOAD DATA
# ================================

df = pd.read_csv(r"C:\EDAProject\players_data-2024_2025.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# ================================
# 2. DATA CLEANING
# ================================

# Drop duplicate rows
df.drop_duplicates(inplace=True)

# Fill missing numeric values with 0
df.fillna(0, inplace=True)

print("\nAfter Cleaning Shape:", df.shape)

# ================================
# 3. TOP GOAL SCORERS
# ================================

if 'goals' in df.columns:
    top_scorers = df.sort_values(by='goals', ascending=False).head(10)
    
    print("\nTop 10 Goal Scorers:")
    print(top_scorers[['player_name','goals']])

    sns.barplot(x='goals', y='player_name', data=top_scorers)
    plt.title("Top 10 Goal Scorers")
    plt.xlabel("Goals")
    plt.ylabel("Player")
    plt.show()

# ================================
# 4. TOP ASSIST PROVIDERS
# ================================

if 'assists' in df.columns:
    top_assists = df.sort_values(by='assists', ascending=False).head(10)

    print("\nTop 10 Assist Providers:")
    print(top_assists[['player_name','assists']])

    sns.barplot(x='assists', y='player_name', data=top_assists)
    plt.title("Top 10 Assist Providers")
    plt.xlabel("Assists")
    plt.ylabel("Player")
    plt.show()

# ================================
# 5. POSITION DISTRIBUTION
# ================================

if 'position' in df.columns:
    position_counts = df['position'].value_counts()

    print("\nPosition Distribution:")
    print(position_counts)

    position_counts.plot(kind='bar')
    plt.title("Player Position Distribution")
    plt.xlabel("Position")
    plt.ylabel("Number of Players")
    plt.show()

# ================================
# 6. NATIONALITY DISTRIBUTION
# ================================

if 'nationality' in df.columns:
    top_countries = df['nationality'].value_counts().head(10)

    print("\nTop 10 Countries by Player Count:")
    print(top_countries)

    top_countries.plot(kind='bar')
    plt.title("Top 10 Nationalities")
    plt.xlabel("Country")
    plt.ylabel("Number of Players")
    plt.show()

# ================================
# 7. AGE ANALYSIS
# ================================

if 'age' in df.columns:
    print("\nAverage Age:", df['age'].mean())

    sns.histplot(df['age'], bins=10, kde=True)
    plt.title("Age Distribution of Players")
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.show()

# ================================
# 8. GOALS vs ASSISTS RELATIONSHIP
# ================================

if 'goals' in df.columns and 'assists' in df.columns:
    sns.scatterplot(x='goals', y='assists', data=df)
    plt.title("Goals vs Assists")
    plt.xlabel("Goals")
    plt.ylabel("Assists")
    plt.show()

# ================================
# 9. CORRELATION ANALYSIS
# ================================

numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

print("\nCorrelation Matrix:")
print(correlation)

sns.heatmap(correlation, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ================================
# 10. PERFORMANCE BY POSITION
# ================================

if 'position' in df.columns and 'goals' in df.columns:
    avg_goals_position = df.groupby('position')['goals'].mean().sort_values(ascending=False)

    print("\nAverage Goals by Position:")
    print(avg_goals_position)

    avg_goals_position.plot(kind='bar')
    plt.title("Average Goals by Position")
    plt.xlabel("Position")
    plt.ylabel("Average Goals")
    plt.show()

# ================================
# 11. SUMMARY INSIGHTS
# ================================

print("\n===== PROJECT INSIGHTS =====")
print("Total Players:", len(df))

if 'goals' in df.columns:
    print("Total Goals Scored:", df['goals'].sum())

if 'assists' in df.columns:
    print("Total Assists:", df['assists'].sum())

if 'age' in df.columns:
    print("Youngest Player Age:", df['age'].min())
    print("Oldest Player Age:", df['age'].max())

print("===== END OF EDA =====")