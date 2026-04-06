# =========================================
# 🎰 CASINO GAME DATA EDA PROJECT (FIXED)
# =========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy.stats import ttest_ind, zscore

# =========================================
# STEP 1: LOAD DATA
# =========================================
df = pd.read_csv("casino.csv")

print("\nShape:", df.shape)
print("\nColumns:", df.columns)

# =========================================
# STEP 2: CLEANING (FIXED VERSION)
# =========================================

# Drop useless column
if "Unnamed: 19" in df.columns:
    df = df.drop(columns=["Unnamed: 19"])

# 🔹 Fix jackpot column
df["jackpot"] = df["jackpot"].astype(str).str.lower()

df["jackpot"] = df["jackpot"].map({
    "yes": 1, "true": 1, "1": 1,
    "no": 0, "false": 0, "0": 0
})

df["jackpot"] = df["jackpot"].fillna(0)

# 🔹 Fix max_multiplier
df["max_multiplier"] = df["max_multiplier"].fillna(df["max_multiplier"].median())

# ✅ ADD YOUR BOOLEAN CODE RIGHT HERE
bool_cols = ["mobile_compatible", "free_spins_feature", "bonus_buy_available"]

for col in bool_cols:
    df[col] = df[col].astype(str).str.lower().map({
        "yes": 1, "true": 1, "1": 1,
        "no": 0, "false": 0, "0": 0
    })
    df[col] = df[col].fillna(0)

# 🔹 Remove duplicates
df = df.drop_duplicates()

# =========================================
# STEP 3: FEATURE ENGINEERING
# =========================================

# Create derived features
df["bet_to_win_ratio"] = df["max_win"] / df["min_bet"]

# Convert categorical to numeric (for regression)
df["mobile_compatible"] = df["mobile_compatible"].astype(int)
df["free_spins_feature"] = df["free_spins_feature"].astype(int)
df["bonus_buy_available"] = df["bonus_buy_available"].astype(int)

# =========================================
# STEP 4: DESCRIPTIVE STATISTICS
# =========================================
print("\nSummary:\n", df.describe())

# =========================================
# STEP 5: CORRELATION
# =========================================
num_df = df.select_dtypes(include=np.number)

corr = num_df.corr()
print("\nCorrelation:\n", corr)

plt.figure()
plt.imshow(corr)
plt.colorbar()
plt.title("Correlation Heatmap")
plt.show()

# =========================================
# STEP 6: OUTLIERS (IQR METHOD - BEST)
# =========================================

num_cols = ["rtp", "min_bet", "max_win", "max_multiplier"]

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("\nAfter removing outliers:", df.shape)

# =========================================
# STEP 7: OLAP OPERATIONS
# =========================================

# Roll-up
print("\nAvg RTP per Game Type:")
print(df.groupby("game_type")["rtp"].mean())

# Drill-down
print("\nGame Type + Provider:")
print(df.groupby(["game_type", "provider"])["rtp"].mean())

# Slice
print("\nOnly Slot Games:")
print(df[df["game_type"].str.lower() == "slot"].head())

# Dice
print("\nHigh RTP + High Multiplier:")
print(df[(df["rtp"] > 97) & (df["max_multiplier"] > 1000)].head())

# =========================================
# STEP 8: VISUALIZATION
# =========================================

# RTP distribution
plt.figure()
df["rtp"].hist(bins=30)
plt.title("RTP Distribution")
plt.show()

# Max win distribution
plt.figure()
df["max_win"].hist(bins=30)
plt.title("Max Win Distribution")
plt.show()

# Bar chart
plt.figure()
df.groupby("game_type")["rtp"].mean().plot(kind="bar")
plt.title("Avg RTP by Game Type")
plt.show()

# Boxplot
plt.figure()
df.boxplot(column="rtp")
plt.title("RTP Boxplot")
plt.show()

# =========================================
# STEP 9: TIME ANALYSIS
# =========================================

plt.figure()
df.groupby("release_year")["rtp"].mean().plot()
plt.title("RTP Trend Over Years")
plt.show()

# =========================================
# STEP 10: REGRESSION
# =========================================

X = df[["min_bet", "max_win", "max_multiplier"]]
y = df["rtp"]

model = LinearRegression()
model.fit(X, y)

pred = model.predict(X)

print("\nRegression Coefficients:")
print(dict(zip(X.columns, model.coef_)))

print("R2 Score:", r2_score(y, pred))

# =========================================
# STEP 11: FORECASTING (TREND)
# =========================================

df["rolling_rtp"] = df["rtp"].rolling(window=50).mean()

plt.figure()
df[["rtp", "rolling_rtp"]].plot()
plt.title("RTP Trend (Moving Avg)")
plt.show()

# =========================================
# STEP 12: HYPOTHESIS TESTING
# =========================================

slots = df[df["game_type"].str.lower() == "slot"]["rtp"]
table = df[df["game_type"].str.lower() == "table"]["rtp"]

t_stat, p_val = ttest_ind(slots, table)

print("\nT-test Slots vs Table")
print("T-stat:", t_stat)
print("P-value:", p_val)

# =========================================
# STEP 13: INSIGHTS
# =========================================

print("\nTop Providers by RTP:")
print(df.groupby("provider")["rtp"].mean().sort_values(ascending=False).head())

# =========================================
# STEP 14: SAVE OUTPUT
# =========================================
df.to_csv("final_output.csv", index=False)

print("\n✅ PROJECT SUCCESSFULLY COMPLETED")


def run_analysis():
    df = pd.read_csv("casino.csv")

    # your cleaning + analysis...

    result = {
        "avg_rtp": float(df["rtp"].mean()),
        "total_games": int(len(df)),
        "top_provider": df.groupby("provider")["rtp"].mean().idxmax()
    }

    return result