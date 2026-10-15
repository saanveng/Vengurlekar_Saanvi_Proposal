import pandas as pd
import numpy as np
import csv

REMOVE_DLC = True

KEEP_GENRES = ["Action", "Adventure", "RPG", "Indie", "Casual", "Simulation", "Strategy"]


df = pd.read_csv("steam_games_2026.csv")
n0 = len(df)

# Remove DLCs
assert df["Steam_Deck_Status"].nunique() == 1
df = df.drop(columns=["Steam_Deck_Status"])

# Remove games with no reviews or no review score
assert (df["Estimated_Owners"] == df["Total_Reviews"] * 30).all()
df = df.drop(columns=["Estimated_Owners"])
 
df = df[df["Total_Reviews"] != 0]
 
df = df[df["Review_Score_Pct"] != 0]

#  Remove games with no release date
df["Release_Date"] = pd.to_datetime(df["Release_Date"], errors="coerce", format="mixed")
df = df[df["Release_Date"].notna()]
df["Release_Year"] = df["Release_Date"].dt.year.astype(int)

#  Remove games with no genre
df["Genre"] = np.where(df["Primary_Genre"].isin(KEEP_GENRES), df["Primary_Genre"], "Other")

# Remove games with no peak players
df["Peak_Players"] = df["24h_Peak_Players"].replace(0, np.nan)
df = df.drop(columns=["24h_Peak_Players"])

#  Remove games with no price
df["On_Sale"] = df["Discount_Pct"] > 0
df["Is_Free"] = df["Price_USD"] == 0

#  Remove games with no price
df["Log_Reviews"] = np.log10(df["Total_Reviews"])
df["Log_Peak_Players"] = np.log10(df["Peak_Players"])  

# Flag outliers using IQR
def iqr_flag(col, name):
    s = df[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    df[name] = ((df[col] < lo) | (df[col] > hi)).fillna(False)

iqr_flag("Review_Score_Pct", "Score_Outlier")
iqr_flag("Total_Reviews", "Reviews_Outlier")
iqr_flag("Peak_Players", "Peak_Outlier")

# Sort by total reviews and reset index
df = df.sort_values("Total_Reviews", ascending=False).reset_index(drop=True)
df.to_csv('steam_clean.csv', index=False)
 