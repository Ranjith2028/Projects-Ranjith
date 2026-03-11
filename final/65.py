import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('final_data.csv')

# ---- PROGRAM 1: Dataset Overview ----
print("=== Dataset Overview ===")
print(f"Total players: {len(df)}")
print(f"Total teams: {df['team'].nunique()}")
print(f"Unique positions: {df['position'].nunique()}")
print("\nColumn Names:", list(df.columns))
print("\nData Types:")
print(df.dtypes)

# ---- PROGRAM 2: Basic Statistics ----
print("\n=== Basic Statistics ===")
cols = ['age', 'appearance', 'goals', 'assists', 'minutes played', 'current_value']
print(df[cols].describe().round(2))

# ---- PROGRAM 3: Top 10 Goal Scorers ----
print("\n=== Top 10 Goal Scorers (goals per appearance ratio) ===")
top = df.nlargest(10, 'goals')[['name', 'team', 'position', 'goals', 'assists', 'appearance']]
print(top.to_string(index=False))

# ---- PROGRAM 4: Most Valuable Players ----
print("\n=== Top 10 Most Valuable Players ===")
val = df.nlargest(10, 'current_value')[['name', 'team', 'position', 'current_value', 'highest_value', 'goals']].copy()
val['current_value'] = val['current_value'].apply(lambda x: f'GBP{x/1e6:.1f}M')
val['highest_value'] = val['highest_value'].apply(lambda x: f'GBP{x/1e6:.1f}M')
print(val.to_string(index=False))

# ---- PROGRAM 5: Average Goals by Position ----
print("\n=== Average Goals and Assists by Position ===")
pos = df.groupby('position').agg(
    avg_goals=('goals', 'mean'),
    avg_assists=('assists', 'mean'),
    count=('name', 'count')
).round(3).sort_values('avg_goals', ascending=False).head(10)
print(pos.to_string())

# ---- PROGRAM 6: Most Injured Players ----
print("\n=== Top 10 Most Injured Players ===")
inj = df.nlargest(10, 'days_injured')[['name', 'team', 'position', 'days_injured', 'games_injured']]
print(inj.to_string(index=False))

# ---- PROGRAM 7: Team Performance Summary ----
print("\n=== Top 10 Teams by Average Goals ===")
tm = df.groupby('team').agg(
    players=('name', 'count'),
    avg_goals=('goals', 'mean'),
    avg_assists=('assists', 'mean'),
    avg_value=('current_value', 'mean')
).round(3).sort_values('avg_goals', ascending=False).head(10)
print(tm.to_string())

# ---- PROGRAM 8: Correlation Analysis ----
print("\n=== Correlation Matrix ===")
corr_cols = ['age', 'appearance', 'goals', 'assists', 'minutes played', 'current_value', 'days_injured']
print(df[corr_cols].corr().round(3))

# ---- PROGRAM 9: Position Distribution ----
print("\n=== Player Distribution by Position Category ===")
pos_map = {1: 'Goalkeeper', 2: 'Defender', 3: 'Midfielder', 4: 'Attacker'}
dist = df.groupby('position_encoded')['name'].count()
for k, v in dist.items():
    print(f"{pos_map.get(k, k)}: {v} players ({v/len(df)*100:.1f}%)")
