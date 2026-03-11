# Bengaluru Public Transport Usage Analysis
# Libraries Used: NumPy, Pandas, Matplotlib, Scikit-learn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -----------------------------
# 1. DATASET CREATION
# -----------------------------

np.random.seed(42)

days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
times = ["06:00", "08:00", "10:00", "12:00", "14:00", "16:00", "18:00", "20:00","22:00"]
transport_types = ["Bus", "Metro"]
routes = ["226N", "401K", "201","Yellow Line","Purple Line", "Green Line"]

data = []

for day in days:
    for time in times:
        for transport in transport_types:
            passengers = np.random.randint(50, 400)

            # Increase passengers during peak hours
            if time in ["08:00","18:00" ,"20:00"]:
                passengers += np.random.randint(100, 300)

            # Metro usually carries more passengers
            if transport == "Metro":
                passengers += np.random.randint(50, 250)

            route = np.random.choice(routes)

            data.append(["Bengaluru", day, time, transport, route, passengers])

columns = ["City", "Day", "Time", "Transport_Type", "Route", "Passengers"]
df = pd.DataFrame(data, columns=columns)

# Save dataset
df.to_csv("bengaluru_transport.csv", index=False)

print("Dataset created successfully!\n")

# -----------------------------
# 2. DAILY PASSENGER ANALYSIS
# -----------------------------
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]

df["Day"] = pd.Categorical(df["Day"],
                           categories=day_order,
                           ordered=True)

daily_usage = df.groupby("Day")["Passengers"].sum()

plt.figure()
daily_usage.plot(kind="bar")
plt.title("Daily Public Transport Usage in Bengaluru")
plt.xlabel("Day")
plt.ylabel("Total Passengers")
plt.tight_layout()
plt.show()

# -----------------------------
# 3. PEAK HOUR ANALYSIS
# -----------------------------

hourly_usage = df.groupby("Time")["Passengers"].mean()

plt.figure()
hourly_usage.plot(marker='o')
plt.title("Peak Hour Analysis of Public Transport Usage")
plt.xlabel("Time")
plt.ylabel("Average Passengers")
plt.tight_layout()
plt.show()

# -----------------------------
# 4. BUS VS METRO COMPARISON
# -----------------------------

transport_usage = df.groupby("Transport_Type")["Passengers"].mean()

plt.figure()
transport_usage.plot(kind="bar", color=["gray", "black"])
plt.title("Average Passenger Usage: Bus vs Metro")
plt.xlabel("Transport Type")
plt.ylabel("Average Passengers")
plt.tight_layout()
plt.show()

# -----------------------------
# 5. ROUTE / LINE ANALYSIS
# -----------------------------

route_usage = df.groupby("Route")["Passengers"].mean()

plt.figure()
route_usage.plot(kind="bar")
plt.title("Average Passenger Usage by Route/Line")
plt.xlabel("Route / Metro Line")
plt.ylabel("Average Passengers")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -----------------------------
# 6. SIMPLE TREND PREDICTION (OPTIONAL)
# -----------------------------

# Convert time to numeric for regression
time_numeric = np.arange(len(hourly_usage)).reshape(-1, 1)
passengers = hourly_usage.values

model = LinearRegression()
model.fit(time_numeric, passengers)

predicted = model.predict(time_numeric)

plt.figure()
plt.plot(hourly_usage.index, passengers, marker='o', label="Actual")
plt.plot(hourly_usage.index, predicted, linestyle='--', label="Trend Line")
plt.title("Passenger Usage Trend Estimation")
plt.xlabel("Time")
plt.ylabel("Passengers")
plt.legend()
plt.tight_layout()
plt.show()

print("Analysis completed successfully!")
