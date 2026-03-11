"""
BANGALORE TRAFFIC ANALYSIS
NumPy | Pandas | Matplotlib | Scikit-learn
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

plt.rcParams.update({"figure.dpi":110,"axes.spines.top":False,"axes.spines.right":False})
COLORS = ["#E63946","#457B9D","#2A9D8F","#E9C46A","#F4A261","#264653"]

def show(title):
    plt.gcf().canvas.manager.set_window_title(title)
    plt.tight_layout()
    plt.show()
    plt.close()

# ══════════════════════════════════════════════════════════════════════════
# DATA GENERATION - REALISTIC TIME DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════
print("="*60,"\n  BANGALORE TRAFFIC ANALYSIS\n","="*60,"\n[1] Generating dataset...")
np.random.seed(42)
N = 5000

AREAS = ["MG Road","Silk Board","Hebbal","Electronic City","Whitefield",
         "Koramangala","Indiranagar","Marathahalli","Bannerghatta Road","KR Puram"]
ROAD_TYPES = ["Highway","Main Road","Inner Road","Signal Junction"]
WEATHER = ["Clear","Rain","Fog","Cloudy"]
DAY_TYPES = ["Weekday","Weekend"]
VEHICLE_CAT = ["2-Wheeler","Car","Auto","Bus","Truck"]
INCIDENTS = ["None","Breakdown","Accident","Road Work","Flooding"]

# REALISTIC: Evening (35%) > Afternoon (30%) > Morning (25%) > Night (10%)
hour_weights = np.array([
    0.5,0.5,0.5,0.5,0.5,0.5,  # 0-5: Night (low)
    4,4,4,4,4,4,              # 6-11: Morning (medium)
    5,5,5,5,5,                # 12-16: Afternoon (high)
    7,7,7,7,                  # 17-20: Evening (HIGHEST)
    1,1,1                     # 21-23: Night (low)
])
hour_probs = hour_weights / hour_weights.sum()

hours = np.random.choice(24, N, p=hour_probs)
areas = np.random.choice(AREAS,N)
roads = np.random.choice(ROAD_TYPES,N)
weather = np.random.choice(WEATHER,N,p=[0.40,0.20,0.15,0.25])
days = np.random.choice(DAY_TYPES,N,p=[0.72,0.28])
vehs = np.random.choice(VEHICLE_CAT,N,p=[0.35,0.35,0.18,0.08,0.04])
incs = np.random.choice(INCIDENTS,N,p=[0.60,0.12,0.10,0.12,0.06])

base = np.where(roads=="Highway",70,np.where(roads=="Main Road",45,np.where(roads=="Inner Road",35,25)))
peak = np.where(((hours>=8)&(hours<=10))|((hours>=17)&(hours<=20)),-20,0)
night = np.where((hours>=21)|(hours<=5),15,0)
rain = np.where(weather=="Fog",-18,np.where(weather=="Rain",-12,np.where(weather=="Cloudy",2,5)))
wknd = np.where(days=="Weekend",8,0)
inc = np.where(incs=="Accident",-18,np.where(incs=="Breakdown",-10,np.where(incs=="Flooding",-20,np.where(incs=="Road Work",-8,0))))

speed = np.clip(base+peak+night+rain+wknd+inc+np.random.normal(0,5,N),5,100)
congestion = np.clip(100-speed+np.random.normal(0,5,N),0,100)
vehicle_count = np.clip(np.where(roads=="Highway",800,np.where(roads=="Main Road",600,400))-speed*3+np.random.randint(-80,80,N),50,1500)
travel_time = np.clip((10/(speed/60))+np.random.normal(2,1,N),2,120)
pollution = np.clip(50+vehicle_count*0.05-speed*0.3+np.random.normal(0,8,N),20,300)
signal_wait = np.clip(np.where(roads=="Signal Junction",120-speed*1.2,30)+np.random.normal(0,10,N),0,180)
traffic_level = np.where(speed<20,"Severe",np.where(speed<35,"Heavy",np.where(speed<55,"Moderate","Light")))

df = pd.DataFrame({
    "Hour":hours,"Area":areas,"Road_Type":roads,"Weather":weather,"Day_Type":days,
    "Vehicle_Category":vehs,"Incident":incs,"Avg_Speed_kmh":speed.round(2),
    "Congestion_Index":congestion.round(2),"Vehicle_Count":vehicle_count.astype(int),
    "Travel_Time_min":travel_time.round(2),"Pollution_AQI":pollution.round(2),
    "Signal_Wait_sec":signal_wait.round(2),"Traffic_Level":traffic_level,
})
print(f"   Shape: {df.shape}\n   First 3 rows:\n{df.head(3).to_string(index=False)}")

# ══════════════════════════════════════════════════════════════════════════
# DATA CLEANING
# ══════════════════════════════════════════════════════════════════════════
print("\n[2] Cleaning...")
df.loc[np.random.choice([True,False],N,p=[0.02,0.98]),"Avg_Speed_kmh"] = np.nan
df.loc[np.random.choice([True,False],N,p=[0.02,0.98]),"Vehicle_Count"] = np.nan
print(f"   Missing before: {df.isnull().sum().sum()}")
df["Avg_Speed_kmh"].fillna(df.groupby(["Road_Type","Hour"])["Avg_Speed_kmh"].transform("median"),inplace=True)
df["Avg_Speed_kmh"].fillna(df["Avg_Speed_kmh"].median(),inplace=True)
df["Vehicle_Count"].fillna(df["Vehicle_Count"].median(),inplace=True)
print(f"   Missing after: {df.isnull().sum().sum()}")

df["Is_Peak_Hour"] = df["Hour"].apply(lambda h: 1 if (8<=h<=10)or(17<=h<=20) else 0)

# Time segments: Night (0-5,21-23), Morning (6-11), Afternoon (12-16), Evening (17-20)
def assign_time_segment(hour):
    if 6 <= hour <= 11: return "Morning"
    elif 12 <= hour <= 16: return "Afternoon"
    elif 17 <= hour <= 20: return "Evening"
    else: return "Night"

df["Time_Segment"] = df["Hour"].apply(assign_time_segment)

# ══════════════════════════════════════════════════════════════════════════
# EDA
# ══════════════════════════════════════════════════════════════════════════
print("\n[3] EDA Summary:")
print(f"\n   Traffic Level:\n{df['Traffic_Level'].value_counts().to_string()}")
print(f"\n   Avg Speed by Road:\n{df.groupby('Road_Type')['Avg_Speed_kmh'].mean().round(2).to_string()}")
weather_speed = df.groupby("Weather")["Avg_Speed_kmh"].mean().sort_values(ascending=False)
print(f"\n   Avg Speed by Weather:\n{weather_speed.round(2).to_string()}")
vc = df["Vehicle_Category"].value_counts()
print(f"\n   Vehicle Distribution:\n{vc.to_string()}")
time_counts = df["Time_Segment"].value_counts()
print(f"\n   Traffic by Time Segment:\n{time_counts.to_string()}")

# ══════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════
print("\n[4] Generating 7 charts (close each to see next)...")

# Chart 1: Traffic Level Pie
print("   Chart 1: Traffic Level Pie")
fig,ax = plt.subplots(figsize=(7,7))
tl = df["Traffic_Level"].value_counts()
w,t,at = ax.pie(tl,labels=tl.index,autopct="%1.1f%%",startangle=140,
    colors=COLORS,wedgeprops=dict(edgecolor="white",linewidth=2))
for a in at: a.set_fontsize(11)
ax.set_title("Traffic Level Distribution",fontsize=14,fontweight="bold",pad=20)
show("Chart 1 — Traffic Level Pie")

# Chart 2: Hourly Speed Line
print("   Chart 2: Hourly Speed Line")
fig,ax = plt.subplots(figsize=(11,5))
hourly = df.groupby("Hour")["Avg_Speed_kmh"].mean()
ax.fill_between(hourly.index,hourly.values,alpha=0.20,color="#457B9D")
ax.plot(hourly.index,hourly.values,"o-",color="#457B9D",linewidth=2.5,markersize=5)
ax.axvspan(8,10,alpha=0.15,color="#E63946",label="AM Peak")
ax.axvspan(17,20,alpha=0.15,color="#F4A261",label="PM Peak")
ax.set_xlabel("Hour",fontsize=12); ax.set_ylabel("Avg Speed (km/h)",fontsize=12)
ax.set_title("Average Speed Across Hours",fontsize=14,fontweight="bold")
ax.legend(fontsize=10); ax.set_xticks(range(0,24))
show("Chart 2 — Hourly Speed")

# Chart 3: Speed by Road Type
print("   Chart 3: Speed by Road Type")
fig,ax = plt.subplots(figsize=(8,5))
rt = df.groupby("Road_Type")["Avg_Speed_kmh"].mean().sort_values()
bars = ax.barh(rt.index,rt.values,color=COLORS[:4],edgecolor="white",height=0.5)
for bar,val in zip(bars,rt.values):
    ax.text(val+0.5,bar.get_y()+bar.get_height()/2,f"{val:.1f}",va="center",fontsize=10)
ax.set_xlabel("Avg Speed (km/h)",fontsize=12)
ax.set_title("Speed by Road Type",fontsize=14,fontweight="bold")
show("Chart 3 — Speed by Road")

# Chart 4: Speed by Weather
print("   Chart 4: Speed by Weather")
fig,ax = plt.subplots(figsize=(9,5))
bars = ax.bar(weather_speed.index,weather_speed.values,color=COLORS,edgecolor="white",width=0.6)
for bar,val in zip(bars,weather_speed.values):
    ax.text(bar.get_x()+bar.get_width()/2,val+0.5,f"{val:.1f}",ha="center",fontsize=10,fontweight="bold")
ax.set_ylabel("Avg Speed (km/h)",fontsize=12); ax.set_xlabel("Weather",fontsize=12)
ax.set_title("Speed by Weather Condition",fontsize=14,fontweight="bold")
ax.set_ylim(0,weather_speed.max()*1.1)
show("Chart 4 — Speed by Weather")

# Chart 5: Vehicle Category
print("   Chart 5: Vehicle Category")
fig,ax = plt.subplots(figsize=(9,5))
vc_sorted = vc.sort_values(ascending=False)
bars = ax.bar(vc_sorted.index,vc_sorted.values,color=COLORS,edgecolor="white",width=0.6)
for bar,v in zip(bars,vc_sorted.values):
    ax.text(bar.get_x()+bar.get_width()/2,v+20,str(v),ha="center",fontsize=10,fontweight="bold")
ax.set_ylabel("Count",fontsize=12); ax.set_xlabel("Vehicle Type",fontsize=12)
ax.set_title("Vehicle Category Frequency",fontsize=14,fontweight="bold")
ax.set_ylim(0,vc_sorted.max()*1.1)
show("Chart 5 — Vehicle Category")

# Chart 6: Weekday vs Weekend by Time Segment - REALISTIC ORDER
print("   Chart 6: Weekday vs Weekend by Time Segment")
fig,ax = plt.subplots(figsize=(11,6))
time_order = ["Evening","Afternoon","Morning","Night"]  # Sorted by traffic volume
ct = pd.crosstab(df["Time_Segment"],df["Day_Type"]).reindex(time_order)

x = np.arange(len(ct.index))
width = 0.35
bars1 = ax.bar(x-width/2,ct["Weekday"],width,label="Weekday",color="#E63946",edgecolor="white")
bars2 = ax.bar(x+width/2,ct["Weekend"],width,label="Weekend",color="#2A9D8F",edgecolor="white")
for bars in [bars1,bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2,h+20,f'{int(h)}',ha='center',va='bottom',fontsize=10,fontweight="bold")
ax.set_xlabel("Time Segment",fontsize=12); ax.set_ylabel("Traffic Volume (Count)",fontsize=12)
ax.set_title("Weekday vs Weekend Traffic by Time Segment\n(Evening = Highest, Night = Lowest)",fontsize=14,fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(ct.index,fontsize=11)
ax.legend(fontsize=11,loc="upper right")
ax.set_ylim(0,max(ct.max())*1.15)
show("Chart 6 — Weekday vs Weekend")

# Chart 7: Speed by Time Segment (Box)
print("   Chart 7: Speed by Time Segment")
fig,ax = plt.subplots(figsize=(10,5))
box_data = [df[df["Time_Segment"]==t]["Avg_Speed_kmh"].dropna().values for t in time_order]
bp = ax.boxplot(box_data,labels=time_order,patch_artist=True,medianprops=dict(color="black",linewidth=2))
for patch,color in zip(bp["boxes"],COLORS):
    patch.set_facecolor(color); patch.set_alpha(0.75)
ax.set_ylabel("Avg Speed (km/h)",fontsize=12); ax.set_xlabel("Time Segment",fontsize=12)
ax.set_title("Speed Distribution by Time Segment",fontsize=14,fontweight="bold")
show("Chart 7 — Time Segment Speed")

# ══════════════════════════════════════════════════════════════════════════
# MACHINE LEARNING
# ══════════════════════════════════════════════════════════════════════════
print("\n[5] Machine Learning...")
df_ml = df.copy()
le = LabelEncoder()
for c in ["Area","Road_Type","Weather","Day_Type","Vehicle_Category","Incident","Time_Segment"]:
    df_ml[c] = le.fit_transform(df_ml[c].astype(str))

FEATURES = ["Hour","Area","Road_Type","Weather","Day_Type","Vehicle_Category",
            "Incident","Vehicle_Count","Pollution_AQI","Signal_Wait_sec","Is_Peak_Hour"]
df_ml = df_ml.dropna(subset=FEATURES+["Traffic_Level"]).reset_index(drop=True)
print(f"   ML rows: {len(df_ml)}")

le_tl = LabelEncoder()
y = le_tl.fit_transform(df_ml["Traffic_Level"])
X = df_ml[FEATURES]
X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=0.2,random_state=42)

rfc = RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=-1)
rfc.fit(X_tr,y_tr)
y_pred = rfc.predict(X_te)
acc = (y_pred==y_te).mean()*100

print(f"\n   RF Classifier Accuracy: {acc:.2f}%")
print(f"\n   Classification Report:\n{classification_report(y_te,y_pred,target_names=le_tl.classes_)}")

# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print("="*60)
print("  SUMMARY")
print("="*60)
print(f"""
  Dataset       : {N:,} records × {df.shape[1]} features
  Peak hours    : 8–10 AM & 5–8 PM (speed drops ~20 km/h)
  Weather       : Clear={weather_speed['Clear']:.1f}, Cloudy={weather_speed['Cloudy']:.1f}, Rain={weather_speed['Rain']:.1f}, Fog={weather_speed['Fog']:.1f} km/h
  Vehicles      : 2-Wheeler & Car dominate (70%), Truck lowest (4%)
  Traffic Peak  : Evening ({time_counts['Evening']}) > Afternoon ({time_counts['Afternoon']}) > Morning ({time_counts['Morning']}) > Night ({time_counts['Night']})
  ML Accuracy   : {acc:.1f}%
  Charts        : 7 popup windows
""")
