import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import os

# -------------------------------
# 1️⃣ Load cleaned dataset
# -------------------------------
df = pd.read_csv("data/data_processed/cleaning data.csv")

# -------------------------------
# 2️⃣ Gender Encoding
# -------------------------------
df['gender'] = df['gender'].map({
    'Male': 0,
    'Female': 1,
    'Other': 2
})

# -------------------------------
# 3️⃣ Feature Creation (SAFE)
# -------------------------------
df['total_screen_time'] = (
    df['phone_usage_hours'] +
    df['social_media_hours'] +
    df['youtube_hours'] +
    df['gaming_hours']
)

df['health_score'] = df['sleep_hours'] + (df['exercise_minutes'] / 60)

df['study_balance'] = df['study_hours_per_day'] / (df['breaks_per_day'] + 1)

df['focus_efficiency'] = df['focus_score'] / (df['total_screen_time'] + 1)

print("\nBasic features created.")

# -------------------------------
# 4️⃣ Create TARGET (zone)
# -------------------------------
df['zone'] = pd.qcut(
    df['productivity_score'],
    q=5,
    labels=['Extra Low', 'Low', 'Medium', 'High', 'Extra High']
)

print("\nZone distribution:")
print(df['zone'].value_counts())

# -------------------------------
# ❌ REMOVE LEAKAGE COLUMN
# -------------------------------
df = df.drop(columns=['productivity_score'])

print("\nproductivity_score removed (no data leakage)")

# -------------------------------
# 5️⃣ Final Info
# -------------------------------
print("\nFinal Shape:", df.shape)

print("\nFinal Columns:")
print(df.columns.tolist())

# -------------------------------
# 6️⃣ Count New Features
# -------------------------------
original_cols = [
    'age','gender','study_hours_per_day','sleep_hours','phone_usage_hours',
    'social_media_hours','youtube_hours','gaming_hours','breaks_per_day',
    'coffee_intake_mg','exercise_minutes','assignments_completed',
    'attendance_percentage','stress_level','focus_score','final_grade'
]

new_features = [col for col in df.columns if col not in original_cols]

print("\nNew Features Created:")
print(new_features)

print("\nTotal New Features:", len(new_features))

# -------------------------------
# 7️⃣ Show Head
# -------------------------------
print("\nFinal Data Preview:")
print(df.head(10))

# -------------------------------
# 8️⃣ Visualization Folder
# -------------------------------
fig_folder = "reports/figures"
os.makedirs(fig_folder, exist_ok=True)

# -------------------------------
# 9️⃣ Correlation Heatmap
# -------------------------------
numeric_df = df.select_dtypes(include=['int64','float64'])
corr_matrix = numeric_df.corr()

plt.figure(figsize=(12,10))

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap='viridis',
    linewidths=0.5,
    cbar=False,
    annot_kws={"size": 10}   # 👈 annotation font size
)

plt.title("Correlation Heatmap", fontsize=20, loc='left')
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

# White background
plt.gcf().patch.set_facecolor('white')
plt.gca().set_facecolor('white')

# Correct save path
os.makedirs("reports/figures", exist_ok=True)
heatmap_path = os.path.join("reports", "figures", "correlation_heatmap.png")

plt.savefig(heatmap_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print(f"Heatmap saved at: {heatmap_path}")

# -------------------------------
# 🔟 Network Plot
# -------------------------------
G = nx.Graph()

for col in numeric_df.columns:
    G.add_node(col)

threshold = 0.3

for i in range(len(corr_matrix.columns)):
    for j in range(i):
        weight = corr_matrix.iloc[i, j]
        if abs(weight) > threshold:
            G.add_edge(corr_matrix.columns[i], corr_matrix.columns[j], weight=weight)

plt.figure(figsize=(12,10))
pos = nx.spring_layout(G, seed=42)

node_colors = plt.cm.Set3(np.linspace(0, 1, len(G.nodes())))

nx.draw_networkx_nodes(G, pos, node_size=2200, node_color=node_colors, alpha=0.95)

edges = G.edges()
weights = [abs(G[u][v]['weight']) for u,v in edges]

nx.draw_networkx_edges(
    G, pos,
    edge_color=weights,
    edge_cmap=plt.cm.plasma,
    width=2.5,
    alpha=0.8
)

# Improved label font size
nx.draw_networkx_labels(G, pos, font_size=12, font_color='black')

plt.title("Feature Relationship Network", fontsize=20)

# White background
plt.gcf().patch.set_facecolor('white')
plt.gca().set_facecolor('white')

plt.axis('off')

# Correct save path
network_path = os.path.join("reports", "figures", "feature_network_plot.png")

plt.savefig(network_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print(f"Network plot saved at: {network_path}")

# -------------------------------
# 1️⃣1️⃣ Save Final Data
# -------------------------------
df.to_csv("data/data_processed/feature_create.csv", index=False)

print("\nFinal dataset saved successfully (NO DATA LEAKAGE).")