import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
import os

# -------------------------------
# 1️⃣ Load Dataset
# -------------------------------
df = pd.read_csv("data/data_processed/feature_create.csv")

print("Data Shape:", df.shape)
print(df.head(10))
print(df.columns)
print("\nMissing Values:")
print(df.isna().sum())
print("\nInfo:")
print(df.info())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nDescriptive Stats:")
print(df.describe().T)

# -------------------------------
# 2️⃣ Numeric & Categorical Columns
# -------------------------------
numeric_cols = df.select_dtypes(include=['int64','float64']).columns
categorical_cols = df.select_dtypes(include=['object','category']).columns

# -------------------------------
# 3️⃣ Skewness & Kurtosis
# -------------------------------
skew_kurt = df[numeric_cols].agg(['skew','kurtosis']).T
skew_kurt = skew_kurt.reset_index().rename(columns={'index':'Feature'})
print("\nSkewness & Kurtosis:")
print(skew_kurt)

# -------------------------------
# Variance Calculation
# -------------------------------
variance_df = df[numeric_cols].var().reset_index()
variance_df.columns = ['Feature', 'Variance']

print("\nVariance:")
print(variance_df)

# -------------------------------
# Raincloud Plot: Violin + Box + Scatter
# -------------------------------
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os

# Create folder for figures
fig_folder = "reports/figures"
os.makedirs(fig_folder, exist_ok=True)

# Normalize variance for better visualization
variance_df['Normalized_Var'] = (variance_df['Variance'] - variance_df['Variance'].min()) / (variance_df['Variance'].max() - variance_df['Variance'].min())

# Create figure with modern style
sns.set_style("whitegrid")
plt.figure(figsize=(8, 10), facecolor='white')

# ----- 1. Violin Plot (Distribution shape) -----
violin_parts = sns.violinplot(
    y=variance_df['Normalized_Var'],
    inner=None,
    color='lightblue',
    alpha=0.5,
    width=0.9,
    linewidth=1
)

# ----- 2. Box Plot -----
box = sns.boxplot(
    y=variance_df['Normalized_Var'],
    width=0.2,
    color='white',
    boxprops=dict(alpha=0.8, edgecolor='black', linewidth=1.5),
    whiskerprops=dict(color='black', linewidth=1.5),
    capprops=dict(color='black', linewidth=1.5),
    medianprops=dict(color='red', linewidth=2.5),
    flierprops=dict(marker='o', markerfacecolor='gray', markersize=6, alpha=0.6)
)

# ----- 3. Scatter/Strip Plot -----
for i in range(len(variance_df)):
    x_jitter = np.random.normal(0, 0.04, 1)[0]
    plt.scatter(
        x_jitter,
        variance_df['Normalized_Var'].iloc[i], 
        color=plt.cm.coolwarm(variance_df['Normalized_Var'].iloc[i]),
        s=80, alpha=0.8, edgecolor='black', linewidth=0.6, zorder=3
    )

# ----- Mean line -----
mean_val = variance_df['Normalized_Var'].mean()
plt.axhline(
    mean_val,
    color='darkred',
    linestyle='--',
    linewidth=2.5,
    alpha=0.9,
    label=f'Mean Variance Level = {mean_val:.3f}'
)

# ----- Highlight high variance -----
high_var_features = variance_df[variance_df['Normalized_Var'] > mean_val]
for idx, row in high_var_features.iterrows():
    x_jitter = np.random.normal(0, 0.04, 1)[0]
    plt.scatter(
        x_jitter,
        row['Normalized_Var'], 
        color='red',
        s=110,
        edgecolor='black',
        linewidth=1.5,
        zorder=4,
        marker='D',
        alpha=0.9
    )

# ----- Top 3 annotations -----
top3 = variance_df.nlargest(3, 'Normalized_Var')
for idx, row in top3.iterrows():
    plt.annotate(
        f"{row['Feature']}", 
        xy=(0.1, row['Normalized_Var']), 
        xytext=(0.3, row['Normalized_Var'] + 0.05),
        fontsize=11,
        fontweight='bold',
        arrowprops=dict(arrowstyle='->', color='gray', lw=1),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7)
    )

# ----- Labels and Title -----
plt.ylabel("Normalized Variance (Low → High Spread)", fontsize=14, fontweight='bold')
plt.xlabel("Distribution Overview", fontsize=14, fontweight='bold')
plt.title(
    "Variance Analysis of Data", 
    fontsize=17,
    fontweight='bold',
    pad=20,
    loc='left'
)

plt.xticks([])

# ----- Legend -----
plt.legend(
    loc='upper right',
    fontsize=12,
    frameon=True,
    fancybox=True,
    shadow=True
)

# ----- Stats text -----
stats_text = f"""
n = {len(variance_df)} features
Min Var: {variance_df['Normalized_Var'].min():.3f}
Max Var: {variance_df['Normalized_Var'].max():.3f}
Std Dev: {variance_df['Normalized_Var'].std():.3f}
"""
plt.text(
    0.80, 0.05,
    stats_text,
    transform=plt.gca().transAxes,
    fontsize=11,
    verticalalignment='bottom',
    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6)
)

# Layout
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()

# Save plot
path = os.path.join(fig_folder, "variance_raincloud_violin_box_scatter.png")
plt.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print(f"\n✅ Raincloud plot saved at: {path}")
print(f"📊 Plot shows: {len(variance_df)} features with variance distribution")
print(f"🔴 Red diamonds: Features with variance above mean level")
print(f"⭐ Top 3 high variance features annotated")
# -------------------------------
# 4️⃣ Skewness & Kurtosis Bar Plot (Side-by-Side)
# -------------------------------
fig_folder = "reports/figures"
os.makedirs(fig_folder, exist_ok=True)

plt.figure(figsize=(16,8))
bar_width = 0.4
x = np.arange(len(skew_kurt['Feature']))

# Skewness bars
bars1 = plt.bar(x - bar_width/2, skew_kurt['skew'], width=bar_width, color='skyblue', label='Skewness')
# Kurtosis bars
bars2 = plt.bar(x + bar_width/2, skew_kurt['kurtosis'], width=bar_width, color='salmon', label='Kurtosis')

# Bar value labels
for bar in bars1:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        yval + 0.05*np.sign(yval),
        f"{yval:.2f}",
        ha='center',
        va='bottom' if yval>=0 else 'top',
        fontsize=11,
        fontweight='bold'
    )

for bar in bars2:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        yval + 0.05*np.sign(yval),
        f"{yval:.2f}",
        ha='center',
        va='bottom' if yval>=0 else 'top',
        fontsize=11,
        fontweight='bold'
    )

# Labels & title
plt.xticks(x, skew_kurt['Feature'], rotation=45, ha='right', fontsize=11, fontweight='bold')
plt.ylabel("Value", fontsize=13, fontweight='bold')
plt.title("Skewness and Kurtosis of Numeric Features", fontsize=17, fontweight='bold', loc='left')

# Legend
plt.legend(fontsize=12)

# Grid OFF (as you want)
plt.grid(False)

# Save figure
plot_path = os.path.join(fig_folder, "skew_kurt_barplot.png")
plt.tight_layout()
plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print(f"Skewness & Kurtosis plot saved at: {plot_path}")
# -------------------------------
# 5️⃣ Missing Value Percentage
# -------------------------------
missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100
missing_df = pd.DataFrame({'missing_count': missing, 'missing_percent': missing_percent})
print("\nMissing Value Percentage:")
print(missing_df[missing_df['missing_count']>0])

# -------------------------------
# 6️⃣ Outlier Detection (IQR only)
# -------------------------------
outlier_summary = {}

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5*IQR
    upper = Q3 + 1.5*IQR

    # Count outliers
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    outlier_summary[col] = outliers.shape[0]

    # Handle outliers by capping
    df[col] = np.where(df[col] < lower, lower, df[col])
    df[col] = np.where(df[col] > upper, upper, df[col])

# Convert summary to DataFrame
outlier_df = pd.DataFrame(list(outlier_summary.items()), columns=['Feature', 'Outlier_Count'])
print("\nOutlier Summary Before Handling:")
print(outlier_df)


print("\n✅ Outlier detection completed using IQR and handling.")

# -------------------------------
# Select numeric columns
# -------------------------------
numeric_cols = df.select_dtypes(include=['int64','float64']).columns

print("Normality Test (Shapiro-Wilk):\n")

# -------------------------------
# Loop for each column
# -------------------------------
for col in numeric_cols:

    # Normality Test
    stat, p = shapiro(df[col].sample(5000, random_state=42))

    print(f"{col}: p-value = {p:.5f}")

    if p > 0.05:
        print(f"{col} is Normally Distributed \n")
    else:
        print(f"{col} is NOT Normally Distributed \n")

# Ensure figure folder exists
fig_folder = "reports/figures"
os.makedirs(fig_folder, exist_ok=True)

# Define colors for numeric columns
colors = sns.color_palette("Set2", len(numeric_cols))  # unique color har column ke liye

# -------------------------------
# Violin Plots for Numeric Features
# -------------------------------
for i, col in enumerate(numeric_cols):
    plt.figure(figsize=(6,5))
    
    # Modern Violin Plot with unique color per column
    sns.violinplot(
        y=df[col],
        color=colors[i],
        inner='quartile',  # shows median & quartiles
        linewidth=1.5
    )
    
    # Add median line manually
    median_val = df[col].median()
    plt.axhline(median_val, color='black', linestyle='--', linewidth=2, label=f'Median = {median_val:.2f}')
    
    # Titles and labels
    plt.title(f'Violin Plot of {col}', fontsize=14, loc='left', fontweight='bold')
    plt.ylabel(f'{col} values (distribution)', fontsize=12, labelpad=15)  # left label pad for visibility
    
    # Remove grid
    plt.grid(False)
    
    # Tight layout & save
    plt.tight_layout()
    path = os.path.join(fig_folder, f"{col}_violin.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    
    # Show plot
    plt.show()
    
    print(f"Violin plot for {col} saved at: {path}\n")

# -------------------------------
# Kruskal-Wallis H Test (Numeric vs Zone)
# -------------------------------
from scipy.stats import kruskal

target_col = 'zone'  # categorical target
kruskal_results = []

print("\nKruskal-Wallis H Test Results (Numeric features vs Zone):\n")

for col in numeric_cols:
    # Split data by zone levels
    groups = [df[df[target_col] == zone][col] for zone in df[target_col].unique()]
    
    # Perform Kruskal-Wallis test
    stat, p = kruskal(*groups)
    
    kruskal_results.append({'Feature': col, 'H_stat': stat, 'p_value': p})
    
    if p < 0.05:
        result = "Significant difference between zones"
    else:
        result = "No significant difference"
    
    print(f"{col}: H = {stat:.3f}, p = {p:.5f} → {result}")

# -------------------------------
# Convert results to DataFrame
# -------------------------------
kw_df = pd.DataFrame(kruskal_results)
kw_df['Significant'] = kw_df['p_value'] < 0.05

# Sort for better visualization
kw_df = kw_df.sort_values(by='H_stat')

# -------------------------------
# Horizontal Bar Plot
# -------------------------------
fig_folder = "reports/figures"
os.makedirs(fig_folder, exist_ok=True)

plt.figure(figsize=(10,8))

# Bar colors (Significant vs Not Significant)
colors = ['darkorange' if sig else 'lightgray' for sig in kw_df['Significant']]

# Plot
bars = plt.barh(kw_df['Feature'], kw_df['H_stat'], color=colors)

# Value labels on bars
for i, (h, f) in enumerate(zip(kw_df['H_stat'], kw_df['Feature'])):
    plt.text(
        h + 0.02 * max(kw_df['H_stat']),
        i,
        f"{h:.2f}",
        va='center',
        fontsize=11,
        fontweight='bold'
    )

# Labels & title
plt.xlabel("Kruskal-Wallis H-statistic", fontsize=13, fontweight='bold')
plt.ylabel("Features", fontsize=13, fontweight='bold')
plt.title(
    "Kruskal-Wallis Test (Significant Features Highlighted)",
    fontsize=17,
    loc='left',
    fontweight='bold'
)

# Legend (manual)
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='darkorange', label='Significant'),
    Patch(facecolor='lightgray', label='Not Significant')
]
plt.legend(handles=legend_elements, fontsize=12)

# Grid OFF (as requested)
plt.grid(False)

plt.tight_layout()

# Save figure
plot_path = os.path.join(fig_folder, "kruskal_wallis_barplot.png")
plt.savefig(plot_path, dpi=300, bbox_inches='tight', facecolor='white')

plt.show()

print(f"Kruskal-Wallis horizontal bar plot saved at: {plot_path}")
# -------------------------------
# Encode zone (IN-PLACE)
# -------------------------------
zone_mapping = {
    'Extra Low': 0,
    'Low': 1,
    'Medium': 2,
    'High': 3,
    'Extra High': 4
}

df['zone'] = df['zone'].map(zone_mapping)

# -------------------------------
# Calculate Spearman Correlation
# -------------------------------
corr_results = []

for col in numeric_cols:
    if col != 'zone':  # avoid self-correlation
        corr = df[col].corr(df['zone'], method='spearman')
        corr_results.append({
            'Feature': col,
            'Spearman_Correlation': corr
        })

# Convert to DataFrame
corr_df = pd.DataFrame(corr_results)

# Sort by absolute correlation
corr_df['Abs_Corr'] = corr_df['Spearman_Correlation'].abs()
corr_df = corr_df.sort_values(by='Abs_Corr', ascending=False)

# -------------------------------
# Save Results
# -------------------------------
save_path = "data/data_processed/zone_correlation.csv"
os.makedirs("data/data_processed", exist_ok=True)

corr_df.to_csv(save_path, index=False)

print("\nCorrelation Results:")
print(corr_df)

print(f"\nCorrelation file saved at: {save_path}")

# -------------------------------
# Lollipop Plot (Modern Alternative)
# -------------------------------
plt.figure(figsize=(12, 8))

# Take top 20 features
top_n = 20
plot_df = corr_df.head(top_n).copy()

# Sort for better visualization
plot_df = plot_df.sort_values('Spearman_Correlation', ascending=True)

# Create lollipop
plt.hlines(y=plot_df['Feature'], xmin=0, xmax=plot_df['Spearman_Correlation'], 
           color='skyblue', alpha=0.7, linewidth=2)

# Add markers
colors = ['red' if x < 0 else 'green' for x in plot_df['Spearman_Correlation']]
plt.scatter(plot_df['Spearman_Correlation'], plot_df['Feature'], 
            c=colors, s=100, edgecolor='black', linewidth=1, zorder=3)

# Vertical line at zero
plt.axvline(0, color='gray', linestyle='-', linewidth=1, alpha=0.5)

# Labels
plt.xlabel("Spearman Correlation Coefficient", fontsize=12, fontweight='semibold')
plt.ylabel("Features", fontsize=12, fontweight='semibold')
plt.title(f"Feature Correlation with target", 
          fontsize=14, fontweight='bold')

# Add correlation values
for i, (idx, row) in enumerate(plot_df.iterrows()):
    plt.text(row['Spearman_Correlation'] + (0.02 if row['Spearman_Correlation'] > 0 else -0.08), 
             row['Feature'], f"{row['Spearman_Correlation']:.3f}", 
             va='center', fontsize=8)

plt.grid(axis='x', alpha=0.3)
plt.tight_layout()

path = os.path.join(fig_folder, "spearman_correlation_lollipop.png")
plt.savefig(path, dpi=300, bbox_inches='tight')
plt.show()
print(f"✅ Lollipop plot saved: {path}")

print("\nColumn Data Types:\n")
print(df.dtypes)

# -------------------------------
# Ensure save folder exists
# -------------------------------
save_folder = "data/data_processed"
os.makedirs(save_folder, exist_ok=True)

# -------------------------------
# Select Numeric Columns
# -------------------------------
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

# Remove target from feature list (important)
target_col = 'zone'
numeric_cols = [col for col in numeric_cols if col != target_col]

# -------------------------------
# 1️⃣ Correlation Matrix (Spearman)
# -------------------------------
corr_matrix = df[numeric_cols].corr(method='spearman')

print("\nCorrelation Matrix:")
print(corr_matrix)

# Save full correlation matrix
corr_matrix_path = os.path.join(save_folder, "multivariate_correlation_matrix.csv")
corr_matrix.to_csv(corr_matrix_path)

print(f"\n✅ Correlation matrix saved at: {corr_matrix_path}")

# -------------------------------
# 2️⃣ Extract High Correlation Pairs
# -------------------------------
threshold = 0.8

high_corr_list = []

for i in range(len(corr_matrix.columns)):
    for j in range(i):
        col1 = corr_matrix.columns[i]
        col2 = corr_matrix.columns[j]
        corr_val = corr_matrix.iloc[i, j]

        if abs(corr_val) > threshold:
            high_corr_list.append({
                'Feature_1': col1,
                'Feature_2': col2,
                'Correlation': corr_val
            })

# Convert to DataFrame
high_corr_df = pd.DataFrame(high_corr_list)

# Sort by absolute correlation
if not high_corr_df.empty:
    high_corr_df['Abs_Corr'] = high_corr_df['Correlation'].abs()
    high_corr_df = high_corr_df.sort_values(by='Abs_Corr', ascending=False)

print("\nHighly Correlated Feature Pairs:")
print(high_corr_df)

# Save high correlation pairs
high_corr_path = os.path.join(save_folder, "high_correlation_pairs.csv")
high_corr_df.to_csv(high_corr_path, index=False)

print(f"\n✅ High correlation pairs saved at: {high_corr_path}")

# -------------------------------
# 3️⃣ Suggest Features to Drop
# -------------------------------
to_drop = set()

for i in range(len(corr_matrix.columns)):
    for j in range(i):
        if abs(corr_matrix.iloc[i, j]) > threshold:
            colname = corr_matrix.columns[i]
            to_drop.add(colname)

to_drop = list(to_drop)

drop_df = pd.DataFrame({'Feature_to_Drop': to_drop})

print("\nSuggested Features to Drop (Multicollinearity):")
print(drop_df)

# Save drop list
drop_path = os.path.join(save_folder, "features_to_drop_multicollinearity.csv")
drop_df.to_csv(drop_path, index=False)

print(f"\n✅ Drop feature list saved at: {drop_path}")

# -------------------------------
# 4️⃣ Summary
# -------------------------------
print("\n📊 SUMMARY:")
print(f"Total Numeric Features: {len(numeric_cols)}")
print(f"Highly Correlated Pairs Found: {len(high_corr_df)}")
print(f"Features Suggested to Drop: {len(to_drop)}")

# -------------------------------
# Method 1: Clustered Heatmap (Most Aesthetic)
# -------------------------------
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

g = sns.clustermap(
    corr_matrix, 
    method='ward',
    metric='euclidean',
    cmap='coolwarm',
    center=0,
    figsize=(16, 14),
    dendrogram_ratio=0.15,
    cbar_pos=(0.02, 0.8, 0.03, 0.18),
    linewidths=0.5,
    linecolor='white',
    square=True,
    annot=False,
    fmt='.2f',
    annot_kws={'size': 8},
    cbar_kws={
        "shrink": 0.8,
        "label": "Spearman Correlation",
        "orientation": "vertical"
    }
)

# Title
g.fig.suptitle(
    'Clustered Correlation Matrix of Features', 
    fontsize=18,
    fontweight='bold',
    y=1.02,
    color='darkblue'
)

# Labels
g.ax_heatmap.set_xlabel('Features', fontsize=12, fontweight='medium')
g.ax_heatmap.set_ylabel('Features', fontsize=12, fontweight='medium')

# Tick formatting
g.ax_heatmap.set_xticklabels(
    g.ax_heatmap.get_xticklabels(), 
    rotation=45,
    ha='right',
    fontsize=9
)
g.ax_heatmap.set_yticklabels(
    g.ax_heatmap.get_yticklabels(),
    rotation=0,
    fontsize=9
)

# -------------------------------
# Ensure directory exists
# -------------------------------
save_dir = "reports/figures"
os.makedirs(save_dir, exist_ok=True)

# -------------------------------
# SAVE (FINAL FIX)
# -------------------------------
save_path = os.path.join(save_dir, "clustered_correlation_heatmap.png")

g.fig.savefig(
    save_path,
    dpi=300,
    bbox_inches='tight',
    facecolor='white'
)

# IMPORTANT: close figure after saving
plt.close(g.fig)

# Show (optional - comment out if still issue)
# plt.show()

print(f"✅ Figure successfully saved at: {save_path}")

# -------------------------------
# Summary
# -------------------------------
print("\n" + "="*60)
print("📊 ALL FIGURES SAVED SUCCESSFULLY")
print("="*60)
print(f"📍 Location: {save_dir}")
print("\nSaved Files:")
print("1. clustered_correlation_heatmap.png - Clustered heatmap (Best for patterns)")
# -------------------------------
# Dataset info
# -------------------------------
print("\n📊 Original Shape:", df.shape)
print("🧠 Original Columns:", list(df.columns))

# -------------------------------
# Remove Unwanted Columns
# -------------------------------
cols_to_remove = ['health_score']

df = df.drop(columns=[col for col in cols_to_remove if col in df.columns])

print("\n🗑️ After Removing health_score:")
print("Shape:", df.shape)
print("Columns:", list(df.columns))

# -------------------------------
# Remove multicollinearity features
# -------------------------------
drop_path = "data/data_processed/features_to_drop_multicollinearity.csv"

if os.path.exists(drop_path):
    drop_df = pd.read_csv(drop_path)
    drop_cols = drop_df['Feature_to_Drop'].tolist()

    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    print("\n🧹 After Removing Multicollinearity Features:")
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))

# -------------------------------
# Save Final Clean Dataset
# -------------------------------
save_folder = "data/data_processed"
os.makedirs(save_folder, exist_ok=True)

final_path = os.path.join(save_folder, "EDA.csv")

df.to_csv(final_path, index=False)

print(f"\n✅ Final cleaned dataset saved at: {final_path}")
print(f"📊 Final Shape: {df.shape}")
print(f"🧠 Final Columns: {list(df.columns)}")

