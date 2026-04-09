import pandas as pd
import numpy as np
import os
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Lasso

# -------------------------------
# Load Data
# -------------------------------
df = pd.read_csv("data/data_processed/final_feature_engineered.csv")
print("📊 Original Shape:", df.shape)

# -------------------------------
# Separate Features & Target
# -------------------------------
target_col = 'zone'
X = df.drop(columns=[target_col])
y = df[target_col]

# -------------------------------
# Step 1: Remove Constant Features
# -------------------------------
constant_cols = [col for col in X.columns if X[col].nunique() <= 1]
X = X.drop(columns=constant_cols)
print("\n✅ After removing constant features:", X.shape)
print("Remaining Features:", list(X.columns))

# -------------------------------
# Step 2: Remove Highly Correlated Features
# -------------------------------
corr_matrix = X.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.8)]
X = X.drop(columns=to_drop)
print("\n✅ After removing highly correlated features:", X.shape)
print("Remaining Features:", list(X.columns))

# -------------------------------
# Step 3: Correlation with Target
# -------------------------------
corr_with_target = X.corrwith(y).abs()
threshold = 0.01  # Minimal correlation threshold
selected_corr_features = corr_with_target[corr_with_target > threshold].index
X = X[selected_corr_features]
print("\n✅ After filtering by correlation with target:", X.shape)
print("Selected Features:", list(X.columns))

# -------------------------------
# Step 4: Statistical Selection using SelectKBest
# -------------------------------
k = min(10, X.shape[1])  # Select top k features
selector = SelectKBest(score_func=f_regression, k=k)
X_new = selector.fit_transform(X, y)
selected_kbest_features = X.columns[selector.get_support()]
X = pd.DataFrame(X_new, columns=selected_kbest_features)
print("\n✅ After SelectKBest:", X.shape)
print("Selected Features:", list(selected_kbest_features))

# -------------------------------
# Step 5: Embedded Method using Lasso
# -------------------------------
lasso = Lasso(alpha=0.01, random_state=42)
lasso.fit(X, y)
selected_lasso_features = X.columns[lasso.coef_ != 0]
X = X[selected_lasso_features]
print("\n✅ After Lasso Selection:", X.shape)
print("Final Selected Features:", list(selected_lasso_features))

# -------------------------------
# Combine with Target
# -------------------------------
final_selected_df = pd.concat([X, y.reset_index(drop=True)], axis=1)
print("\n📊 Final Dataset Shape:", final_selected_df.shape)

# -------------------------------
# Save Final Dataset
# -------------------------------
save_path = "data/data_processed/final_selected_features.csv"
os.makedirs("data/data_processed", exist_ok=True)
final_selected_df.to_csv(save_path, index=False)
print(f"\n💾 Dataset saved successfully at: {save_path}")

import matplotlib.pyplot as plt
import seaborn as sns
from math import pi
from scipy.stats import gaussian_kde
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

# Create reports/figures directory if not exists
figures_dir = "reports/figures"
os.makedirs(figures_dir, exist_ok=True)

# ============================================================================
# PLOT 1: Correlation Heatmap (Final Selected Features)
# ============================================================================
plt.figure(figsize=(12, 10), dpi=300)
sns.set_style("white")

# Calculate correlation matrix for final selected features
final_corr_matrix = X.corr()

# Create mask for upper triangle
mask = np.triu(np.ones_like(final_corr_matrix, dtype=bool))

# Create heatmap with custom colors
heatmap = sns.heatmap(final_corr_matrix, 
                      mask=mask,
                      annot=True, 
                      fmt='.2f',
                      cmap='RdBu_r',  # Red-Blue color map (modern)
                      center=0,
                      square=True,
                      linewidths=1,
                      linecolor='white',
                      cbar_kws={"shrink": 0.8, "aspect": 20, "pad": 0.02},
                      annot_kws={'size': 9, 'weight': 'bold'})

# Customize title and labels
plt.title('Feature Correlation Matrix (Final Selected Features)', 
          fontsize=16, 
          fontweight='bold', 
          pad=20,
          color='#2c3e50')

plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)

# Adjust layout
plt.tight_layout()

# Save heatmap
heatmap_path = os.path.join(figures_dir, 'final_correlation_heatmap.png')
plt.savefig(heatmap_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()  # ✅ SHOW PLOT
print(f"✅ Correlation heatmap saved: {heatmap_path}")

# ============================================================================
# PLOT 2: Radar Chart (Feature Profile by Zone)
# ============================================================================
# Calculate mean values for each zone
zone_means = pd.concat([X, y.reset_index(drop=True)], axis=1).groupby('zone').mean()
categories = X.columns.tolist()
N = len(categories)

# Calculate angles for radar chart
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

# Create figure with high DPI
fig, ax = plt.subplots(figsize=(10, 10), 
                       dpi=300,
                       subplot_kw=dict(projection='polar'))

# Modern color palette for different zones
zone_colors = {
    1: '#FF6B6B',  # Coral Red
    2: '#4ECDC4',  # Turquoise
    3: '#45B7D1',  # Sky Blue
    4: '#96CEB4',  # Sage Green
    5: '#FFEAA7',  # Light Yellow
    6: '#DDA0DD'   # Plum
}

# Plot each zone
for idx, zone in enumerate(zone_means.index):
    values = zone_means.loc[zone, categories].values.tolist()
    values += values[:1]
    
    # Get color for this zone
    color = zone_colors.get(zone, f'C{idx}')
    
    # Plot line and fill
    ax.plot(angles, values, 'o-', linewidth=2.5, color=color, label=f'Zone {zone}')
    ax.fill(angles, values, alpha=0.15, color=color)

# Customize radar chart
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=9, weight='bold')
ax.set_ylim(0, max([max(zone_means.loc[z, categories]) for z in zone_means.index]) * 1.1)
ax.set_yticks([])  # Hide radial ticks for cleaner look
ax.grid(True, linestyle='--', alpha=0.5)

# Add title
plt.title('Feature Profile by Zone', 
          fontsize=16, 
          fontweight='bold', 
          pad=25,
          color='#2c3e50')

# Add legend
plt.legend(loc='upper right', 
          bbox_to_anchor=(1.2, 1.1),
          fontsize=10,
          frameon=True,
          fancybox=True,
          shadow=True)

# Save radar chart
radar_path = os.path.join(figures_dir, 'radar_chart_zones.png')
plt.savefig(radar_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()  # ✅ SHOW PLOT
print(f"✅ Radar chart saved: {radar_path}")

# ============================================================================
# PLOT 3: Ridge Plot (Distribution of Features)
# ============================================================================
# Create figure with subplots
fig, axes = plt.subplots(len(X.columns), 1, 
                         figsize=(14, 2.5 * len(X.columns)), 
                         dpi=300,
                         sharex=True)

# Handle single feature case
if len(X.columns) == 1:
    axes = [axes]

# Modern color palette for ridge plot
ridge_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', 
                '#F39C12', '#9B59B6', '#1ABC9C', '#E74C3C', '#3498DB', '#2ECC71']

for idx, col in enumerate(X.columns):
    # Create density estimation
    density = gaussian_kde(X[col])
    xs = np.linspace(X[col].min(), X[col].max(), 200)
    ys = density(xs)
    
    # Normalize height for better visualization
    ys = ys / ys.max() * 0.8
    
    # Fill area under curve
    axes[idx].fill_between(xs, ys, alpha=0.7, 
                          color=ridge_colors[idx % len(ridge_colors)])
    
    # Add feature name on y-axis
    axes[idx].set_ylabel(col, rotation=0, ha='right', va='center', 
                        fontsize=10, fontweight='bold')
    
    # Customize spines
    axes[idx].spines['top'].set_visible(False)
    axes[idx].spines['right'].set_visible(False)
    axes[idx].spines['left'].set_visible(False)
    axes[idx].set_yticks([])
    
    # Add mean line
    mean_val = X[col].mean()
    axes[idx].axvline(x=mean_val, color='red', linestyle='--', 
                     alpha=0.5, linewidth=1.5)
    
    # Add subtle grid
    axes[idx].grid(True, alpha=0.2, axis='x')

# Customize x-axis
axes[-1].set_xlabel('Feature Value', fontsize=12, fontweight='bold')

# Add main title
fig.suptitle('Feature Distributions', 
             fontsize=16, 
             fontweight='bold', 
             y=0.995,
             color='#2c3e50')

# Adjust spacing between subplots
plt.subplots_adjust(hspace=0.1)

# Save ridge plot
ridge_path = os.path.join(figures_dir, 'ridge_plot_distributions.png')
plt.savefig(ridge_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.show()  # ✅ SHOW PLOT
print(f"✅ Ridge plot saved: {ridge_path}")

# ============================================================================
# PLOT 4: Sunburst Chart (Interactive - saves as HTML)
# ============================================================================
# Prepare hierarchical data for sunburst
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': np.abs(lasso.coef_),
    'Correlation': X.corrwith(y).values
})

# Normalize importance for better visualization
feature_importance['Importance_Normalized'] = (feature_importance['Importance'] / 
                                                feature_importance['Importance'].sum() * 100)

# Create sunburst chart with modern styling
fig = px.sunburst(feature_importance, 
                  path=['Feature'], 
                  values='Importance_Normalized',
                  color='Correlation',
                  color_continuous_scale='RdYlBu_r',  # Modern color scale
                  title='<b>Feature Importance Sunburst Chart</b>',
                  hover_data={'Feature': True, 
                             'Importance': ':.4f', 
                             'Correlation': ':.3f',
                             'Importance_Normalized': ':.1f%%'})

# Update layout for modern look
fig.update_layout(
    title={
        'text': 'Feature Importance Distribution (Lasso Coefficients)',
        'x': 0.5,
        'xanchor': 'center',
        'font': {'size': 18, 'family': 'Arial', 'color': '#2c3e50'}
    },
    width=900,
    height=900,
    font=dict(family="Arial", size=12, color="#2c3e50"),
    paper_bgcolor='white',
    plot_bgcolor='white'
)

# Update colorbar
fig.update_coloraxes(colorbar_title_text="Correlation with Target")

# Save as HTML (interactive)
sunburst_html_path = os.path.join(figures_dir, 'sunburst_chart.html')
fig.write_html(sunburst_html_path)
fig.show()  # ✅ SHOW PLOT (Interactive)
print(f"✅ Sunburst chart saved (interactive HTML): {sunburst_html_path}")

# Also save as static PNG (requires kaleido)
try:
    sunburst_png_path = os.path.join(figures_dir, 'sunburst_chart.png')
    fig.write_image(sunburst_png_path, width=900, height=900, scale=2)
    print(f"✅ Sunburst chart saved (static PNG): {sunburst_png_path}")
except:
    print("⚠️ Kaleido not installed. Static PNG for sunburst not saved (HTML saved successfully)")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*60)
print("📊 ALL PLOTS SAVED SUCCESSFULLY!")
print("="*60)
print(f"📍 Location: {os.path.abspath(figures_dir)}")
print("\nSaved files:")
print(f"  1. correlation_heatmap.png (DPI: 300)")
print(f"  2. radar_chart_zones.png (DPI: 300)")
print(f"  3. ridge_plot_distributions.png (DPI: 300)")
print(f"  4. sunburst_chart.html (Interactive)")
print(f"  5. sunburst_chart.png (Static, if kaleido installed)")
print("="*60)

# Display the saved paths
print("\n📁 You can find these plots in: 'reports/figures/' directory")