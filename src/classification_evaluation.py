import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, recall_score, classification_report
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

# -------------------------------
# Load Data
# -------------------------------
df = pd.read_csv("data/data_processed/final_selected_features.csv")

print("📊 Dataset Shape:", df.shape)
print(df.head(10))

# -------------------------------
# Separate Features & Target
# -------------------------------
target_col = 'zone'
X = df.drop(columns=[target_col])
y = df[target_col]

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Define Best CatBoost Model
# -------------------------------
model = CatBoostClassifier(
    depth=6,
    iterations=500,
    learning_rate=0.1,
    l2_leaf_reg=3,
    random_state=42,
    verbose=0
)

# -------------------------------
# Cross Validation (Check Overfitting)
# -------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')

print("\n📊 Cross Validation Accuracy Scores:", cv_scores)
print("✅ Mean CV Accuracy:", np.mean(cv_scores))

# -------------------------------
# Train Model
# -------------------------------
model.fit(X_train, y_train)

# -------------------------------
# Prediction
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# Evaluation
# -------------------------------
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
rec = recall_score(y_test, y_pred, average='weighted')

print("\n📊 Model Performance on Test Data")
print("====================================")
print(f"Accuracy : {acc:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"Recall   : {rec:.4f}")

print("\n📄 Classification Report:\n")
print(classification_report(y_test, y_pred))

# -------------------------------
# Smart Feedback System (CLIENT VALUE 🔥)
# -------------------------------
print("\n💡 MODEL FEEDBACK:")
print("====================================")

if acc >= 0.90:
    print("✅ Excellent Model Performance! Model is highly reliable.")
elif acc >= 0.80:
    print("👍 Good Performance, but can be improved.")
    print("🔧 Suggestion: Try more feature engineering or tuning.")
else:
    print("⚠️ Model performance is low.")
    print("🔧 Improve features, remove noise, or tune hyperparameters.")

# -------------------------------
# Feature Importance
# -------------------------------
importance = model.get_feature_importance()
features = X.columns

feat_imp = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print("\n🔥 Top Important Features:")
print(feat_imp.head(10))


# -------------------------------
# Create Folder (if not exists)
# -------------------------------
save_dir = "data/data_processed"
os.makedirs(save_dir, exist_ok=True)

# -------------------------------
# Save Model
# -------------------------------
model_path = os.path.join(save_dir, "final_catboost_model.pkl")
joblib.dump(model, model_path)

print(f"\n💾 Model saved at: {model_path}")

# ================================================================
# 🎨 MODERN EVALUATION PLOTS (6 Individual High-Quality Plots)
# ================================================================

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, roc_auc_score
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.metrics import log_loss, cohen_kappa_score, matthews_corrcoef, balanced_accuracy_score
from sklearn.preprocessing import label_binarize
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_score, recall_score, f1_score
from itertools import cycle
import os

# Create reports/figures directory
figures_dir = "reports/figures"
os.makedirs(figures_dir, exist_ok=True)

# Set style for modern look
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 9

# Get unique classes
classes = np.unique(y)
n_classes = len(classes)

# Binarize the target for multi-class ROC/PR
y_test_bin = label_binarize(y_test, classes=classes)
y_pred_proba = model.predict_proba(X_test)

print("\n" + "="*60)
print("🎨 GENERATING 6 MODERN EVALUATION PLOTS")
print("="*60)

# ================================================================
# PLOT 1: AUC-ROC Curves (Multi-class) - White Background
# ================================================================
print("📊 Plot 1/6: Generating AUC-ROC Curves...")

fig1, ax1 = plt.subplots(figsize=(10, 8), facecolor='white')  # Figure background white
ax1.set_facecolor('white')  # Axes background white

colors = cycle(['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD'])
for i, (color, cls) in enumerate(zip(colors, classes)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
    roc_auc = auc(fpr, tpr)
    ax1.plot(fpr, tpr, color=color, lw=2.5, label=f'Class {cls} (AUC = {roc_auc:.3f})')

ax1.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Random Classifier')
ax1.set_xlabel('False Positive Rate (FPR)', fontweight='semibold', fontsize=12)
ax1.set_ylabel('True Positive Rate (TPR)', fontweight='semibold', fontsize=12)
ax1.set_title('Multi-class Classification', fontweight='bold', fontsize=14, pad=15)
ax1.legend(loc='lower right', framealpha=0.9, fontsize=10)
ax1.grid(False)  # Grid off
ax1.set_xlim([0, 1])
ax1.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "1_auc_roc_curves.png"), dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
plt.close()

print("   ✅ Saved: reports/figures/1_auc_roc_curves.png")
# ================================================================
# PLOT 2: Confusion Matrix Heatmap (No Side Color Bar, Supporting Details)
# ================================================================
print("📊 Plot 2/6: Generating Confusion Matrix...")

fig2, ax2 = plt.subplots(figsize=(10, 8))

cm = confusion_matrix(y_test, y_pred)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

# Annotate with counts and percentages
annot = np.array([[f"{v}\n({p:.1%})" for v, p in zip(row_counts, row_percent)] 
                  for row_counts, row_percent in zip(cm, cm_percent)])

sns.heatmap(cm, annot=annot, fmt='', cmap='YlOrRd', ax=ax2, 
            cbar=False,  # Removed color bar
            annot_kws={'size': 11, 'weight': 'bold'})
ax2.set_xlabel('Predicted Label', fontweight='semibold', fontsize=12)
ax2.set_ylabel('True Label', fontweight='semibold', fontsize=12)
ax2.set_title(' Confusion Matrix', fontweight='bold', fontsize=14, pad=15)
ax2.set_xticklabels(classes, fontsize=10)
ax2.set_yticklabels(classes, fontsize=10)
ax2.grid(False)  # Grid off

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "2_confusion_matrix.png"), dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
plt.close()
print("   ✅ Saved: reports/figures/2_confusion_matrix.png")

# ================================================================
# PLOT 3: Precision-Recall Curves (PR-AUC) - White Background
# ================================================================
print("📊 Plot 3/6: Generating Precision-Recall Curves...")

fig3, ax3 = plt.subplots(figsize=(10, 8), facecolor='white')  # Figure background white
ax3.set_facecolor('white')  # Axes background white

for i, (color, cls) in enumerate(zip(colors, classes)):
    precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_pred_proba[:, i])
    pr_auc = average_precision_score(y_test_bin[:, i], y_pred_proba[:, i])
    ax3.plot(recall, precision, color=color, lw=2.5, label=f'Class {cls} (PR-AUC = {pr_auc:.3f})')

ax3.set_xlabel('Recall (Sensitivity)', fontweight='semibold', fontsize=12)
ax3.set_ylabel('Precision (PPV)', fontweight='semibold', fontsize=12)
ax3.set_title('Imbalanced Data Performance', fontweight='bold', fontsize=14, pad=15)
ax3.legend(loc='lower left', framealpha=0.9, fontsize=10)
ax3.grid(False)  # Grid off
ax3.set_xlim([0, 1])
ax3.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "3_precision_recall_curves.png"), dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
plt.close()

print("   ✅ Saved: reports/figures/3_precision_recall_curves.png")
# ================================================================
# PLOT 4: Feature Importance Bar Chart (Top 15) - White Background
# ================================================================
print("📊 Plot 4/6: Generating Feature Importance...")

fig4, ax4 = plt.subplots(figsize=(12, 8), facecolor='white')  # Figure background white
ax4.set_facecolor('white')  # Axes background white

importance = model.get_feature_importance()
features = X.columns
feat_imp_df = pd.DataFrame({'Feature': features, 'Importance': importance}).sort_values('Importance', ascending=True).tail(15)

colors_bar = plt.cm.viridis(np.linspace(0.3, 0.9, len(feat_imp_df)))
ax4.barh(feat_imp_df['Feature'], feat_imp_df['Importance'], color=colors_bar, edgecolor='black', linewidth=0.8)

ax4.set_xlabel('Importance Score', fontweight='semibold', fontsize=12)
ax4.set_ylabel('Features', fontweight='semibold', fontsize=12)
ax4.set_title('Feature Importance - Model Interpretability', fontweight='bold', fontsize=14, pad=15)
ax4.grid(False)  # Grid off

# Add value labels
for i, v in enumerate(feat_imp_df['Importance']):
    ax4.text(v + 0.01, i, f'{v:.4f}', va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "4_feature_importance.png"), dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
plt.close()

print("   ✅ Saved: reports/figures/4_feature_importance.png")
# ================================================================
# PLOT 5: Calibration Curve (Reliability Diagram) - White Background
# ================================================================
print("📊 Plot 5/6: Generating Calibration Curve...")

fig5, ax5 = plt.subplots(figsize=(10, 8), facecolor='white')  # Figure background white
ax5.set_facecolor('white')  # Axes background white

n_show = min(3, n_classes)
for i, (color, cls) in enumerate(zip(colors, classes[:n_show])):
    prob_true, prob_pred = calibration_curve(y_test_bin[:, i], y_pred_proba[:, i], n_bins=10)
    ax5.plot(prob_pred, prob_true, marker='o', linewidth=2.5, markersize=8, 
             color=color, label=f'Class {cls}')

ax5.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.5, label='Perfect Calibration')
ax5.set_xlabel('Mean Predicted Probability', fontweight='semibold', fontsize=12)
ax5.set_ylabel('Fraction of Positives', fontweight='semibold', fontsize=12)
ax5.set_title('Curve - Probability Reliability', fontweight='bold', fontsize=14, pad=15)
ax5.legend(loc='lower right', framealpha=0.9, fontsize=10)
ax5.grid(False)  # Grid off
ax5.set_xlim([0, 1])
ax5.set_ylim([0, 1])

plt.tight_layout()
# ✅ Save with white background
plt.savefig(os.path.join(figures_dir, "5_calibration_curve.png"), dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
plt.close()
print("   ✅ Saved: reports/figures/5_calibration_curve.png")
# ================================================================
# PLOT 6: Metrics Radar Chart (Performance Summary)
# ================================================================
print("📊 Plot 6/6: Generating Performance Radar...")

fig6 = plt.figure(figsize=(10, 8))
ax6 = plt.subplot(111, projection='polar')

precision_per_class = precision_score(y_test, y_pred, average=None)
recall_per_class = recall_score(y_test, y_pred, average=None)
f1_per_class = f1_score(y_test, y_pred, average=None)
auc_per_class = [roc_auc_score(y_test_bin[:, i], y_pred_proba[:, i]) for i in range(n_classes)]

metrics = {
    'Precision': np.mean(precision_per_class),
    'Recall': np.mean(recall_per_class),
    'F1-Score': np.mean(f1_per_class),
    'AUC-ROC': np.mean(auc_per_class),
    'Accuracy': acc
}

categories = list(metrics.keys())
values = list(metrics.values())
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
values += values[:1]
angles += angles[:1]

ax6.plot(angles, values, 'o-', linewidth=2.5, color='#FF6B6B', markersize=8)
ax6.fill(angles, values, alpha=0.25, color='#FF6B6B')
ax6.set_xticks(angles[:-1])
ax6.set_xticklabels(categories, fontweight='semibold', size=10)
ax6.set_ylim(0, 1)
ax6.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax6.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=8)
ax6.grid(False)  # Grid off
ax6.set_title('📊 Performance - Multi-Metric Summary', fontweight='bold', pad=20, size=14)

# Value annotations
for angle, category, value in zip(angles[:-1], categories, values[:-1]):
    ax6.annotate(f'{value:.3f}', xy=(angle, value), xytext=(angle, value + 0.08),
                 ha='center', va='center', fontsize=9, fontweight='bold', color='#2C3E50')

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, "6_performance_radar.png"), dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
plt.close()
print("   ✅ Saved: reports/figures/6_performance_radar.png")
# ================================================================
# PRINT SUMMARY TABLE
# ================================================================
print("\n" + "="*70)
print("🎯 MODERN METRICS SUMMARY TABLE")
print("="*70)
print(f"{'Metric':<25} {'Score':<10} {'Interpretation':<35}")
print("-"*70)

# Calculate all metrics
auc_weighted = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
log_loss_val = log_loss(y_test, y_pred_proba)
kappa = cohen_kappa_score(y_test, y_pred)
mcc = matthews_corrcoef(y_test, y_pred)
pr_auc_weighted = average_precision_score(y_test, y_pred_proba, average='weighted')
balanced_acc = balanced_accuracy_score(y_test, y_pred)

metrics_summary = [
    ("AUC-ROC (Weighted)", auc_weighted, "Excellent (>0.9), Good (>0.8)"),
    ("Log Loss", log_loss_val, "Lower is better (0 = perfect)"),
    ("Cohen's Kappa", kappa, "Almost Perfect (>0.8)"),
    ("MCC", mcc, "Robust for imbalanced data"),
    ("PR-AUC (Weighted)", pr_auc_weighted, "Handles class imbalance"),
    ("Balanced Accuracy", balanced_acc, "Class-weighted accuracy")
]

for metric_name, score, interpretation in metrics_summary:
    print(f"{metric_name:<25} {score:.4f}     {interpretation:<35}")

print("="*70)

# Model rating based on combined metrics
final_score = np.mean([score for _, score, _ in metrics_summary])
print(f"\n📊 Average Performance Score: {final_score:.4f}")

if final_score >= 0.85:
    rating = "🏆 EXCELLENT - Production Ready!"
    recommendation = "Model is highly reliable. Deploy to production."
elif final_score >= 0.70:
    rating = "👍 GOOD - Needs Minor Improvements"
    recommendation = "Consider feature engineering or hyperparameter tuning."
else:
    rating = "⚠️ FAIR - Requires Feature Engineering"
    recommendation = "Collect more data, improve features, or try different algorithms."

print(f"🌟 FINAL MODEL RATING: {rating}")
print(f"💡 RECOMMENDATION: {recommendation}")
print("="*70)

print("\n" + "="*60)
print("✅ ALL PLOTS SAVED SUCCESSFULLY!")
print(f"📁 Location: {os.path.abspath(figures_dir)}")
print("="*60)
print("\nIndividual plots saved:")
print("  1. 1_auc_roc_curves.png")
print("  2. 2_confusion_matrix.png")
print("  3. 3_precision_recall_curves.png")
print("  4. 4_feature_importance.png")
print("  5. 5_calibration_curve.png")
print("  6. 6_performance_radar.png")
print("="*60)