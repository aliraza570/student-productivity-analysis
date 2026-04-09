import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score, classification_report
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

# -------------------------------
# Load Data
# -------------------------------
df = pd.read_csv("data/data_processed/final_selected_features.csv")
print("Dataset Shape:", df.shape)
print(df.head(5))

# -------------------------------
# Separate Features and Target
# -------------------------------
target_col = 'zone'
X = df.drop(columns=[target_col])
y = df[target_col]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Classifiers & Hyperparameters
# -------------------------------
classifiers = {
    "RandomForest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [200, 300],
            "max_depth": [8, 10, 12],
            "min_samples_split": [2, 4, 6]
        }
    },
    "XGBoost": {
        "model": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
        "params": {
            "n_estimators": [200, 300],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0]
        }
    },
    "LightGBM": {
        "model": LGBMClassifier(random_state=42),
        "params": {
            "num_leaves": [31, 50],
            "max_depth": [8, 10, 12],
            "learning_rate": [0.05, 0.1],
            "n_estimators": [200, 300]
        }
    },
    "CatBoost": {
        "model": CatBoostClassifier(verbose=0, random_state=42),
        "params": {
            "iterations": [300, 500],
            "depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
            "l2_leaf_reg": [3, 5]
        }
    },
    "GradientBoosting": {
        "model": GradientBoostingClassifier(random_state=42),
        "params": {
            "n_estimators": [200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 0.9]
        }
    }
}

# -------------------------------
# Train, Hyperparameter Tuning & Evaluation
# -------------------------------
results = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf_info in classifiers.items():
    print(f"\n🔹 Tuning {name} ...")
    grid = GridSearchCV(
        estimator=clf_info["model"],
        param_grid=clf_info["params"],
        scoring='accuracy',
        cv=cv,
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    
    results.append({
        "Classifier": name,
        "Best_Params": grid.best_params_,
        "Accuracy": acc,
        "F1-Score": f1,
        "Recall": rec
    })
    
    print(f"\n{name} Best Parameters: {grid.best_params_}")
    print(f"\n{name} Classification Report:\n")
    print(classification_report(y_test, y_pred))

# -------------------------------
# Compare All Classifiers
# -------------------------------
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="Accuracy", ascending=False)
print("\n✅ Classifier Comparison:\n")
print(results_df)
