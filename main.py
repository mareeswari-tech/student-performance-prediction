import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from xgboost import XGBRegressor

import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("STUDENT PERFORMANCE PREDICTION SYSTEM")
print("=" * 60)

# =====================================================
# DATASET GENERATION
# =====================================================

np.random.seed(42)
n_students = 1000

data = {
    'study_hours': np.random.normal(5, 2, n_students).clip(0, 12),
    'attendance': np.random.normal(75, 15, n_students).clip(40, 100),
    'prev_score': np.random.normal(65, 15, n_students).clip(30, 100),
    'assignments_done': np.random.randint(0, 10, n_students),
    'gender': np.random.choice(['Male', 'Female'], n_students),
    'department': np.random.choice(['CS', 'IT', 'ECE', 'AI&DS'], n_students),
    'internet_access': np.random.choice([0, 1], n_students),
    'parent_education': np.random.choice(
        ['school', 'graduate', 'postgrad'],
        n_students
    )
}

df = pd.DataFrame(data)

# TARGET GENERATION

score = (
    df['study_hours'] * 2.5 +
    df['attendance'] * 0.25 +
    df['prev_score'] * 0.45 +
    df['assignments_done'] * 1.5 +
    df['internet_access'] * 3 +
    np.random.normal(0, 1.0, n_students)
)

df['final_score'] = (
    (score - score.min()) /
    (score.max() - score.min())
) * 100

print("\nDataset Preview:")
print(df.head())

# =====================================================
# EDA
# =====================================================

plt.figure(figsize=(8,5))
sns.histplot(df['final_score'], kde=True)
plt.title("Final Score Distribution")
plt.savefig("score_distribution.png")
plt.close()

# =====================================================
# PREPROCESSING
# =====================================================

le = LabelEncoder()

for col in ['gender', 'department', 'parent_education']:
    df[col] = le.fit_transform(df[col])

X = df.drop('final_score', axis=1)
y = df['final_score']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================================
# MODELS
# =====================================================

models = {
    "Random Forest":
        RandomForestRegressor(
            n_estimators=300,
            random_state=42
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            random_state=42
        ),

    "XGBoost":
        XGBRegressor(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            verbosity=0
        )
}

results = {}

print("\nMODEL RESULTS")
print("=" * 60)

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    results[name] = {
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae
    }

    print(
        f"{name} : "
        f"R2={r2:.4f} | "
        f"RMSE={rmse:.2f} | "
        f"MAE={mae:.2f}"
    )

# =====================================================
# BEST MODEL
# =====================================================

best_model_name = max(
    results,
    key=lambda x: results[x]["R2"]
)

print("\nBEST MODEL")
print("=" * 60)

print("Model :", best_model_name)
print(
    "R2 Score :",
    round(results[best_model_name]["R2"] * 100, 2),
    "%"
)

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

best_model = models[best_model_name]

if hasattr(best_model, "feature_importances_"):

    importance = pd.Series(
        best_model.feature_importances_,
        index=X.columns
    )

    importance.sort_values().plot(
        kind="barh",
        figsize=(8,5)
    )

    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.close()

print("\nPROJECT COMPLETED SUCCESSFULLY")