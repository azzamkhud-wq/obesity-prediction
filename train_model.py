"""
Melatih Random Forest dari dataset UCI ID 544.
Fitur yang dipakai: Gender, Age, Height, Weight.
Target: NObeyesdad (7 kategori).
"""
import pandas as pd
import joblib
from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from pathlib import Path

print("Mengunduh dataset UCI...")
dataset = fetch_ucirepo(id=544)
X = dataset.data.features[["Gender", "Age", "Height", "Weight"]].copy()
y = dataset.data.targets.iloc[:, 0].copy()

# Memastikan tipe data numerik sesuai.
for col in ["Age", "Height", "Weight"]:
    X[col] = pd.to_numeric(X[col], errors="coerce")
valid = X.notna().all(axis=1) & y.notna()
X, y = X.loc[valid], y.loc[valid]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocess = ColumnTransformer(
    transformers=[
        ("gender", OneHotEncoder(handle_unknown="ignore"), ["Gender"]),
        ("numeric", "passthrough", ["Age", "Height", "Weight"])
    ]
)

pipeline = Pipeline([
    ("preprocess", preprocess),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2
    ))
])

print("Melatih model Random Forest...")
pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)

metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "macro_f1": float(f1_score(y_test, pred, average="macro")),
    "test_size": int(len(y_test)),
    "classification_report": classification_report(y_test, pred, zero_division=0)
}
bundle = {
    "model": pipeline,
    "metrics": metrics,
    "class_labels": list(pipeline.classes_)
}
out = Path(__file__).parent / "obesity_rf_model.joblib"
joblib.dump(bundle, out)

print("\n=== HASIL EVALUASI HOLD-OUT ===")
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"Macro F1: {metrics['macro_f1']:.4f}")
print(metrics["classification_report"])
print(f"Model disimpan di: {out}")
