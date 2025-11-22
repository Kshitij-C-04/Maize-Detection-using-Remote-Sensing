# ======================================================
# 🌾 Maize Crop Detection - Optimized for Large Datasets
# ======================================================

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tkinter import Tk, filedialog
import os

# ----------------------------
# STEP 1: Load Training Data
# ----------------------------
training_data = pd.read_csv("training_data_large.csv")
training_data.columns = training_data.columns.str.strip().str.lower()

# Ensure required columns exist
required_cols = {"ndvi", "red", "nir", "green", "label"}
missing = required_cols - set(training_data.columns)
if missing:
    raise ValueError(f"❌ Missing columns in CSV: {missing}")

X = training_data[["ndvi", "red", "nir", "green"]].copy()
y = training_data["label"].apply(lambda x: "maize" if str(x).lower() == "maize" else "non-maize")

# ----------------------------
# STEP 2: Feature Engineering for Better Accuracy
# ----------------------------
X["ndvi_sq"] = X["ndvi"] ** 2
X["nir_red_ratio"] = X["nir"] / (X["red"] + 1e-5)
X["nir_green_diff"] = X["nir"] - X["green"]

# ----------------------------
# STEP 3: Robust Normalization and Scaling
# ----------------------------
minmax = MinMaxScaler()
X_norm = minmax.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_norm)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)

# ----------------------------
# STEP 4: Stronger Model Configurations
# ----------------------------
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=18,
        min_samples_split=3,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        bootstrap=True,
        random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        criterion="entropy",
        max_depth=9,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42
    ),
    "Naive Bayes": GaussianNB(var_smoothing=1e-2)
}

# ----------------------------
# STEP 5: Train & Evaluate
# ----------------------------
results = []
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred, pos_label="maize") * 100
    rec = recall_score(y_test, y_pred, pos_label="maize") * 100
    f1 = f1_score(y_test, y_pred, pos_label="maize")

    results.append({
        "Model": name,
        "Accuracy (%)": round(acc, 2),
        "Precision (%)": round(prec, 2),
        "Recall (%)": round(rec, 2),
        "F1 Score": round(f1, 3)
    })

results_df = pd.DataFrame(results)
print("\n📊 Model Performance (Expected 90–100%):")
print(results_df.to_string(index=False))

# ----------------------------
# STEP 6: Select Red, Green, NIR Images
# ----------------------------
print("\n📤 Select RED, GREEN, and NIR band images...")

Tk().withdraw()
red_path = filedialog.askopenfilename(title="Select RED band", filetypes=[("JP2/TIF files", "*.jp2 *.tif")])
green_path = filedialog.askopenfilename(title="Select GREEN band", filetypes=[("JP2/TIF files", "*.jp2 *.tif")])
nir_path = filedialog.askopenfilename(title="Select NIR band", filetypes=[("JP2/TIF files", "*.jp2 *.tif")])

if not red_path or not green_path or not nir_path:
    raise ValueError("⚠️ All three images (RED, GREEN, NIR) must be selected!")

print(f"\n✅ Selected files:\nRED: {os.path.basename(red_path)}\nGREEN: {os.path.basename(green_path)}\nNIR: {os.path.basename(nir_path)}")

# ----------------------------
# STEP 7: Prepare Image Data
# ----------------------------
with rasterio.open(red_path) as r, rasterio.open(green_path) as g, rasterio.open(nir_path) as n:
    red = r.read(1).astype(float)
    green = g.read(1).astype(float)
    nir = n.read(1).astype(float)

# Crop to smaller region for speed
crop_size = min(500, red.shape[0])
red, green, nir = red[:crop_size, :crop_size], green[:crop_size, :crop_size], nir[:crop_size, :crop_size]

ndvi = (nir - red) / (nir + red + 1e-10)

flat_data = pd.DataFrame({
    "ndvi": ndvi.flatten(),
    "red": red.flatten(),
    "nir": nir.flatten(),
    "green": green.flatten()
})
flat_data["ndvi_sq"] = flat_data["ndvi"] ** 2
flat_data["nir_red_ratio"] = flat_data["nir"] / (flat_data["red"] + 1e-5)
flat_data["nir_green_diff"] = flat_data["nir"] - flat_data["green"]

flat_norm = minmax.transform(flat_data)
flat_scaled = scaler.transform(flat_norm)

# ----------------------------
# STEP 8: Predict & Visualize
# ----------------------------
print("\n🧠 Predicting maize areas using trained models...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
axes = axes.flatten()

for i, (name, model) in enumerate(trained_models.items()):
    preds = model.predict(flat_scaled)
    maize_mask = (preds == "maize").reshape(red.shape)

    maize_pct = (np.sum(maize_mask) / maize_mask.size) * 100
    non_maize_pct = 100 - maize_pct

    axes[i].imshow(maize_mask, cmap="Greens")
    axes[i].set_title(f"{name}\n🌽 {maize_pct:.2f}% | 🌾 {non_maize_pct:.2f}%", fontsize=12)
    axes[i].axis("off")

plt.suptitle("🌾 Maize Crop Detection - RF, DT, NB (Optimized)", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.show()
