"""
Integrated Two-Stage Agriculture AI Pipeline
Stage 1A: Soil Quality Mapping (Unsupervised K-Means Clustering & PCA on GoI SHC Data)
Stage 1B: Fertilizer Recommendation (Supervised Classification on SHC & NPK-Climate Data)
Stage 2:  Crop Yield Estimation (Supervised Regression on Indian States Weather & Area Data)

Author: Adhip Kumar (Reg: 130003014, Class & Roll: F1-04)
Course: Fundamentals of AI Using Agriculture Data Set (ANNAM.AI, IIT Ropar)
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="viridis")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

summary = {}


# ==============================================================================
# STAGE 1A: SOIL QUALITY MAPPING (UNSUPERVISED CLUSTERING & PCA ON GoI SHC DATA)
# ==============================================================================
print("=" * 72)
print("STAGE 1A: Soil Quality Mapping (GoI Soil Health Card Dataset)")
print("=" * 72)

shc_df = pd.read_excel("data/shc/Cat OFert data all pub.xlsx")
print(f"SHC Raw Shape: {shc_df.shape}")
print("SHC Missing Values:\n", shc_df.isnull().sum()[shc_df.isnull().sum() > 0])

# Clean string columns
for col in shc_df.select_dtypes(include=["object", "string"]).columns:
    shc_df[col] = shc_df[col].astype(str).str.strip()

# Ordinal encodings grounded in data_dictionary.csv
tier5_map = {"VL": 1, "L": 2, "M": 3, "H": 4, "VH": 5}
tier3_map = {"L": 1, "M": 2, "H": 3}
ph_map = {
    "Highly Acidic": 1,
    "Moderately acidic": 2,
    "Slightly acidic": 3,
    "Neutral": 4,
    "Moderately Alkaline": 5,
    "Strongly Alkaline": 6,
}

shc_clean = shc_df.copy()
shc_clean["P_ord"] = shc_clean["P"].map(tier5_map)
shc_clean["K_ord"] = shc_clean["K"].map(tier5_map)
shc_clean["OC_ord"] = shc_clean["OC.1"].map(tier5_map)
shc_clean["N_ord"] = shc_clean["N.1"].map(tier5_map)
shc_clean["Ph_ord"] = shc_clean["Ph.1"].map(ph_map)
for micro in ["S", "Zn", "B", "Fe", "Mn", "Cu"]:
    shc_clean[f"{micro}_ord"] = shc_clean[micro].map(tier3_map)

cluster_features = [
    "Ph", "OC", "N",
    "P_ord", "K_ord", "S_ord", "Zn_ord", "B_ord", "Fe_ord", "Mn_ord", "Cu_ord"
]
X_shc = shc_clean[cluster_features].copy()
assert X_shc.isnull().sum().sum() == 0, "Unexpected NaNs in SHC clustering features"

scaler_shc = StandardScaler()
X_shc_scaled = scaler_shc.fit_transform(X_shc)

# Sweep k = 2..8
k_values = list(range(2, 9))
inertias, sil_scores, ch_scores = [], [], []
for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(X_shc_scaled)
    inertias.append(float(km.inertia_))
    sil_scores.append(float(silhouette_score(X_shc_scaled, labels)))
    ch_scores.append(float(calinski_harabasz_score(X_shc_scaled, labels)))

best_k = k_values[int(np.argmax(sil_scores))]
print("\nClustering Sweep (k=2..8):")
for k, iner, sil, ch in zip(k_values, inertias, sil_scores, ch_scores):
    print(f"  k={k}: Inertia={iner:.1f}, Silhouette={sil:.4f}, Calinski-Harabasz={ch:.1f}")
print(f"Selected Optimal k = {best_k} (highest Silhouette = {max(sil_scores):.4f})")

# Fit final KMeans + PCA(2D)
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=20)
shc_clean["Cluster"] = km_final.fit_predict(X_shc_scaled)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_shc_scaled)
shc_clean["PC1"] = X_pca[:, 0]
shc_clean["PC2"] = X_pca[:, 1]
explained_var = pca.explained_variance_ratio_
print(f"PCA 2D Explained Variance: PC1={explained_var[0]*100:.2f}%, PC2={explained_var[1]*100:.2f}% (Total={explained_var.sum()*100:.2f}%)")

cluster_profiles = shc_clean.groupby("Cluster")[cluster_features].mean().round(3)
cluster_counts = shc_clean["Cluster"].value_counts().sort_index()
print("\nCluster Sizes:\n", cluster_counts)
print("\nCluster Mean Profiles:\n", cluster_profiles)

# Sub-district cluster breakdown (excluding 2 rows where Sub District == 'nan')
shc_geo = shc_clean[shc_clean["Sub District"] != "nan"].copy()
subdist_cluster = pd.crosstab(shc_geo["Sub District"], shc_geo["Cluster"], normalize="index") * 100
print("\nSub-District Cluster Share (%):\n", subdist_cluster.round(1))

# Figure 1: Elbow & Silhouette
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].plot(k_values, inertias, marker="o", linewidth=2.2, color="#1f77b4")
axes[0].set_title("K-Means Elbow Curve (SHC Soil Features)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia (Within-Cluster SSE)")
axes[0].axvline(best_k, color="#d62728", linestyle="--", label=f"Selected k={best_k}")
axes[0].legend()

axes[1].plot(k_values, sil_scores, marker="s", linewidth=2.2, color="#2ca02c")
axes[1].set_title("Silhouette Score vs. k (SHC Soil Features)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].axvline(best_k, color="#d62728", linestyle="--", label=f"Best k={best_k} ({max(sil_scores):.3f})")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig1_shc_elbow_silhouette.png"), dpi=200)
plt.close()

# Figure 2: 2D PCA Scatter (Clusters vs Sub-Districts)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
sns.scatterplot(
    data=shc_clean, x="PC1", y="PC2", hue="Cluster",
    palette="Set1", alpha=0.72, s=35, ax=axes[0]
)
axes[0].set_title(f"2D PCA Projection Colored by K-Means Cluster (k={best_k})", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel(f"PC1 ({explained_var[0]*100:.1f}% variance)")
axes[0].set_ylabel(f"PC2 ({explained_var[1]*100:.1f}% variance)")

sns.scatterplot(
    data=shc_geo, x="PC1", y="PC2", hue="Sub District",
    palette="tab10", alpha=0.72, s=35, ax=axes[1]
)
axes[1].set_title("2D PCA Projection Colored by Pune Sub-District", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel(f"PC1 ({explained_var[0]*100:.1f}% variance)")
axes[1].set_ylabel(f"PC2 ({explained_var[1]*100:.1f}% variance)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig2_shc_pca_clusters.png"), dpi=200)
plt.close()

# Figure 3: Soil Quality Map across Sub-Districts + Standardized Nutrient Heatmap
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
subdist_counts = pd.crosstab(shc_geo["Sub District"], shc_geo["Cluster"])
subdist_counts.plot(kind="bar", stacked=True, colormap="Set2", ax=axes[0], edgecolor="black", linewidth=0.5)
axes[0].set_title("Soil Quality Cluster Distribution by Sub-District", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Sub-District (Pune, Maharashtra)")
axes[0].set_ylabel("Number of Soil Health Cards")
axes[0].set_ylim(0, 710)
axes[0].tick_params(axis="x", rotation=20)
axes[0].legend(title="Cluster")

cluster_z = pd.DataFrame(X_shc_scaled, columns=cluster_features).groupby(shc_clean["Cluster"]).mean()
sns.heatmap(cluster_z.T, annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=axes[1], cbar_kws={"label": "Mean Z-Score"})
axes[1].set_title("Normalized Soil Nutrient Profile per Cluster", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Cluster ID")
axes[1].set_ylabel("Soil Parameter")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig3_shc_soil_quality_map.png"), dpi=200)
plt.close()

# Stage 1B-SHC: Supervised Classification for Organic Fertilizer Advice
X_shc_cls = shc_clean[cluster_features]
y_shc_cls = shc_clean["Organic Fertilizer Advice"]
X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(
    X_shc_cls, y_shc_cls, test_size=0.2, random_state=42, stratify=y_shc_cls
)
shc_clf_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
])
shc_clf_pipe.fit(X_tr_s, y_tr_s)
y_pred_s = shc_clf_pipe.predict(X_te_s)
shc_acc = accuracy_score(y_te_s, y_pred_s)
shc_f1 = f1_score(y_te_s, y_pred_s, average="macro")
print(f"\nSHC Organic Fertilizer RF Classifier -> Test Accuracy={shc_acc:.4f}, Macro-F1={shc_f1:.4f}")
print("SHC Organic Advice Distribution:\n", y_shc_cls.value_counts())

summary["stage1a_shc"] = {
    "rows": int(len(shc_df)),
    "cols": int(shc_df.shape[1]),
    "sub_districts": shc_geo["Sub District"].value_counts().to_dict(),
    "k_sweep": [{"k": k, "inertia": i, "silhouette": s, "calinski_harabasz": c} for k, i, s, c in zip(k_values, inertias, sil_scores, ch_scores)],
    "best_k": int(best_k),
    "best_silhouette": float(max(sil_scores)),
    "pca_explained_variance": [float(explained_var[0]), float(explained_var[1])],
    "cluster_sizes": {str(k): int(v) for k, v in cluster_counts.items()},
    "cluster_profiles": cluster_profiles.to_dict(orient="index"),
    "subdistrict_cluster_pct": subdist_cluster.round(2).to_dict(orient="index"),
    "organic_advice_counts": y_shc_cls.value_counts().to_dict(),
    "organic_rf_test_acc": float(shc_acc),
    "organic_rf_test_f1": float(shc_f1),
}


# ==============================================================================
# STAGE 1B: INORGANIC FERTILIZER RECOMMENDATION (SUPERVISED CLASSIFICATION)
# ==============================================================================
print("\n" + "=" * 72)
print("STAGE 1B: Fertilizer Recommendation (Kaggle Fertilizer Dataset)")
print("=" * 72)

fert_df = pd.read_csv("data/fertilizer_prediction.csv")
fert_df = fert_df.rename(columns={"Temparature": "Temperature", "Humidity ": "Humidity"})
for col in ["Soil Type", "Crop Type", "Fertilizer Name"]:
    fert_df[col] = fert_df[col].astype(str).str.strip()

print(f"Fertilizer Dataset Shape: {fert_df.shape}, Duplicates: {fert_df.duplicated().sum()}")
print("Class Counts:\n", fert_df["Fertilizer Name"].value_counts())

num_fert = ["Temperature", "Humidity", "Moisture", "Nitrogen", "Potassium", "Phosphorous"]
cat_fert = ["Soil Type", "Crop Type"]
X_fert = fert_df[num_fert + cat_fert]
y_fert = fert_df["Fertilizer Name"]

X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(
    X_fert, y_fert, test_size=0.2, random_state=42, stratify=y_fert
)

prep_fert = ColumnTransformer([
    ("num", StandardScaler(), num_fert),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_fert),
])

fert_models = {
    "Majority Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fert_results = []
best_fert_name, best_fert_score, best_fert_pipe = None, -1.0, None

for name, clf in fert_models.items():
    pipe = Pipeline([("prep", prep_fert), ("clf", clf)])
    cv_res = cross_validate(pipe, X_tr_f, y_tr_f, cv=cv5, scoring=["accuracy", "f1_macro"])
    pipe.fit(X_tr_f, y_tr_f)
    y_pred_f = pipe.predict(X_te_f)
    test_acc = accuracy_score(y_te_f, y_pred_f)
    test_f1 = f1_score(y_te_f, y_pred_f, average="macro")
    cv_acc = float(cv_res["test_accuracy"].mean())
    cv_f1 = float(cv_res["test_f1_macro"].mean())
    fert_results.append({
        "model": name,
        "cv_accuracy": round(cv_acc, 4),
        "cv_macro_f1": round(cv_f1, 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_f1), 4),
    })
    print(f"  {name:20s} | 5-Fold CV Acc={cv_acc:.4f}, Macro-F1={cv_f1:.4f} | Test Acc={test_acc:.4f}, Macro-F1={test_f1:.4f}")
    if name != "Majority Baseline" and (cv_f1 + test_f1) > best_fert_score:
        best_fert_score = cv_f1 + test_f1
        best_fert_name = name
        best_fert_pipe = pipe

print(f"\nBest Fertilizer Model: {best_fert_name}")
y_best_f = best_fert_pipe.predict(X_te_f)
print(classification_report(y_te_f, y_best_f, zero_division=0))

# Figure 4: Fertilizer EDA & Nutrient Correlation
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.countplot(data=fert_df, x="Fertilizer Name", order=fert_df["Fertilizer Name"].value_counts().index, palette="viridis", ax=axes[0])
axes[0].set_title("Fertilizer Class Distribution (n=99)", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Recommended Fertilizer")
axes[0].set_ylabel("Sample Count")
axes[0].tick_params(axis="x", rotation=20)

sns.heatmap(fert_df[num_fert].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1])
axes[1].set_title("Numerical Soil & Climate Feature Correlations", fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig4_fertilizer_eda_corr.png"), dpi=200)
plt.close()

# Figure 5: Fertilizer Model Comparison & Confusion Matrix
fert_res_df = pd.DataFrame(fert_results)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
x_pos = np.arange(len(fert_res_df))
w = 0.35
axes[0].bar(x_pos - w/2, fert_res_df["cv_accuracy"], width=w, label="5-Fold CV Accuracy", color="#1f77b4")
axes[0].bar(x_pos + w/2, fert_res_df["test_accuracy"], width=w, label="Holdout Test Accuracy", color="#ff7f0e")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(fert_res_df["model"], rotation=20, ha="right")
axes[0].set_ylim(0, 1.24)
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Fertilizer Classifier Comparison", fontsize=11.5, fontweight="bold")
axes[0].legend(loc="upper left", ncol=2, frameon=True)

labels_sorted = sorted(y_fert.unique())
cm_f = confusion_matrix(y_te_f, y_best_f, labels=labels_sorted)
sns.heatmap(cm_f, annot=True, fmt="d", cmap="Blues", xticklabels=labels_sorted, yticklabels=labels_sorted, ax=axes[1])
axes[1].set_title(f"Confusion Matrix — {best_fert_name} (Test n={len(y_te_f)})", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Predicted Fertilizer")
axes[1].set_ylabel("Actual Fertilizer")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig5_fertilizer_model_comparison_cm.png"), dpi=200)
plt.close()

summary["stage1b_fertilizer"] = {
    "rows": int(len(fert_df)),
    "cols": int(fert_df.shape[1]),
    "class_counts": fert_df["Fertilizer Name"].value_counts().to_dict(),
    "models": fert_results,
    "best_model": best_fert_name,
}


# ==============================================================================
# STAGE 2: CROP YIELD ESTIMATION (SUPERVISED REGRESSION ON WEATHER & AREA DATA)
# ==============================================================================
print("\n" + "=" * 72)
print("STAGE 2: Crop Yield Estimation (Indian States Dataset, 1997-2020)")
print("=" * 72)

cy_df = pd.read_csv("data/crop_yield.csv")
for col in ["Crop", "Season", "State"]:
    cy_df[col] = cy_df[col].astype(str).str.strip()

print(f"Crop Yield Raw Shape: {cy_df.shape}, Duplicates: {cy_df.duplicated().sum()}")
print(f"Unique Crops: {cy_df['Crop'].nunique()}, States: {cy_df['State'].nunique()}, Seasons: {cy_df['Season'].nunique()}")
print(f"Year Range: {cy_df['Crop_Year'].min()} - {cy_df['Crop_Year'].max()}")

# Engineer leak-free intensity features (Area > 0 verified: min Area = 0.5 ha)
cy_df["Fertilizer_per_Ha"] = cy_df["Fertilizer"] / cy_df["Area"]
cy_df["Pesticide_per_Ha"] = cy_df["Pesticide"] / cy_df["Area"]
cy_df["Log_Area"] = np.log1p(cy_df["Area"])

# Document Coconut scale discrepancy (nuts/ha vs metric tons/ha)
coconut_median = float(cy_df[cy_df["Crop"] == "Coconut"]["Yield"].median())
non_coconut_median = float(cy_df[cy_df["Crop"] != "Coconut"]["Yield"].median())
print(f"Median Yield -> Coconut: {coconut_median:.2f} (nuts/ha) vs Non-Coconut: {non_coconut_median:.2f} (tonnes/ha)")

# Figure 6: Crop Yield EDA
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
non_coco = cy_df[cy_df["Crop"] != "Coconut"]
top_crops = non_coco.groupby("Crop")["Yield"].mean().sort_values(ascending=False).head(10)
top_crops.sort_values().plot(kind="barh", color="#2ca02c", ax=axes[0])
axes[0].set_title("Top 10 Crops by Mean Yield (Excl. Coconut, Tonnes/Ha)", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Mean Yield (Metric Tons / Hectare)")

yearly = non_coco.groupby("Crop_Year")[["Annual_Rainfall", "Yield"]].mean().reset_index()
ax_r = axes[1].twinx()
l1 = axes[1].plot(yearly["Crop_Year"], yearly["Yield"], color="#1f77b4", marker="o", linewidth=2, label="Mean Yield (t/ha)")
l2 = ax_r.plot(yearly["Crop_Year"], yearly["Annual_Rainfall"], color="#ff7f0e", linestyle="--", marker="s", linewidth=1.8, label="Mean Annual Rainfall (mm)")
axes[1].set_title("Mean Crop Yield & Annual Rainfall Trend (1997–2020)", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Year")
axes[1].set_ylabel("Mean Yield (t/ha)", color="#1f77b4")
ax_r.set_ylabel("Annual Rainfall (mm)", color="#ff7f0e")
axes[1].set_ylim(3.6, 7.1)
ax_r.set_ylim(1120, 1900)
lines = l1 + l2
labels = [l.get_label() for l in lines]
axes[1].legend(lines, labels, loc="upper right", frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig6_crop_yield_eda.png"), dpi=200)
plt.close()

# Train & evaluate on BOTH:
# (A) Full Dataset with log1p(Yield) target transform (handles Coconut + all 55 crops cleanly)
# (B) Metric-Ton Crops (excluding Coconut, n=19,517) for direct physical tonnes/ha interpretation
cat_cy = ["Crop", "Season", "State"]
num_cy = ["Crop_Year", "Area", "Log_Area", "Annual_Rainfall", "Fertilizer", "Pesticide", "Fertilizer_per_Ha", "Pesticide_per_Ha"]

def run_yield_benchmark(df_sub, label_tag):
    X = df_sub[cat_cy + num_cy]
    y = df_sub["Yield"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    prep_sparse = ColumnTransformer([
        ("num", StandardScaler(), num_cy),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cy),
    ])
    prep_dense = ColumnTransformer([
        ("num", StandardScaler(), num_cy),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cy),
    ])

    reg_specs = {
        "Mean Baseline": (prep_sparse, DummyRegressor(strategy="mean")),
        "Ridge Regression (log1p)": (
            prep_sparse,
            TransformedTargetRegressor(regressor=Ridge(alpha=1.0), func=np.log1p, inverse_func=np.expm1),
        ),
        "Decision Tree": (prep_sparse, DecisionTreeRegressor(max_depth=14, min_samples_leaf=4, random_state=42)),
        "Random Forest": (prep_sparse, RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_leaf=2, n_jobs=-1, random_state=42)),
        "HistGradientBoosting (log1p)": (
            prep_dense,
            TransformedTargetRegressor(
                regressor=HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_depth=10, random_state=42),
                func=np.log1p,
                inverse_func=np.expm1,
            ),
        ),
    }

    rows_out = []
    best_name, best_r2, best_pipe, best_preds = None, -1e9, None, None
    print(f"\n--- Yield Benchmark ({label_tag}, n={len(df_sub)}) ---")
    for mname, (prep, reg) in reg_specs.items():
        pipe = Pipeline([("prep", prep), ("reg", reg)])
        pipe.fit(X_tr, y_tr)
        preds = np.clip(pipe.predict(X_te), 0, None)
        tr_preds = np.clip(pipe.predict(X_tr), 0, None)

        r2_te = float(r2_score(y_te, preds))
        rmse_te = float(np.sqrt(mean_squared_error(y_te, preds)))
        mae_te = float(mean_absolute_error(y_te, preds))
        r2_tr = float(r2_score(y_tr, tr_preds))

        rows_out.append({
            "model": mname,
            "train_r2": round(r2_tr, 4),
            "test_r2": round(r2_te, 4),
            "test_rmse": round(rmse_te, 4),
            "test_mae": round(mae_te, 4),
        })
        print(f"  {mname:30s} | Train R2={r2_tr:.4f} | Test R2={r2_te:.4f}, RMSE={rmse_te:.2f}, MAE={mae_te:.2f}")
        if r2_te > best_r2:
            best_r2 = r2_te
            best_name = mname
            best_pipe = pipe
            best_preds = preds

    return rows_out, best_name, best_pipe, X_tr, X_te, y_tr, y_te, best_preds

full_results, best_full_name, best_full_pipe, X_tr_full, X_te_full, y_tr_full, y_te_full, preds_full = run_yield_benchmark(
    cy_df, "All 55 Crops"
)
ton_results, best_ton_name, best_ton_pipe, X_tr_ton, X_te_ton, y_tr_ton, y_te_ton, preds_ton = run_yield_benchmark(
    non_coco, "Metric-Ton Crops Excl. Coconut"
)

# Temporal Validation Check (Train 1997-2016, Test 2017-2020) on Metric-Ton Crops
tr_temp = non_coco[non_coco["Crop_Year"] <= 2016]
te_temp = non_coco[non_coco["Crop_Year"] >= 2017]
prep_temp = ColumnTransformer([
    ("num", StandardScaler(), num_cy),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cy),
])
temp_pipe = Pipeline([
    ("prep", prep_temp),
    ("reg", RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_leaf=2, n_jobs=-1, random_state=42)),
])
temp_pipe.fit(tr_temp[cat_cy + num_cy], tr_temp["Yield"])
temp_preds = temp_pipe.predict(te_temp[cat_cy + num_cy])
temp_r2 = float(r2_score(te_temp["Yield"], temp_preds))
temp_rmse = float(np.sqrt(mean_squared_error(te_temp["Yield"], temp_preds)))
temp_mae = float(mean_absolute_error(te_temp["Yield"], temp_preds))
print(f"\nTemporal Split (Train 1997-2016, Test 2017-2020, Non-Coconut RF) -> R2={temp_r2:.4f}, RMSE={temp_rmse:.2f}, MAE={temp_mae:.2f}")

# Figure 7: Model Comparison & Actual vs Predicted (Metric-Ton Crops)
ton_res_df = pd.DataFrame(ton_results)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
sns.barplot(data=ton_res_df, x="model", y="test_r2", palette="viridis", ax=axes[0])
axes[0].set_title("Crop Yield Model Comparison — Test R² (Metric-Ton Crops)", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Model")
axes[0].set_ylabel("Test R² Score")
axes[0].set_ylim(0, 1.05)
axes[0].tick_params(axis="x", rotation=20)
for idx, val in enumerate(ton_res_df["test_r2"]):
    axes[0].text(idx, max(val, 0) + 0.02, f"{val:.3f}", ha="center", fontsize=9)

axes[1].scatter(y_te_ton, preds_ton, alpha=0.35, s=18, color="#1f77b4")
max_val = float(max(y_te_ton.max(), preds_ton.max()))
axes[1].plot([0, max_val], [0, max_val], "r--", linewidth=1.8, label="Ideal Fit (y = x)")
axes[1].set_title(f"Actual vs. Predicted Yield — {best_ton_name}", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("Actual Yield (Tonnes / Hectare)")
axes[1].set_ylabel("Predicted Yield (Tonnes / Hectare)")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig7_crop_yield_models_actual_vs_pred.png"), dpi=200)
plt.close()

# Permutation Feature Importance on best metric-ton model + Integrated What-If Simulation
perm = permutation_importance(best_ton_pipe, X_te_ton, y_te_ton, n_repeats=5, random_state=42, n_jobs=-1)
perm_df = pd.DataFrame({"Feature": X_te_ton.columns, "Importance": perm.importances_mean}).sort_values("Importance", ascending=True)
print("\nPermutation Feature Importances (Metric-Ton Best Model):")
for _, r in perm_df.sort_values("Importance", ascending=False).iterrows():
    print(f"  {r['Feature']:20s}: {r['Importance']:.4f}")

# Integrated Stage 1 -> Stage 2 What-If Simulation:
# Rice in Maharashtra (Pune region context) across Rainfall & Fertilizer Intensity levels
base_area = 150000.0
rain_grid = np.linspace(500, 2200, 30)
fert_levels = [60, 120, 180]  # kg/ha fertilizer intensity levels
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
perm_df.plot(kind="barh", x="Feature", y="Importance", legend=False, color="#2ca02c", ax=axes[0])
axes[0].set_title(f"Permutation Feature Importance ({best_ton_name})", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Mean Decrease in R²")

whatif_summary = {}
for f_ha in fert_levels:
    sim_df = pd.DataFrame({
        "Crop": ["Rice"] * len(rain_grid),
        "Season": ["Kharif"] * len(rain_grid),
        "State": ["Maharashtra"] * len(rain_grid),
        "Crop_Year": [2020] * len(rain_grid),
        "Area": [base_area] * len(rain_grid),
        "Log_Area": [np.log1p(base_area)] * len(rain_grid),
        "Annual_Rainfall": rain_grid,
        "Fertilizer": [f_ha * base_area] * len(rain_grid),
        "Pesticide": [0.35 * base_area] * len(rain_grid),
        "Fertilizer_per_Ha": [f_ha] * len(rain_grid),
        "Pesticide_per_Ha": [0.35] * len(rain_grid),
    })
    sim_preds = best_ton_pipe.predict(sim_df)
    axes[1].plot(rain_grid, sim_preds, linewidth=2.2, label=f"Fertilizer = {f_ha} kg/ha")
    whatif_summary[f"{f_ha}_kg_ha"] = {
        "min_pred": round(float(sim_preds.min()), 3),
        "max_pred": round(float(sim_preds.max()), 3),
        "mean_pred": round(float(sim_preds.mean()), 3),
    }

axes[1].set_title("Integrated Scenario: Maharashtra Kharif Rice Yield vs. Rainfall & Fertilizer", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Annual Rainfall (mm)")
axes[1].set_ylabel("Predicted Rice Yield (Tonnes / Hectare)")
axes[1].legend(title="Nutrient Input Scenario")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fig8_crop_yield_feature_importance_whatif.png"), dpi=200)
plt.close()

summary["stage2_crop_yield"] = {
    "rows": int(len(cy_df)),
    "cols": int(cy_df.shape[1]),
    "unique_crops": int(cy_df["Crop"].nunique()),
    "unique_states": int(cy_df["State"].nunique()),
    "unique_seasons": int(cy_df["Season"].nunique()),
    "year_range": [int(cy_df["Crop_Year"].min()), int(cy_df["Crop_Year"].max())],
    "coconut_median_yield": round(coconut_median, 2),
    "non_coconut_median_yield": round(non_coconut_median, 2),
    "all_crops_models": full_results,
    "best_all_crops_model": best_full_name,
    "metric_ton_models": ton_results,
    "best_metric_ton_model": best_ton_name,
    "temporal_split_rf": {"r2": round(temp_r2, 4), "rmse": round(temp_rmse, 4), "mae": round(temp_mae, 4)},
    "permutation_importance": {r["Feature"]: round(float(r["Importance"]), 4) for _, r in perm_df.iterrows()},
    "whatif_rice_maharashtra": whatif_summary,
}

with open(os.path.join(OUTPUT_DIR, "results_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nAll figures and results_summary.json saved to outputs/.")
