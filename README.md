# Integrated Crop Yield Estimation, Soil Quality Mapping, and Fertilizer Recommendation

**Course:** Fundamentals of AI Using Agriculture Data Set (3-credit course) — ANNAM.AI – Centre of Excellence, Ministry of Education, Government of India, at IIT Ropar  
**Student:** Adhip Kumar | **Register Number:** 130003014 | **Class & Roll Number:** F1-04  
**Institution:** SASTRA Deemed University (1st year)  
**Google Colab Notebook:** https://colab.research.google.com/drive/1RtuVffe5IwlsikQoD8X4Xx-g7Cj-gXsQ?usp=sharing  
**Google Drive Folder:** https://drive.google.com/drive/folders/1MjQxG6g4vpzq4P4FbO63h5lCaoOCqzcA?usp=sharing  
**GitHub Repository:** https://github.com/Ranker-AdhipKumar/Integrated-Crop-Yield-Estimation-Soil-Quality-Mapping-and-Fertilizer-Recommendation

---

## Overview

This project implements a **Two-Stage Integrated Machine Learning Pipeline** combining **Unsupervised Learning & Clustering** and **Supervised Learning (Classification & Regression)** across three real agricultural datasets:

1. **Stage 1A — Soil Quality Mapping (Unsupervised Learning):** Uses Government of India Soil Health Card (SHC) records (`1,653 × 19`) to cluster soil fertility zones via `KMeans` (`k = 7`) and `PCA` (2D projection), and predicts `Organic Fertilizer Advice` (`FYM`, `Green Manure`, `Vermicompost`, `Organic Manure`) via `RandomForestClassifier`.
2. **Stage 1B — Inorganic Fertilizer Recommendation (Supervised Classification):** Benchmarks `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, and `GradientBoostingClassifier` against a `DummyClassifier` majority baseline across `7` fertilizer classes (`99 × 9`) using 5-fold Stratified Cross-Validation and a held-out test split.
3. **Stage 2 — Crop Yield Estimation (Supervised Regression):** Benchmarks `DummyRegressor`, `Ridge` (`log1p`), `DecisionTreeRegressor`, `RandomForestRegressor`, and `HistGradientBoostingRegressor` (`log1p`) on Indian state-level crop yield, area, annual rainfall, and input records (`19,689 × 10`, `1997–2020`, `55` crops, `30` states), with strict target-leakage removal (`Production` excluded), unit-scale auditing (`Coconut` nuts/ha vs. metric-ton crops), chronological validation (`1997–2016` → `2017–2020`), permutation importance, and an integrated rainfall–fertilizer scenario simulation.

---

## Datasets

| Dataset | Local Path | Shape | Source |
| :--- | :--- | :--- | :--- |
| **Soil Health Card (SHC) Dataset** | `data/shc/Cat OFert data all pub.xlsx` | `1,653 × 19` | GoI SHC Portal (`soilhealth.dac.gov.in`) / AIKosh / Mendeley Data (`DOI: 10.17632/hr7vg2vs5x.1`) |
| **Fertilizer Prediction Dataset** | `data/fertilizer_prediction.csv` | `99 × 9` | Kaggle (`gdabhishek/fertilizer-prediction`) |
| **Crop Yield in Indian States** | `data/crop_yield.csv` | `19,689 × 10` | Kaggle (`akshatgupta7/crop-yield-in-indian-states-dataset`; DESAGRI & IMD derived) |

---

## Project Structure

```text
CSE111/
├── agriculture_ml_pipeline.py                          # End-to-end Python ML pipeline
├── Crop_Yield_Soil_Quality_Fertilizer_Pipeline.ipynb   # 28-cell Jupyter / Google Colab notebook
├── ANNAM_AI_Project_Report_Adhip_Kumar_v2.docx         # Complete formatted ANNAM.AI project report
├── README.md                                           # Project documentation
├── data/
│   ├── crop_yield.csv
│   ├── fertilizer_prediction.csv
│   └── shc/
│       ├── Cat OFert data all pub.xlsx
│       ├── data_dictionary.csv
│       └── README.docx
└── outputs/
    ├── results_summary.json                            # Serialized metrics & cluster profiles
    ├── fig1_shc_elbow_silhouette.png
    ├── fig2_shc_pca_clusters.png
    ├── fig3_shc_soil_quality_map.png
    ├── fig4_fertilizer_eda_corr.png
    ├── fig5_fertilizer_model_comparison_cm.png
    ├── fig6_crop_yield_eda.png
    ├── fig7_crop_yield_models_actual_vs_pred.png
    └── fig8_crop_yield_feature_importance_whatif.png
```

---

## Key Observed Results

- **Stage 1A (Soil Quality Mapping, `n = 1,653`):**
  - `KMeans` (`k = 7`) achieved the highest Silhouette Score (`0.3494`) and 2D `PCA` captured `52.35%` of total variance (`PC1 = 34.45%`, `PC2 = 17.91%`), naturally recovering Pune sub-district soil zones (e.g., Haveli `97.03%` Cluster 2, Bhor `88.68%` Cluster 1, Indapur `76.59%` Cluster 3, Khed `77.42%` Cluster 0).
  - `RandomForestClassifier` predicted SHC `Organic Fertilizer Advice` at **`99.09%` test accuracy (`0.9820` Macro-F1)**.
- **Stage 1B (Inorganic Fertilizer Recommendation, `n = 99`):**
  - `DecisionTreeClassifier`: **`96.25%` 5-fold CV accuracy** (`0.9190` Macro-F1); `95.00%` holdout test accuracy (`n = 20`).
  - `RandomForestClassifier` & `LogisticRegression`: **`100.00%` holdout test accuracy** (`1.0000` Macro-F1) vs. `25.00%` Majority Baseline (`93.75%` and `93.67%` CV accuracy, respectively).
- **Stage 2 (Crop Yield Estimation, `n = 19,689`):**
  - **All 55 Crops:** `RandomForestRegressor` achieved **`R² = 0.9645`** (`RMSE = 168.63`, `MAE = 12.10`).
  - **Metric-Ton Crops Excl. Coconut (`n = 19,517`):** `HistGradientBoostingRegressor (log1p)` achieved **`R² = 0.8759`** (`RMSE = 4.43 t/ha`, `MAE = 1.27 t/ha`, vs. Mean Baseline `RMSE = 12.57 t/ha`).
  - **Temporal Validation (`1997–2016` → `2017–2020`, RF):** `R² = 0.5625` (`RMSE = 9.53`, `MAE = 1.54 t/ha`).
  - **Integrated Scenario (Maharashtra Kharif Rice, `500–2,200 mm` rainfall):** Increasing fertilizer intensity from `60` to `120 kg/ha` raised mean predicted yield from `1.335` to `1.454 t/ha` (`1.486 t/ha` at `180 kg/ha`).

---

## How to Run

### Option 1: Google Colab (Zero Local Setup)
Open the shared Colab notebook and click **Runtime → Run all** (the setup cell automatically downloads the datasets if they are missing):  
https://colab.research.google.com/drive/1RtuVffe5IwlsikQoD8X4Xx-g7Cj-gXsQ?usp=sharing

### Option 2: Local Python Execution
Ensure Python 3.10+ with `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, and `openpyxl` is installed, then run:

```bash
python agriculture_ml_pipeline.py
```

All charts and `results_summary.json` will be saved to `outputs/`.
