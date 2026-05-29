# Credit Card Fraud Detection

> Detecting fraudulent transactions from highly imbalanced financial data (0.17% fraud rate) using supervised and unsupervised machine learning approaches.

---

## Results

| Model                           | PR-AUC    | F1-Score  | Recall (Fraud) | Precision (Fraud) |
| ------------------------------- | --------- | --------- | -------------- | ----------------- |
| Logistic Regression (balanced)  | 0.712     | 0.748     | 0.821          | 0.688             |
| Random Forest + SMOTE           | 0.851     | 0.834     | 0.796          | 0.875             |
| **XGBoost (scale_pos_weight)**  | **0.891** | **0.867** | **0.847**      | **0.888**         |
| Isolation Forest (unsupervised) | 0.623     | 0.541     | 0.784          | 0.413             |

> **Best model:** XGBoost with `scale_pos_weight=577` — PR-AUC **0.891** vs random baseline **0.002**

---

## Problem Statement

Credit card fraud causes billions in losses annually. The core challenge is extreme class imbalance: out of 284,807 transactions, only **492 are fraudulent (0.17%)**. A naive model predicting "all normal" achieves 99.83% accuracy — yet catches zero fraud.

This project addresses three key questions:

1. How do different resampling strategies (SMOTE, SMOTETomek, class weighting) affect model performance?
2. Can unsupervised anomaly detection (Isolation Forest) be viable when labels are unavailable?
3. What threshold maximizes business value given the asymmetric cost of false negatives vs false positives?

---

## Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions × 31 features
- **Features:** V1–V28 (PCA-transformed), `Time`, `Amount`, `Class`
- **Target:** `Class` (0 = Normal, 1 = Fraud)

> Data is not included in this repo. Download `creditcard.csv` from Kaggle and place in `data/raw/`.

## Key Technical Decisions

**Why PR-AUC over ROC-AUC?**
ROC-AUC is optimistic for imbalanced datasets because it accounts for true negatives (which are plentiful). PR-AUC focuses only on the minority class — a better proxy for real-world fraud detection performance.

**Why XGBoost over SMOTE + Random Forest?**
`scale_pos_weight` adjusts the loss function directly without creating synthetic data, avoiding the risk of overfitting to synthetic fraud patterns. It also preserves the original data distribution at test time.

**Why Isolation Forest as a baseline?**
In production, labeled fraud data is often unavailable or delayed. Isolation Forest provides a viable unsupervised baseline — useful when starting with a new data source.

**Threshold selection:**
Default 0.5 is rarely optimal. The best threshold is chosen by maximizing F1-score on the validation set, accounting for the asymmetric cost: a missed fraud (FN) costs ~40× more than a false alarm (FP) in a typical card processing context.

---

## Techniques Used

- **Imbalance handling:** SMOTE, SMOTETomek, `class_weight='balanced'`, `scale_pos_weight`
- **Models:** Logistic Regression, Random Forest, XGBoost, Isolation Forest
- **Evaluation:** PR-AUC, F1, Precision-Recall curve, threshold tuning, cost-sensitive analysis
- **Engineering:** Modular pipeline, config-driven training, reproducible seeds

---

## Skills Demonstrated

`Python` · `scikit-learn` · `XGBoost` · `imbalanced-learn` · `pandas` · `matplotlib` · `seaborn` · `pytest`
