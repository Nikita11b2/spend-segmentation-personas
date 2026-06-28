# Credit Card Spend Segmentation & Persona Profiling

## Overview
Groups 8,950 credit card holders into distinct spend personas using unsupervised machine learning (K-Means clustering). Helps banks design targeted offers and marketing strategies for each customer type.

## Dataset
**Source:** [Credit Card Dataset for Clustering – Kaggle (arjunbhasin2013)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)  
8,950 customers | 17 features | No churn label (unsupervised)  
> Dataset not included in repo. Download `CC GENERAL.csv` from Kaggle and place it in this folder.

## Results
| Metric | Value |
|--------|-------|
| Optimal Clusters (k) | **3** |
| Silhouette Score | **0.26** |
| Customers Analysed | **8,950** |

## Personas Found
| Persona | Description |
|---------|-------------|
| Moderate Spender – Installment Buyer | Regular purchases, low cash advance usage |
| Cash Advance Reliant – Financially Stressed | High cash advances, low purchases |
| Responsible Payer – Low Risk | High full payment rate, active buyers |

## Steps in the Project
1. Load & explore the dataset
2. Handle missing values (median imputation)
3. Engineer behavioral features (spend-to-limit ratio, cash advance ratio, avg ticket size, payment ratio)
4. Scale features using StandardScaler
5. Find optimal k using **Elbow Method + Silhouette Score**
6. Run **K-Means** clustering
7. Profile and label each cluster as a business persona
8. Visualise with Matplotlib bar charts and **Plotly interactive scatter**

## How to Run
```bash
# Install dependencies
pip install pandas numpy scikit-learn plotly matplotlib

# Place CC_GENERAL.csv in this folder, then run:
python segmentation_model.py
```

## Output Files
- `elbow_silhouette.png` — k selection plots
- `persona_profiles.png` — avg spend & cash advance by persona
- `cluster_scatter.html` — interactive 2D cluster view (open in browser)
- `customer_segments.csv` — cluster and persona label for every customer

## Tech Stack
`Python` · `Pandas` · `Scikit-learn (K-Means, PCA)` · `Plotly` · `Matplotlib`
