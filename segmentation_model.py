"""
segmentation_model.py
---------------------
Credit Card Spend Segmentation & Persona Profiling
====================================================
Dataset : CC GENERAL.csv (Kaggle - arjunbhasin2013)
          https://www.kaggle.com/datasets/arjunbhasin2013/ccdata

What this project does:
  1. Loads and explores the dataset
  2. Handles missing values
  3. Engineers simple behavioral features
  4. Scales the data
  5. Finds the best number of clusters using Elbow + Silhouette method
  6. Runs K-Means clustering
  7. Profiles and labels each cluster as a spend persona
  8. Visualises results with Matplotlib and Plotly

Author : Nikita Baghel
"""

# ── Imports ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# ── STEP 1: Load Data ───────────────────────────────────────────────────────
print("=" * 55)
print("STEP 1: Load Data")
print("=" * 55)

df = pd.read_csv('CC_GENERAL.csv')

# Drop Customer ID — not useful for clustering
df.drop(columns=['CUST_ID'], inplace=True)

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")
print()
print(df.head(3))


# ── STEP 2: Handle Missing Values ───────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 2: Handle Missing Values")
print("=" * 55)

print("Missing values before:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Fill missing values with the median of each column
# Median is better than mean here because financial data is skewed
df['CREDIT_LIMIT'].fillna(df['CREDIT_LIMIT'].median(), inplace=True)
df['MINIMUM_PAYMENTS'].fillna(df['MINIMUM_PAYMENTS'].median(), inplace=True)

print("\nMissing values after:")
print(df.isnull().sum().sum(), "missing values remaining")


# ── STEP 3: Feature Engineering ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 3: Feature Engineering")
print("=" * 55)

# Feature 1: Monthly spend rate — how much they spend relative to their credit limit
df['spend_to_limit_ratio'] = df['PURCHASES'] / (df['CREDIT_LIMIT'] + 1)

# Feature 2: Cash advance ratio — customers who rely on cash advances are financially stressed
df['cash_advance_ratio'] = df['CASH_ADVANCE'] / (df['PURCHASES'] + df['CASH_ADVANCE'] + 1)

# Feature 3: Average purchase value per transaction
df['avg_purchase_value'] = df['PURCHASES'] / (df['PURCHASES_TRX'] + 1)

# Feature 4: Payment ratio — how much of their balance they pay off
df['payment_ratio'] = df['PAYMENTS'] / (df['BALANCE'] + 1)

print("New features created:")
new_features = ['spend_to_limit_ratio', 'cash_advance_ratio',
                'avg_purchase_value', 'payment_ratio']
print(df[new_features].describe().round(3))


# ── STEP 4: Select Features & Scale ─────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 4: Select Features & Scale")
print("=" * 55)

# These are the most meaningful features for spend behaviour segmentation
feature_cols = [
    'BALANCE',
    'PURCHASES',
    'CASH_ADVANCE',
    'CREDIT_LIMIT',
    'PAYMENTS',
    'PRC_FULL_PAYMENT',
    'PURCHASES_FREQUENCY',
    'TENURE',
    'spend_to_limit_ratio',
    'cash_advance_ratio',
    'avg_purchase_value',
    'payment_ratio'
]

X = df[feature_cols].fillna(df[feature_cols].median())

# StandardScaler makes all features on the same scale
# Important because BALANCE can be in thousands while FREQUENCY is 0-1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Features selected : {len(feature_cols)}")
print(f"Data scaled       : mean≈0, std≈1 for all columns")


# ── STEP 5: Find Best Number of Clusters ─────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 5: Finding Best k (Elbow + Silhouette)")
print("=" * 55)

inertias   = []
sil_scores = []
k_range    = range(2, 8)

for k in k_range:
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels, sample_size=2000, random_state=42))
    print(f"  k={k}  |  Inertia={km.inertia_:>12,.0f}  |  Silhouette={sil_scores[-1]:.4f}")

best_k = k_range[np.argmax(sil_scores)]
print(f"\nBest k = {best_k}  (highest silhouette score = {max(sil_scores):.4f})")

# Plot Elbow + Silhouette
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(list(k_range), inertias, 'bo-')
axes[0].axvline(best_k, color='red', linestyle='--', label=f'Best k={best_k}')
axes[0].set_xlabel('Number of Clusters (k)')
axes[0].set_ylabel('Inertia (Within-cluster distance)')
axes[0].set_title('Elbow Method')
axes[0].legend()

axes[1].plot(list(k_range), sil_scores, 'go-')
axes[1].axvline(best_k, color='red', linestyle='--', label=f'Best k={best_k}')
axes[1].set_xlabel('Number of Clusters (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Method')
axes[1].legend()

plt.tight_layout()
plt.savefig('elbow_silhouette.png', dpi=150, bbox_inches='tight')
print("Saved: elbow_silhouette.png")


# ── STEP 6: Final K-Means Clustering ────────────────────────────────────────
print("\n" + "=" * 55)
print(f"STEP 6: Final Clustering with k={best_k}")
print("=" * 55)

kmeans       = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

final_sil = silhouette_score(X_scaled, df['cluster'], sample_size=2000, random_state=42)
print(f"Final Silhouette Score : {final_sil:.4f}")
print(f"\nCluster sizes:")
print(df['cluster'].value_counts().sort_index().to_string())


# ── STEP 7: Profile & Label Each Cluster ────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 7: Profiling Clusters → Persona Labels")
print("=" * 55)

profile = df.groupby('cluster').agg(
    count            = ('BALANCE', 'count'),
    avg_balance      = ('BALANCE', 'mean'),
    avg_purchases    = ('PURCHASES', 'mean'),
    avg_cash_advance = ('CASH_ADVANCE', 'mean'),
    avg_credit_limit = ('CREDIT_LIMIT', 'mean'),
    avg_payments     = ('PAYMENTS', 'mean'),
    avg_full_payment = ('PRC_FULL_PAYMENT', 'mean'),
    avg_purch_freq   = ('PURCHASES_FREQUENCY', 'mean'),
    avg_ticket       = ('avg_purchase_value', 'mean'),
    avg_cash_ratio   = ('cash_advance_ratio', 'mean'),
).round(2)

print(profile.to_string())

# Label personas based on their spending behaviour
def label_persona(row):
    if row['avg_purchases'] > 3000 and row['avg_purch_freq'] > 0.6:
        return 'High Spender – Active Buyer'
    elif row['avg_cash_ratio'] > 0.4:
        return 'Cash Advance Reliant – Financially Stressed'
    elif row['avg_full_payment'] > 0.4:
        return 'Responsible Payer – Low Risk'
    elif row['avg_purchases'] < 500 and row['avg_purch_freq'] < 0.3:
        return 'Inactive User – Low Engagement'
    else:
        return 'Moderate Spender – Installment Buyer'

profile['persona'] = profile.apply(label_persona, axis=1)
cluster_to_persona = profile['persona'].to_dict()
df['persona']      = df['cluster'].map(cluster_to_persona)

print("\nPersona Labels:")
print(profile[['persona', 'count', 'avg_purchases', 'avg_cash_advance']].to_string())


# ── STEP 8: Visualisations ───────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 8: Saving Visualisations")
print("=" * 55)

# Static plot — Avg Spend & Cash Advance by Persona
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Credit Card Spend Segmentation – Persona Profiles", fontsize=13, fontweight='bold')

colors = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']

# Bar 1: Average Purchases
personas    = profile['persona'].values
avg_purch   = profile['avg_purchases'].values
axes[0].barh(personas, avg_purch, color=colors[:len(personas)])
axes[0].set_xlabel('Avg Total Purchases')
axes[0].set_title('Average Purchases by Persona')
for i, v in enumerate(avg_purch):
    axes[0].text(v + 30, i, f'${v:,.0f}', va='center', fontsize=9)

# Bar 2: Average Cash Advance
avg_cash = profile['avg_cash_advance'].values
axes[1].barh(personas, avg_cash, color=colors[:len(personas)])
axes[1].set_xlabel('Avg Cash Advance')
axes[1].set_title('Average Cash Advance by Persona')
for i, v in enumerate(avg_cash):
    axes[1].text(v + 10, i, f'${v:,.0f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('persona_profiles.png', dpi=150, bbox_inches='tight')
print("Saved: persona_profiles.png")

# Interactive Plotly scatter using PCA (2D view of all clusters)
pca    = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
df['pca_x'] = coords[:, 0]
df['pca_y'] = coords[:, 1]

fig_plotly = px.scatter(
    df, x='pca_x', y='pca_y', color='persona',
    title='Customer Segments – 2D View (PCA)',
    labels={'pca_x': 'Component 1', 'pca_y': 'Component 2'},
    opacity=0.6,
    color_discrete_sequence=px.colors.qualitative.Bold
)
fig_plotly.update_traces(marker=dict(size=4))
fig_plotly.update_layout(template='plotly_white', height=500)
fig_plotly.write_html('cluster_scatter.html')
print("Saved: cluster_scatter.html  (open in browser for interactive view)")


# ── STEP 9: Export Results ───────────────────────────────────────────────────
export_cols = ['cluster', 'persona', 'BALANCE', 'PURCHASES',
               'CASH_ADVANCE', 'CREDIT_LIMIT', 'PAYMENTS',
               'avg_purchase_value', 'spend_to_limit_ratio', 'payment_ratio']
df[export_cols].to_csv('customer_segments.csv', index=False)
print("Saved: customer_segments.csv")

print("\n" + "=" * 55)
print(f"DONE  |  {best_k} personas found  |  Silhouette = {final_sil:.4f}")
print("=" * 55)
