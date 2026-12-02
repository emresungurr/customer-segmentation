import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def fit_clusters(rfm):
    """Evaluate K-Means models and profile the selected clusters."""
    rfm = rfm.copy()
    # 9 - K-Means Clustering

    # 9.1 - Feature Preparation

    features = rfm[
        ["recency", "frequency", "monetary"]
    ].copy()

    log_features = np.log1p(features)

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(log_features)


    # 9.2 - Evaluate Cluster Counts

    clustering_results = []
    models = {}

    for k in range(2, 9):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(scaled_features)

        score = silhouette_score(
            scaled_features,
            labels,
            sample_size=5000,
            random_state=42
        )

        clustering_results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": score
        })

        models[k] = model

    clustering_results = pd.DataFrame(clustering_results)

    # 9.5 - Select Candidate Model

    best_k = int(
        clustering_results.loc[
            clustering_results["silhouette_score"].idxmax(),
            "k"
        ]
    )

    best_model = models[best_k]

    rfm["cluster"] = best_model.labels_

    return rfm, clustering_results


def run_clustering(rfm):
    """Evaluate and visualize historical cluster profiles."""
    rfm, clustering_results = fit_clusters(rfm)
    best_k = rfm["cluster"].nunique()

    print("\n===== CLUSTER EVALUATION =====")
    print(clustering_results.round(4).to_string(index=False))


    # 9.3 - Elbow Method

    plt.figure(figsize=(9, 5))

    plt.plot(
        clustering_results["k"],
        clustering_results["inertia"],
        marker="o"
    )

    plt.title("K-Means Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.grid(alpha=0.3)
    plt.tight_layout()


    # 9.4 - Silhouette Score

    plt.figure(figsize=(9, 5))

    plt.plot(
        clustering_results["k"],
        clustering_results["silhouette_score"],
        marker="o",
        color="seagreen"
    )

    plt.title("Silhouette Score by Cluster Count")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.grid(alpha=0.3)
    plt.tight_layout()


    print("\n===== CANDIDATE CLUSTER MODEL =====")
    print("Selected K:", best_k)


    # 9.6 - Cluster Profiling

    cluster_summary = rfm.groupby(
        "cluster",
        as_index=False
    ).agg(
        customer_count=("customer_unique_id", "nunique"),
        average_recency=("recency", "mean"),
        average_frequency=("frequency", "mean"),
        average_monetary=("monetary", "mean"),
        total_spending=("monetary", "sum")
    )

    cluster_summary["customer_share_pct"] = (
        cluster_summary["customer_count"] / len(rfm) * 100
    )

    cluster_summary["spending_share_pct"] = (
        cluster_summary["total_spending"] /
        rfm["monetary"].sum() * 100
    )

    print("\n===== CLUSTER PROFILE =====")
    print(cluster_summary.round(2).to_string(index=False))


    # 9.7 - Compare RFM Segments and Clusters

    print("\n===== RFM SEGMENTS VS K-MEANS =====")

    print(
        pd.crosstab(
            rfm["segment"],
            rfm["cluster"]
        )
    )


    # 9.8 - Cluster Validation

    print("\n===== CLUSTER VALIDATION =====")

    print("Missing Clusters:", rfm["cluster"].isna().sum())

    print(
        "Customer Count Difference:",
        cluster_summary["customer_count"].sum() - len(rfm)
    )

    return rfm, cluster_summary, clustering_results
