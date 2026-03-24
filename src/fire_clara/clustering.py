from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from pyclustering.cluster.kmedoids import kmedoids
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import FEATURE_COLUMNS, MAX_POINTS_PER_CLUSTER_FOR_DUNN


def standardize_features(df: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Paso 4 (Ecuacion de normalizacion): estandariza las 5 variables del paper."""
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(df[FEATURE_COLUMNS])
    return data_scaled, scaler


def _clusters_to_labels(n_samples: int, clusters: list[list[int]]) -> np.ndarray:
    labels = np.full(n_samples, -1, dtype=int)
    for cluster_id, cluster_indices in enumerate(clusters):
        labels[np.asarray(cluster_indices, dtype=int)] = cluster_id
    return labels


def _labels_to_clusters(labels: np.ndarray, k: int) -> list[list[int]]:
    clusters = []
    for cluster_id in range(k):
        clusters.append(np.where(labels == cluster_id)[0].tolist())
    return clusters


def run_clara(
    data_scaled: np.ndarray,
    k: int,
    n_samples: int = 5,
    sample_size: int | None = None,
    random_state: int = 42,
) -> tuple[np.ndarray, list[list[int]], list[int]]:
    """Paso 5 (Seccion 2.2): CLARA implementado con PAM (kmedoids) sobre submuestras."""
    n_total = data_scaled.shape[0]
    if k <= 1 or k >= n_total:
        raise ValueError("k debe ser mayor que 1 y menor que el numero total de datos.")

    rng = np.random.default_rng(random_state)
    sample_size = sample_size or min(n_total, max(40 + 2 * k, 1000))

    best_cost = float("inf")
    best_labels: np.ndarray | None = None
    best_medoids: list[int] | None = None

    for _ in range(n_samples):
        sample_idx = rng.choice(n_total, size=sample_size, replace=False)
        sample_data = data_scaled[sample_idx]

        # PAM en submuestra (nucleo de CLARA).
        init_local_medoids = rng.choice(sample_size, size=k, replace=False).tolist()
        pam = kmedoids(sample_data.tolist(), init_local_medoids, data_type="points")
        pam.process()
        local_medoids = pam.get_medoids()
        global_medoids = sample_idx[np.asarray(local_medoids, dtype=int)]

        # Evaluacion global en todo el dataset, como define CLARA.
        medoid_points = data_scaled[np.asarray(global_medoids, dtype=int)]
        all_distances = pairwise_distances(data_scaled, medoid_points, metric="euclidean")
        labels = np.argmin(all_distances, axis=1)
        cost = float(np.sum(np.min(all_distances, axis=1)))

        if cost < best_cost:
            best_cost = cost
            best_labels = labels
            best_medoids = global_medoids.tolist()

    if best_labels is None or best_medoids is None:
        raise RuntimeError("No fue posible estimar CLARA.")

    clusters = _labels_to_clusters(best_labels, k)
    return best_labels, clusters, best_medoids


def _sample_cluster_indices(
    labels: np.ndarray,
    max_points_per_cluster: int,
    random_state: int,
) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(random_state)
    sampled = {}
    for cluster_id in np.unique(labels):
        cluster_indices = np.where(labels == cluster_id)[0]
        if cluster_indices.size > max_points_per_cluster:
            cluster_indices = rng.choice(cluster_indices, size=max_points_per_cluster, replace=False)
        sampled[int(cluster_id)] = np.asarray(cluster_indices, dtype=int)
    return sampled


def dunn_index_sampled(
    data_scaled: np.ndarray,
    labels: np.ndarray,
    max_points_per_cluster: int = MAX_POINTS_PER_CLUSTER_FOR_DUNN,
    random_state: int = 42,
) -> float:
    """Paso 6 (Ecuaciones 4-6): Dunn manual con muestreo por eficiencia."""
    sampled = _sample_cluster_indices(labels, max_points_per_cluster, random_state)
    cluster_ids = sorted(sampled.keys())

    if len(cluster_ids) < 2:
        return float("nan")

    # max_k{d(ck)}: mayor distancia intra-cluster.
    max_intracluster = 0.0
    for cluster_id in cluster_ids:
        idx = sampled[cluster_id]
        if idx.size < 2:
            continue
        distances = pairwise_distances(data_scaled[idx], metric="euclidean")
        local_max = float(np.max(distances))
        max_intracluster = max(max_intracluster, local_max)

    if max_intracluster == 0.0:
        return float("nan")

    # min_i!=j d(ci, cj): minima distancia entre pares de clusters.
    min_intercluster = float("inf")
    for i in range(len(cluster_ids)):
        for j in range(i + 1, len(cluster_ids)):
            idx_i = sampled[cluster_ids[i]]
            idx_j = sampled[cluster_ids[j]]
            distances = pairwise_distances(data_scaled[idx_i], data_scaled[idx_j], metric="euclidean")
            local_min = float(np.min(distances))
            min_intercluster = min(min_intercluster, local_min)

    return float(min_intercluster / max_intracluster)


def evaluate_k_range(
    data_scaled: np.ndarray,
    k_values: Iterable[int],
    random_state: int = 42,
) -> tuple[pd.DataFrame, int]:
    """Paso 6 (Tabla 2): calcula Dunn y Silhouette para cada k."""
    rows = []

    for k in k_values:
        labels, _, _ = run_clara(data_scaled, k)
        sil = silhouette_score(data_scaled, labels, metric="euclidean")
        dunn = dunn_index_sampled(data_scaled, labels, random_state=random_state)
        rows.append(
            {
                "K Value": int(k),
                "Dunn Index Value": float(dunn),
                "Silhouette Index Value": float(sil),
            }
        )

    results = pd.DataFrame(rows).sort_values("K Value").reset_index(drop=True)
    best_idx = results["Silhouette Index Value"].idxmax()
    best_k = int(results.loc[best_idx, "K Value"])
    return results, best_k
