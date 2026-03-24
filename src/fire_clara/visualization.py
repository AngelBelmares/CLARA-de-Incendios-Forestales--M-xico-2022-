from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import BRIGHTNESS_THRESHOLD, FRP_THRESHOLD


def plot_brightness_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Paso 3 (Figura 1): distribucion de hotspots por umbral de brightness."""
    mask = df["brightness"] < BRIGHTNESS_THRESHOLD

    plt.figure(figsize=(10, 7))
    plt.scatter(df.loc[mask, "longitude"], df.loc[mask, "latitude"], s=6, c="green", alpha=0.6, label="< 350")
    plt.scatter(
        df.loc[~mask, "longitude"],
        df.loc[~mask, "latitude"],
        s=6,
        c="red",
        alpha=0.6,
        label=">= 350",
    )
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Distribution of Forest Fire Hotspots Brightness Data")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_frp_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Paso 3 (Figura 2): distribucion de hotspots por umbral de FRP."""
    mask = df["frp"] < FRP_THRESHOLD

    plt.figure(figsize=(10, 7))
    plt.scatter(df.loc[mask, "longitude"], df.loc[mask, "latitude"], s=6, c="green", alpha=0.6, label="< 50 MW")
    plt.scatter(
        df.loc[~mask, "longitude"],
        df.loc[~mask, "latitude"],
        s=6,
        c="red",
        alpha=0.6,
        label=">= 50 MW",
    )
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Distribution of Forest Fire Hotspots Frp Data")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_optimal_k(results_df: pd.DataFrame, k_opt: int, output_path: Path) -> None:
    """Paso 6 (Figura 3): curva de silhouette para seleccionar k optimo."""
    plt.figure(figsize=(9, 6))
    plt.plot(results_df["K Value"], results_df["Silhouette Index Value"], marker="o", color="#1f77b4")
    plt.axvline(k_opt, linestyle="--", color="black", label=f"Optimal k = {k_opt}")
    plt.xlim(1, 10)
    plt.xticks(range(1, 11))
    plt.xlabel("Number of clusters k")
    plt.ylabel("Average silhouette width")
    plt.title("Optimal number of clusters")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_cluster_map(
    df: pd.DataFrame,
    output_path: Path,
    cluster_color_map: dict[int, str] | None = None,
    cluster_label_map: dict[int, str] | None = None,
) -> None:
    """Paso 8 (Figura 4): dispersion geografica de clusters finales."""
    unique_clusters = sorted(df["cluster"].unique())
    default_colors = ["green", "red", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    cluster_color_map = cluster_color_map or {}
    cluster_label_map = cluster_label_map or {}

    plt.figure(figsize=(10, 7))
    for i, cluster_id in enumerate(unique_clusters):
        cluster_mask = df["cluster"] == cluster_id
        color = cluster_color_map.get(int(cluster_id), default_colors[i % len(default_colors)])
        label = cluster_label_map.get(int(cluster_id), f"Cluster {cluster_id}")
        plt.scatter(
            df.loc[cluster_mask, "longitude"],
            df.loc[cluster_mask, "latitude"],
            s=6,
            alpha=0.6,
            c=color,
            label=label,
        )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Forest Fire Clusters in Mexico 2022")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
