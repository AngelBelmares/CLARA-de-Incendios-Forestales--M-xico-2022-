from __future__ import annotations

from pathlib import Path

import pandas as pd

from .clustering import evaluate_k_range, run_clara, standardize_features
from .config import K_RANGE
from .data_processing import build_descriptive_statistics, load_and_clean_data
from .reporting import build_cluster_summary, interpret_cluster_risk
from .visualization import (
    plot_brightness_distribution,
    plot_cluster_map,
    plot_frp_distribution,
    plot_optimal_k,
)


def run_study(csv_path: Path, figures_dir: Path, tables_dir: Path) -> dict:
    """Orquesta los Pasos 1-8 del plan de implementacion."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Paso 1: Carga y limpieza basica del dataset (sin imputacion).
    df = load_and_clean_data(str(csv_path))

    # Paso 2 (Tabla 1): estadistica descriptiva para brightness, frp, confidence.
    descriptive_df = build_descriptive_statistics(df)
    descriptive_df_rounded = descriptive_df.copy()
    numeric_cols_desc = ["Brightness(°K)", "Frp(MW)", "Confidence(%)"]
    descriptive_df_rounded[numeric_cols_desc] = descriptive_df_rounded[numeric_cols_desc].round(4)
    descriptive_df_rounded.to_csv(tables_dir / "tabla1_descriptive_statistics.csv", index=False)

    # Paso 3 (Figuras 1 y 2): distribuciones geograficas por umbral.
    plot_brightness_distribution(df, figures_dir / "figura1_brightness_distribution.png")
    plot_frp_distribution(df, figures_dir / "figura2_frp_distribution.png")

    # Paso 4: normalizacion con StandardScaler para distancia euclidiana.
    data_scaled, _ = standardize_features(df)

    # Paso 6 (Tabla 2 + Figura 3): evaluacion de k=2..8 con Silhouette y Dunn.
    validation_df, best_k = evaluate_k_range(data_scaled, K_RANGE)
    validation_df_rounded = validation_df.copy()
    validation_df_rounded[["Dunn Index Value", "Silhouette Index Value"]] = validation_df_rounded[
        ["Dunn Index Value", "Silhouette Index Value"]
    ].round(4)
    validation_df_rounded.to_csv(tables_dir / "tabla2_cluster_validation.csv", index=False)
    plot_optimal_k(validation_df, best_k, figures_dir / "figura3_optimal_number_of_clusters.png")

    # Paso 7: clustering final con k optimo y tabla descriptiva por cluster.
    final_labels, _, _ = run_clara(data_scaled, best_k)
    cluster_summary_df = build_cluster_summary(df, data_scaled, final_labels)
    cluster_summary_rounded = cluster_summary_df.copy()
    numeric_cols_cluster = [
        "Average Brightness(K)",
        "Average FRP(MW)",
        "Average Confidence(%)",
        "Std. Deviation",
    ]
    cluster_summary_rounded[numeric_cols_cluster] = cluster_summary_rounded[numeric_cols_cluster].round(4)
    cluster_summary_rounded.to_csv(tables_dir / "tabla3_cluster_summary.csv", index=False)

    interpretation = interpret_cluster_risk(cluster_summary_df)
    (tables_dir / "interpretacion_cluster_optimo.txt").write_text(interpretation, encoding="utf-8")

    # Paso 8 (Figura 4): mapa de dispersion por cluster.
    risk_scored = cluster_summary_df.copy()
    risk_scored["risk_score"] = (
        risk_scored["Average Brightness(K)"]
        + risk_scored["Average FRP(MW)"]
        + risk_scored["Average Confidence(%)"]
    )
    high_risk_cluster = int(risk_scored.loc[risk_scored["risk_score"].idxmax(), "Cluster"])
    low_risk_cluster = int(risk_scored.loc[risk_scored["risk_score"].idxmin(), "Cluster"])

    cluster_color_map = {
        high_risk_cluster: "red",
        low_risk_cluster: "green",
    }
    cluster_label_map = {
        high_risk_cluster: f"Cluster {high_risk_cluster} (High Potential)",
        low_risk_cluster: f"Cluster {low_risk_cluster} (Moderate Potential)",
    }

    df_for_plot = df.copy()
    df_for_plot["cluster"] = final_labels + 1
    plot_cluster_map(
        df_for_plot,
        figures_dir / "figura4_cluster_map_mexico_2022.png",
        cluster_color_map=cluster_color_map,
        cluster_label_map=cluster_label_map,
    )

    return {
        "records": int(df.shape[0]),
        "best_k": int(best_k),
        "descriptive_table": descriptive_df_rounded,
        "validation_table": validation_df_rounded,
        "cluster_summary_table": cluster_summary_rounded,
        "interpretation": interpretation,
    }
