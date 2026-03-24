from __future__ import annotations

import numpy as np
import pandas as pd


def build_cluster_summary(
    df_original: pd.DataFrame,
    data_scaled: np.ndarray,
    labels: np.ndarray,
) -> pd.DataFrame:
    """Paso 7 (Tabla 3): medias por cluster y desviacion estandar global del cluster."""
    rows = []
    unique_clusters = sorted(np.unique(labels))

    for cluster_id in unique_clusters:
        mask = labels == cluster_id
        cluster_raw = df_original.loc[mask]
        cluster_scaled = data_scaled[mask]

        # Adaptacion fiel al paper: un solo valor de Std. Deviation por cluster.
        cluster_std = float(np.std(cluster_scaled, ddof=1)) if cluster_scaled.size > 1 else float("nan")

        rows.append(
            {
                "Cluster": int(cluster_id + 1),
                "Average Brightness(K)": float(cluster_raw["brightness"].mean()),
                "Average FRP(MW)": float(cluster_raw["frp"].mean()),
                "Average Confidence(%)": float(cluster_raw["confidence"].mean()),
                "Std. Deviation": cluster_std,
                "Number of Data": int(mask.sum()),
            }
        )

    return pd.DataFrame(rows).sort_values("Cluster").reset_index(drop=True)


def interpret_cluster_risk(summary_df: pd.DataFrame) -> str:
    """Genera interpretacion textual de potencial de incendio por cluster."""
    scored = summary_df.copy()
    scored["risk_score"] = (
        scored["Average Brightness(K)"]
        + scored["Average FRP(MW)"]
        + scored["Average Confidence(%)"]
    )

    high_row = scored.loc[scored["risk_score"].idxmax()]
    low_row = scored.loc[scored["risk_score"].idxmin()]

    return (
        f"Cluster {int(high_row['Cluster'])} presenta mayor potencial de incendio "
        f"(brightness={high_row['Average Brightness(K)']:.2f}, "
        f"FRP={high_row['Average FRP(MW)']:.2f}, "
        f"confidence={high_row['Average Confidence(%)']:.2f}). "
        f"Cluster {int(low_row['Cluster'])} representa un potencial moderado en comparacion."
    )
