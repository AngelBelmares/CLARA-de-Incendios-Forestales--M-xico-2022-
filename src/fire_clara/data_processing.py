from __future__ import annotations

import pandas as pd

from .config import DESCRIPTIVE_COLUMNS, FEATURE_COLUMNS


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Paso 1 (Methods): carga el CSV y conserva solo variables del paper."""
    df = pd.read_csv(csv_path)
    df = df.loc[:, FEATURE_COLUMNS].copy()
    df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return df


def build_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Paso 2 (Tabla 1): media, minimo, maximo, moda y desviacion estandar."""
    rows = []
    stats_names = [
        "Mean",
        "Minimum",
        "Maximum",
        "Mode",
        "Std. Deviation",
    ]

    for stat_name in stats_names:
        row = {"Descriptive Statistics": stat_name}
        for col in DESCRIPTIVE_COLUMNS:
            series = df[col]
            if stat_name == "Mean":
                row[col] = series.mean()
            elif stat_name == "Minimum":
                row[col] = series.min()
            elif stat_name == "Maximum":
                row[col] = series.max()
            elif stat_name == "Mode":
                mode_values = series.mode(dropna=True)
                row[col] = mode_values.iloc[0] if not mode_values.empty else float("nan")
            elif stat_name == "Std. Deviation":
                row[col] = series.std()
        rows.append(row)

    result = pd.DataFrame(rows)
    result = result.rename(
        columns={
            "brightness": "Brightness(°K)",
            "frp": "Frp(MW)",
            "confidence": "Confidence(%)",
        }
    )
    return result
