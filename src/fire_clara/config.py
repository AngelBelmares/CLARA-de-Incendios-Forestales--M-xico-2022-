from pathlib import Path

# Variables definidas por el paper (Methods / Abstract).
FEATURE_COLUMNS = ["latitude", "longitude", "brightness", "frp", "confidence"]
DESCRIPTIVE_COLUMNS = ["brightness", "frp", "confidence"]

# Umbrales usados en las Figuras 1 y 2 del paper.
BRIGHTNESS_THRESHOLD = 350
FRP_THRESHOLD = 50

# Rango de k definido por la Tabla 2 del paper.
K_RANGE = list(range(2, 9))

# Adaptacion computacional del Dunn Index para dataset grande de Mexico.
MAX_POINTS_PER_CLUSTER_FOR_DUNN = 500


def resolve_paths(base_dir: Path) -> dict:
    """Construye rutas estandar de entrada/salida del proyecto."""
    output_dir = base_dir / "outputs"
    return {
        "csv": base_dir / "fire_archive_M-C61_729208.csv",
        "figures": output_dir / "figures",
        "tables": output_dir / "tables",
    }
