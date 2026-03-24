from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite importar el paquete local src/fire_clara sin instalarlo.
ROOT = Path(__file__).resolve().parent
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from fire_clara.config import resolve_paths
from fire_clara.pipeline import run_study


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replica del estudio CLARA para incendios forestales en Mexico 2022"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Ruta al CSV de FIRMS MODIS. Por defecto usa fire_archive_M-C61_729208.csv en el root.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Ruta base de salida. Por defecto usa ./outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_paths = resolve_paths(ROOT)

    csv_path = Path(args.csv) if args.csv else default_paths["csv"]
    if args.output:
        output_root = Path(args.output)
        figures_dir = output_root / "figures"
        tables_dir = output_root / "tables"
    else:
        figures_dir = default_paths["figures"]
        tables_dir = default_paths["tables"]

    results = run_study(csv_path=csv_path, figures_dir=figures_dir, tables_dir=tables_dir)

    print(f"Registros analizados: {results['records']}")
    print("\nTabla 1 - Estadisticas descriptivas")
    print(results["descriptive_table"].to_string(index=False))

    print("\nTabla 2 - Evaluacion de k (Dunn y Silhouette)")
    print(results["validation_table"].to_string(index=False))
    print(f"\nk optimo (Silhouette maximo): {results['best_k']}")

    print("\nTabla 3 - Resumen por cluster optimo")
    print(results["cluster_summary_table"].to_string(index=False))

    print("\nInterpretacion")
    print(results["interpretation"])


if __name__ == "__main__":
    main()
