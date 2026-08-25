from pathlib import Path
import duckdb
import pandas as pd


class DataLoader:
    """Charge les fichiers CSV de la BDD depuis src/ vers data/."""

    def __init__(self, data_dir: str | Path | None = None):
        # Détermine le dossier racine du projet (un niveau au-dessus de 'src/')
        if data_dir is None:
            project_root = Path(__file__).resolve().parent.parent
            self.data_dir = project_root / "data"
        else:
            self.data_dir = Path(data_dir)

        self.con = duckdb.connect(database=":memory:")

        self.tables = [
            "customers",
            "delivery_events",
            "driver_monthly_metrics",
            "drivers",
            "facilities",
            "fuel_purchases",
            "loads",
            "maintenance_records",
            "routes",
            "safety_incidents",
            "trailers",
            "trips",
            "truck_utilization_metrics",
            "trucks",
        ]

    def load_table(self, table_name: str) -> pd.DataFrame:
        """Charge une table spécifique."""
        file_path = self.data_dir / f"{table_name}.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Le fichier {file_path} est introuvable.")

        query = f"SELECT * FROM read_csv_auto('{file_path.as_posix()}')"
        return self.con.execute(query).df()

    def load_all(self) -> dict[str, pd.DataFrame]:
        """Charge l'ensemble des tables sous forme de dictionnaire."""
        return {table: self.load_table(table) for table in self.tables}


if __name__ == "__main__":
    # Test local depuis src/
    loader = DataLoader()
    data = loader.load_all()

    print("--- CHARGEMENT RÉUSSI ---")
    print(f"Dossier source : {loader.data_dir}")
    for name, df in data.items():
        print(f"• Table '{name}': {len(df)} lignes, {len(df.columns)} colonnes")