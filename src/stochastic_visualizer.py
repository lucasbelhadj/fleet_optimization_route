from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class StochasticVisualizer:
    """Génère des visualisations avancées des goulots d'étranglement stochastiques."""

    def __init__(
        self, df_results: pd.DataFrame, project_root: str | Path | None = None
    ):
        self.df_results = df_results
        if project_root is None:
            self.project_root = Path(__file__).resolve().parent.parent
        else:
            self.project_root = Path(project_root)

    def plot_bottlenecks(
        self,
        top_n: int = 10,
        relative_output_path: str = "outputs/figures/stochastic_bottlenecks.png",
    ) -> None:
        """Génère un graphique à deux panneaux : Amplification et Risque de Percolation."""
        output_file = self.project_root / relative_output_path
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Préparation des données (ordre croissant pour l'affichage horizontal)
        df_top = self.df_results.head(top_n).sort_values(
            by="avg_amplification_factor", ascending=True
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

        # 1. Panneau Gauche : Facteurs d'Amplification (Moyenne vs P95)
        y_positions = np.arange(len(df_top))
        bar_height = 0.35

        ax1.barh(
            y_positions - bar_height / 2,
            df_top["avg_amplification_factor"],
            height=bar_height,
            color="#2b5c8f",
            label="Amplification Moyenne",
        )
        ax1.barh(
            y_positions + bar_height / 2,
            df_top["p95_amplification_factor"],
            height=bar_height,
            color="#d95f02",
            label="Pire Cas (P95)",
            alpha=0.85,
        )

        ax1.set_yticks(y_positions)
        ax1.set_yticklabels(df_top["hub"], fontsize=10, fontweight="bold")
        ax1.set_xlabel("Facteur d'Amplification (x Choc Initial)", fontsize=11)
        ax1.set_title(
            "Indice d'Amplification du Retard", fontsize=12, fontweight="bold"
        )
        ax1.legend(loc="lower right")
        ax1.grid(axis="x", linestyle="--", alpha=0.5)

        # 2. Panneau Droit : Taux de Percolation (% du réseau contaminé)
        bars = ax2.barh(
            y_positions,
            df_top["percolation_risk_pct"],
            color="#ae017e",
            height=0.5,
            alpha=0.85,
        )

        # Ajout des étiquettes de pourcentage directes
        for bar in bars:
            width = bar.get_width()
            ax2.text(
                width - 8,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.1f}%",
                va="center",
                ha="right",
                color="white",
                fontweight="bold",
                fontsize=9,
            )

        ax2.set_xlabel("Nœuds du Réseau Impactés (%)", fontsize=11)
        ax2.set_title(
            "Portée de la Cascade (Risque de Percolation)",
            fontsize=12,
            fontweight="bold",
        )
        ax2.set_xlim(0, 105)
        ax2.grid(axis="x", linestyle="--", alpha=0.5)

        fig.suptitle(
            "Diagnostic de Résilience Stochastique - Identification des Hubs Critiques",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout()

        fig.savefig(output_file, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f" Graphique enregistré avec succès : {output_file.resolve()}")


if __name__ == "__main__":
    from data_loader import DataLoader
    from graph_builder import GraphBuilder
    from stochastic_sim import StochasticSimulator

    # Execution du pipeline complet pour la figure
    loader = DataLoader()
    data = loader.load_all()

    builder = GraphBuilder()
    G = builder.build_graph(
        facilities_df=data["facilities"],
        routes_df=data["routes"],
        trips_df=data["trips"],
        loads_df=data["loads"],
        delivery_events_df=data["delivery_events"],
    )

    sim = StochasticSimulator(G, seed=42)
    df_bottlenecks = sim.run_monte_carlo(
        num_simulations=500, buffer_minutes=30.0, critical_threshold_min=45.0
    )

    viz = StochasticVisualizer(df_bottlenecks)
    viz.plot_bottlenecks(top_n=10)