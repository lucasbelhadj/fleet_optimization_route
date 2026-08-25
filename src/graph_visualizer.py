from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import networkx as nx


class GraphVisualizer:
    """Génère et exporte des visualisations graphiques du réseau logistique."""

    def __init__(self, graph: nx.DiGraph, project_root: str | Path | None = None):
        self.graph = graph
        
        if project_root is None:
            self.project_root = Path(__file__).resolve().parent.parent
        else:
            self.project_root = Path(project_root)

    def save_network_image(
        self, relative_output_path: str = "outputs/figures/network_graph.png"
    ) -> None:
        """Génère une image PNG du graphe orienté et la sauvegarde au bon endroit."""
        output_file = self.project_root / relative_output_path
        output_file.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(16, 12))

        # 1. Disposition spatiale des nœuds
        pos = nx.spring_layout(self.graph, k=0.8, seed=42)

        # 2. Taille des nœuds basée sur la centralité (Betweenness)
        betweenness = nx.betweenness_centrality(self.graph)
        node_sizes = [betweenness[node] * 6000 + 400 for node in self.graph.nodes]

        # 3. Extraction des retards et création du ScalarMappable pour la Colorbar
        detentions = [
            data.get("avg_detention", 0.0)
            for _, _, data in self.graph.edges(data=True)
        ]

        # Normalisation des valeurs pour le dégradé de couleur
        vmin = min(detentions) if detentions else 0
        vmax = max(detentions) if detentions else 1
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.cm.YlOrRd

        # Création du ScalarMappable explicite exigé par Matplotlib
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

        # 4. Dessin des nœuds et étiquettes
        nx.draw_networkx_nodes(
            self.graph,
            pos,
            node_size=node_sizes,
            node_color="skyblue",
            edgecolors="black",
            linewidths=1,
            alpha=0.9,
            ax=ax,
        )

        nx.draw_networkx_labels(
            self.graph,
            pos,
            font_size=8,
            font_weight="bold",
            font_family="sans-serif",
            ax=ax,
        )

        # 5. Dessin des arêtes orientées
        nx.draw_networkx_edges(
            self.graph,
            pos,
            arrowstyle="->",
            arrowsize=14,
            edge_color=detentions,
            edge_cmap=cmap,
            edge_vmin=vmin,
            edge_vmax=vmax,
            width=1.8,
            alpha=0.8,
            ax=ax,
        )

        # 6. Colorbar alimentée par le ScalarMappable (sm)
        cbar = fig.colorbar(sm, shrink=0.8, ax=ax)
        cbar.set_label("Temps d'attente moyen / Détention (minutes)", fontsize=10)

        # 7. Titre et ajustements
        ax.set_title(
            "Réseau Logistique Orienté - Cartographie des Goulots d'Étranglement\n"
            "(Taille du nœud = Centralité stratégique | Couleur de la route = Retard)",
            fontsize=13,
            pad=15,
        )
        ax.set_axis_off()
        fig.tight_layout()

        # Sauvegarde
        fig.savefig(output_file, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f" Image du graphe enregistrée avec succès : {output_file.resolve()}")


if __name__ == "__main__":
    from data_loader import DataLoader
    from graph_builder import GraphBuilder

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

    viz = GraphVisualizer(G)
    viz.save_network_image()