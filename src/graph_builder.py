from pathlib import Path
import networkx as nx
import pandas as pd


class GraphBuilder:
    """Construit le graphe orienté (DiGraph) du réseau logistique à partir des CSV."""

    def __init__(self):
        self.graph = nx.DiGraph()

    def build_graph(
        self,
        facilities_df: pd.DataFrame,
        routes_df: pd.DataFrame,
        trips_df: pd.DataFrame | None = None,
        loads_df: pd.DataFrame | None = None,
        delivery_events_df: pd.DataFrame | None = None,
    ) -> nx.DiGraph:
        """Construit la structure du graphe.
        
        - Nœuds : Identifiés par 'city, state' (ou facility_id si mappé)
        - Arêtes : Liaisons entre (origin_city, origin_state) -> (destination_city, destination_state)
        """
        self.graph.clear()

        # 1. Ajout des nœuds (FACILITIES)
        # Si facilities.csv contient city et state, on crée un identifiant unique "city_state"
        has_city_state = "city" in facilities_df.columns and "state" in facilities_df.columns

        for _, row in facilities_df.iterrows():
            if has_city_state:
                node_id = f"{row['city']}, {row['state']}"
            else:
                node_id = row["facility_id"]
                
            node_attrs = row.to_dict()
            self.graph.add_node(node_id, **node_attrs)

        # 2. Calcul des métriques moyennes historiques par route (si données fournies)
        route_stats = {}
        if (
            trips_df is not None
            and loads_df is not None
            and delivery_events_df is not None
        ):
            # Détection du nom de la colonne de retard dans delivery_events
            detention_col = next(
                (col for col in ["detention", "detention_minutes", "detention_hours", "delay_minutes"] 
                 if col in delivery_events_df.columns),
                None
            )

            agg_dict = {
                "total_trips": ("trip_id", "count"),
                "avg_fuel_gallons_used": ("fuel_gallons_used", "mean"),
                "avg_duration": ("actual_duration_hours", "mean"),
            }

            if detention_col:
                agg_dict["avg_detention"] = (detention_col, "mean")

            trips_enriched = (
                trips_df.merge(loads_df[["load_id", "route_id"]], on="load_id", how="inner")
                .merge(delivery_events_df, on="trip_id", how="left")
            )

            stats = trips_enriched.groupby("route_id").agg(**agg_dict).reset_index()
            route_stats = stats.set_index("route_id").to_dict(orient="index")

        # 3. Ajout des arêtes à partir de routes.csv
        for _, row in routes_df.iterrows():
            u = f"{row['origin_city']}, {row['origin_state']}"
            v = f"{row['destination_city']}, {row['destination_state']}"
            route_id = row["route_id"]

            edge_attrs = row.to_dict()

            # Attachement des métriques calculées si disponibles
            if route_id in route_stats:
                edge_attrs.update(route_stats[route_id])

            self.graph.add_edge(u, v, **edge_attrs)

        # Recherche des nœuds de degré 0 (sans entrée ni sortie)
        isolates = list(nx.isolates(self.graph))
        print(f"Nombre de nœuds isolés : {len(isolates)}")
        print("Liste des sites isolés :", isolates)

        # Supprime les nœuds sans aucune route rattachée
        self.graph.remove_nodes_from(list(nx.isolates(self.graph)))
        
        return self.graph


if __name__ == "__main__":
    from data_loader import DataLoader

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

    print("--- CONSTRUCTION DU GRAPHE RÉUSSIE ---")
    print(f"• Nombre de nœuds (Villes/Facilities) : {G.number_of_nodes()}")
    print(f"• Nombre d'arêtes (Routes)            : {G.number_of_edges()}")

    sample_edge = list(G.edges)[0]
    print(f"\nExemple d'arête {sample_edge} :")
    for k, v in G.edges[sample_edge].items():
        print(f"  - {k}: {v}")

