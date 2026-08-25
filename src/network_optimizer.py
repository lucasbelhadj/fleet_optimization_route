from pathlib import Path
import cvxpy as cp
import networkx as nx
import numpy as np
import pandas as pd


class NetworkOptimizer:
    """Formule et résout le problème d'optimisation convexe multi-produit (Multi-Commodity Flow)."""

    def __init__(
        self, graph: nx.DiGraph, project_root: str | Path | None = None
    ):
        self.graph = graph
        # Exclusion des nœuds isolés
        self.nodes = [n for n, d in graph.degree() if d > 0]
        self.edges = list(graph.edges)

        if project_root is None:
            self.project_root = Path(__file__).resolve().parent.parent
        else:
            self.project_root = Path(project_root)

    def solve_network_flow(
        self,
        demands: dict[tuple[str, str], float],
        solver: str = "CLARABEL",
        gamma_congestion: float = 5.0,
        buffer_unit_cost: float = 0.05,
        z_alpha: float = 1.645,
    ) -> dict:
        """Construit et résout le programme convexe Multi-Commodity Flow."""
        num_nodes = len(self.nodes)
        num_edges = len(self.edges)
        node_to_idx = {node: i for i, node in enumerate(self.nodes)}

        # 1. Validation et filtrage des paires O-D connectées
        valid_demands = {}
        for (s, t), flow_req in demands.items():
            if s in node_to_idx and t in node_to_idx:
                if nx.has_path(self.graph, s, t):
                    valid_demands[(s, t)] = flow_req
                else:
                    print(f"⚠️ Trajet impossible (pas de chemin orienté) : '{s}' -> '{t}'")
            else:
                print(f"⚠️ Site(s) ignoré(s) car isolé(s) : '{s}' ou '{t}'")

        if not valid_demands:
            raise ValueError("Aucune demande d'acheminement réalisable sur ce réseau.")

        commodities = list(valid_demands.keys())
        num_commodities = len(commodities)

        # 2. Variables de Décision
        x_k = cp.Variable((num_edges, num_commodities), nonneg=True, name="commodity_flows")
        x_total = cp.sum(x_k, axis=1)
        b = cp.Variable(num_nodes, nonneg=True, name="node_buffers")

        # 3. Métriques d'arêtes
        capacities = np.array([
            float(self.graph.edges[e].get("capacity", 500.0)) for e in self.edges
        ])
        distances = np.array([
            float(self.graph.edges[e].get("typical_distance_miles", 300.0)) for e in self.edges
        ])
        base_rates = np.array([
            float(self.graph.edges[e].get("rate_per_mile", 2.5)) for e in self.edges
        ])
        fuel_rates = np.array([
            float(self.graph.edges[e].get("fuel_surcharge_per_mile", 0.4)) for e in self.edges
        ])

        # 4. Fonction Objectif Convexe
        cost_transport = cp.sum(cp.multiply((base_rates + fuel_rates) * distances, x_total))
        cost_buffers = buffer_unit_cost * cp.sum_squares(b)
        cost_congestion = gamma_congestion * cp.sum(cp.inv_pos(capacities - x_total))

        objective = cp.Minimize(cost_transport + cost_buffers + cost_congestion)

        # 5. Contraintes
        constraints = [x_total <= capacities - 0.1]

        A = np.zeros((num_nodes, num_edges))
        for j, (u, v) in enumerate(self.edges):
            A[node_to_idx[u], j] += 1.0
            A[node_to_idx[v], j] -= 1.0

        for k, (s, t) in enumerate(commodities):
            req = valid_demands[(s, t)]
            d_k = np.zeros(num_nodes)
            d_k[node_to_idx[s]] = req
            d_k[node_to_idx[t]] = -req
            constraints.append(A @ x_k[:, k] == d_k)

        for (s, t) in commodities:
            path = nx.shortest_path(self.graph, s, t)
            path_edges = list(zip(path[:-1], path[1:]))

            mu_sum = sum(
                float(self.graph.edges[e].get("avg_detention", 15.0)) for e in path_edges
            )
            sigma_sq_sum = sum(
                (float(self.graph.edges[e].get("avg_detention", 15.0)) * 0.5) ** 2
                for e in path_edges
            )

            required_buffer = mu_sum + z_alpha * np.sqrt(sigma_sq_sum)
            path_node_indices = [node_to_idx[v] for v in path]
            constraints.append(cp.sum(b[path_node_indices]) >= required_buffer)

        # 6. Résolution
        prob = cp.Problem(objective, constraints)
        available_solvers = cp.installed_solvers()
        chosen_solver = solver if solver in available_solvers else "CLARABEL"

        prob.solve(solver=getattr(cp, chosen_solver), verbose=False)

        if prob.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            raise ValueError(f"Échec de l'optimisation. Statut : {prob.status}")

        # 7. Structuration des résultats
        df_flows = pd.DataFrame({
            "source": [e[0] for e in self.edges],
            "target": [e[1] for e in self.edges],
            "optimal_flow": x_total.value,
            "capacity": capacities,
            "utilization_pct": (x_total.value / capacities) * 100,
        }).sort_values(by="optimal_flow", ascending=False)

        df_buffers = pd.DataFrame({
            "hub": self.nodes,
            "optimal_buffer_min": b.value,
        }).sort_values(by="optimal_buffer_min", ascending=False)

        return {
            "status": prob.status,
            "total_cost": prob.value,
            "transport_cost": cost_transport.value,
            "buffer_cost": cost_buffers.value,
            "congestion_cost": cost_congestion.value,
            "df_flows": df_flows,
            "df_buffers": df_buffers,
        }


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

    sample_demands = {
        ("Seattle, WA", "Dallas, TX"): 15.0,
        ("Detroit, MI", "Atlanta, GA"): 20.0,
        ("Los Angeles, CA", "Chicago, IL"): 25.0,
    }

    optimizer = NetworkOptimizer(G)
    results = optimizer.solve_network_flow(demands=sample_demands)

    print("\n=======================================================")
    print("===   RÉSULTATS DE L'OPTIMISATION CONVEXE (MCF)     ===")
    print("=======================================================")
    print(f"Statut du solveur    : {results['status']}")
    print(f"Coût Total Minimisé  : ${results['total_cost']:,.2f}")
    print(f"  ├─ Part Transport  : ${results['transport_cost']:,.2f}")
    print(f"  ├─ Part Tampons    : ${results['buffer_cost']:,.2f}")
    print(f"  └─ Part Congestion : ${results['congestion_cost']:,.2f}\n")

    print("=== TOP 5 ALLOCATION DES TAMPONS PAR HUB (b*) ===")
    print(results["df_buffers"].head(5).to_string(index=False))

    print("\n=== TOP 5 TRONÇONS LES PLUS CHARGÉS (Flux vs Capacité) ===")
    print(results["df_flows"].head(5).to_string(index=False))