from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd


class StochasticSimulator:
    """Moteur de simulation stochastique par Monte-Carlo avec tampons dynamiques/optimisés."""

    def __init__(
        self,
        graph: nx.DiGraph,
        project_root: str | Path | None = None,
        seed: int = 42,
    ):
        self.graph = graph
        self.rng = np.random.default_rng(seed)

        if project_root is None:
            self.project_root = Path(__file__).resolve().parent.parent
        else:
            self.project_root = Path(project_root)

    def _sample_initial_shock(self, mean_delay: float = 60.0) -> float:
        """Génère un choc initial selon une loi Log-Normale (queue lourde)."""
        sigma = 0.75
        mu = np.log(mean_delay) - (sigma**2) / 2
        return float(self.rng.lognormal(mean=mu, sigma=sigma))

    def propagate_shock(
        self,
        start_node: str,
        initial_shock: float,
        buffers: dict[str, float] | float = 30.0,
    ) -> dict[str, float]:
        """Simule la cascade d'un retard en appliquant les tampons spécifiques à chaque hub."""
        delays = {node: 0.0 for node in self.graph.nodes}
        delays[start_node] = initial_shock

        queue = [start_node]
        visited_edges = set()

        while queue:
            current_node = queue.pop(0)
            current_delay = delays[current_node]

            if current_delay <= 0:
                continue

            for successor in self.graph.successors(current_node):
                edge_key = (current_node, successor)
                if edge_key in visited_edges:
                    continue

                edge_data = self.graph.edges[edge_key]
                hist_detention = float(edge_data.get("avg_detention", 0.0))
                
                road_noise = self.rng.gamma(shape=2.0, scale=max(1.0, hist_detention / 4.0))

                # Extrait le tampon du hub aval (spécifique au nœud ou uniforme)
                if isinstance(buffers, dict):
                    node_buffer = buffers.get(successor, 0.0)
                else:
                    node_buffer = float(buffers)

                # Retard transmis = Retard Amont + Bruit Route - Tampon du Hub Aval
                transmitted_delay = max(0.0, current_delay + road_noise - node_buffer)

                if transmitted_delay > delays[successor]:
                    delays[successor] = transmitted_delay
                    visited_edges.add(edge_key)
                    queue.append(successor)

        return delays

    def run_monte_carlo(
        self,
        num_simulations: int = 500,
        buffers: dict[str, float] | float = 30.0,
        critical_threshold_min: float = 45.0,
    ) -> pd.DataFrame:
        """Exécute N simulations Monte-Carlo sous l'allocation de tampons fournie."""
        nodes = list(self.graph.nodes)
        results = []

        for node in nodes:
            total_network_delays = []
            amplification_factors = []
            impacted_node_counts = []

            for _ in range(num_simulations):
                shock = self._sample_initial_shock(mean_delay=60.0)
                delay_map = self.propagate_shock(
                    start_node=node,
                    initial_shock=shock,
                    buffers=buffers,
                )

                total_delay = sum(delay_map.values())
                impacted_nodes = sum(
                    1 for d in delay_map.values() if d >= critical_threshold_min
                )

                total_network_delays.append(total_delay)
                amplification_factors.append(total_delay / shock)
                impacted_node_counts.append(impacted_nodes)

            results.append(
                {
                    "hub": node,
                    "avg_amplification_factor": float(np.mean(amplification_factors)),
                    "p95_amplification_factor": float(np.percentile(amplification_factors, 95)),
                    "avg_total_network_delay_min": float(np.mean(total_network_delays)),
                    "percolation_risk_pct": float(
                        (np.mean(impacted_node_counts) / len(nodes)) * 100
                    ),
                }
            )

        df_results = pd.DataFrame(results)
        return df_results.sort_values(
            by="avg_amplification_factor", ascending=False
        ).reset_index(drop=True)


if __name__ == "__main__":
    from data_loader import DataLoader
    from graph_builder import GraphBuilder
    from network_optimizer import NetworkOptimizer

    # 1. Chargement & Graphe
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

    # 2. Optimisation Convexe pour obtenir b*
    demands = {
        ("Seattle, WA", "Dallas, TX"): 50.0,
        ("Detroit, MI", "Atlanta, GA"): 80.0,
        ("Los Angeles, CA", "Chicago, IL"): 100.0,
    }
    optimizer = NetworkOptimizer(G)
    opt_results = optimizer.solve_network_flow(demands=demands)
    
    # Extraire le dictionnaire des tampons optimaux {hub: optimal_buffer_min}
    optimal_buffers = dict(
        zip(opt_results["df_buffers"]["hub"], opt_results["df_buffers"]["optimal_buffer_min"])
    )

    # 3. Simulation comparative
    sim = StochasticSimulator(G, seed=42)
    
    print("\n--- Exécution Monte-Carlo AVANT Optimisation (Buffer = 30 min fixe) ---")
    df_before = sim.run_monte_carlo(num_simulations=200, buffers=30.0)
    print(df_before.head(3).to_string(index=False))

    print("\n--- Exécution Monte-Carlo APRÈS Optimisation (Tampons b* Optimaux) ---")
    df_after = sim.run_monte_carlo(num_simulations=200, buffers=optimal_buffers)
    print(df_after.head(3).to_string(index=False))