import os
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import DataLoader
from graph_builder import GraphBuilder
from network_optimizer import NetworkOptimizer
from stochastic_sim import StochasticSimulator


def run_full_evaluation():
    # 1. Chargement et construction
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

    # 2. Optimisation Convexe
    demands = {
        ("Seattle, WA", "Dallas, TX"): 15.0,
        ("Detroit, MI", "Atlanta, GA"): 20.0,
        ("Los Angeles, CA", "Chicago, IL"): 25.0,
    }
    optimizer = NetworkOptimizer(G)
    opt_res = optimizer.solve_network_flow(demands=demands)

    optimal_buffers = dict(
        zip(
            opt_res["df_buffers"]["hub"],
            opt_res["df_buffers"]["optimal_buffer_min"],
        )
    )

    # 3. Simulation Monte-Carlo
    sim = StochasticSimulator(G, seed=42)
    df_before = sim.run_monte_carlo(num_simulations=150, buffers=30.0)
    df_after = sim.run_monte_carlo(num_simulations=150, buffers=optimal_buffers)

    # 4. Métriques Financières et Opérationnelles
    avg_delay_before = df_before["avg_total_network_delay_min"].mean()
    avg_delay_after = df_after["avg_total_network_delay_min"].mean()
    saved_delay_min_per_event = avg_delay_before - avg_delay_after
    saved_hours_per_event = saved_delay_min_per_event / 60.0

    fuel_idle_consumption_gal_per_hr = 0.9
    fuel_price_per_gal = 4.10
    hourly_truck_value = 85.0
    estimated_events_per_month = 20

    monthly_fuel_savings = (
        saved_hours_per_event
        * fuel_idle_consumption_gal_per_hr
        * fuel_price_per_gal
        * estimated_events_per_month
    )
    monthly_revenue_gain = (
        saved_hours_per_event
        * hourly_truck_value
        * estimated_events_per_month
    )

    pct_transit_time_improvement = (
        (avg_delay_before - avg_delay_after) / avg_delay_before
    ) * 100

    print("\n" + "=" * 55)
    print("      RAPPORT DE GAINS ET PERFORMANCE INFRALASTRUCTURE")
    print("=" * 55)
    print(f"• Retard réseau moyen économisé : {saved_delay_min_per_event:.1f} min / choc")
    print(f"• Gain de Chiffre d'Affaires estimé : ${monthly_revenue_gain:,.2f} / mois")
    print(f"• Économies de Carburant estimées  : ${monthly_fuel_savings:,.2f} / mois")
    print(f"• Impact Temps de Trajet (Retard)  : -{pct_transit_time_improvement:.1f} %")
    print("=" * 55)

    # 5. Génération du Graphe
    plot_network_graph(G, opt_res)


def plot_network_graph(G: nx.DiGraph, opt_res: dict):
    plt.figure(figsize=(14, 10))
    ax = plt.gca()

    active_nodes = [n for n, d in G.degree() if d > 0]
    sub_G = G.subgraph(active_nodes)
    pos = nx.spring_layout(sub_G, seed=42, k=0.8)

    buffer_dict = dict(zip(opt_res["df_buffers"]["hub"], opt_res["df_buffers"]["optimal_buffer_min"]))
    df_flows = opt_res["df_flows"].set_index(["source", "target"])

    # 1. Nœuds : Bleu uniforme + Taille dépendant du tampon b*
    node_sizes = [300 + buffer_dict.get(node, 0.0) * 12 for node in sub_G.nodes()]

    # 2. Normalisation des couleurs des arêtes (0% à 20% d'utilisation)
    norm = mcolors.Normalize(vmin=0, vmax=20)
    cmap = plt.cm.YlOrRd

    edge_widths = []
    edge_colors_mapped = []

    for u, v in sub_G.edges():
        if (u, v) in df_flows.index:
            flow = df_flows.loc[(u, v), "optimal_flow"]
            util = float(df_flows.loc[(u, v), "utilization_pct"])
            edge_widths.append(1.2 + float(flow) * 0.15)
            edge_colors_mapped.append(cmap(norm(util)))
        else:
            edge_widths.append(0.8)
            edge_colors_mapped.append(cmap(norm(0.0)))

    # Dessin des composants
    nx.draw_networkx_nodes(
        sub_G, pos, node_size=node_sizes, node_color="#87CEEB", edgecolors="black", alpha=0.9, ax=ax
    )
    nx.draw_networkx_edges(
        sub_G, pos, width=edge_widths, edge_color=edge_colors_mapped,
        arrows=True, arrowsize=12, alpha=0.8, ax=ax
    )
    nx.draw_networkx_labels(sub_G, pos, font_size=8, font_weight="bold", ax=ax)

    # Colorbar dédiée via ScalarMappable
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label("Taux d'utilisation de la route (%)")

    plt.title(
        "Cartographie du Réseau Optimisé\n(Taille des hubs = Tampon b* | Couleur des routes = Taux de charge %)",
        fontsize=12, pad=15
    )
    plt.axis("off")
    plt.tight_layout()

    # Sauvegarde sécurisée
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "outputs" / "figures" / "network_topology_optimized.png"

    try:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"\n📸 Image du graphe enregistrée : '{output_path}'")
    except OSError:
        fallback_path = Path.home() / "network_topology_optimized.png"
        plt.savefig(fallback_path, dpi=300, bbox_inches="tight")
        print(f"\n📸 Image enregistrée dans votre dossier personnel : '{fallback_path}'")

    plt.close()


if __name__ == "__main__":
    run_full_evaluation()