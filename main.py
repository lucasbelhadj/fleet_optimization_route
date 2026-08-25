import sys
from pathlib import Path

# Ajout du dossier src au PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data_loader import DataLoader
from graph_builder import GraphBuilder
from network_optimizer import NetworkOptimizer
from stochastic_sim import StochasticSimulator
from evaluate_and_plot import plot_network_graph


def main():
    print("==================================================================")
    print("   LANCEMENT DU PIPELINE LOGISTIQUE STOCHASTIQUE & OPTIMISATION   ")
    print("==================================================================\n")

    # 1. Ingestion des données
    print("📥 [1/5] Chargement des données d'infrastructures et de trajets...")
    loader = DataLoader(data_dir=PROJECT_ROOT / "data")
    data = loader.load_all()

    # 2. Construction du graphe orienté
    print("🕸️  [2/5] Instantation du réseau orienté (NetworkX)...")
    builder = GraphBuilder()
    G = builder.build_graph(
        facilities_df=data["facilities"],
        routes_df=data["routes"],
        trips_df=data["trips"],
        loads_df=data["loads"],
        delivery_events_df=data["delivery_events"],
    )
    print(f"   └─ Graphe chargé : {G.number_of_nodes()} hubs et {G.number_of_edges()} routes.")

    # 3. Formulation et Résolution de l'Optimisation Convexe (MCF)
    print("\n⚙️  [3/5] Résolution du problème d'optimisation convexe (CVXPY / Clarabel)...")
    demands = {
        ("Seattle, WA", "Dallas, TX"): 15.0,
        ("Detroit, MI", "Atlanta, GA"): 20.0,
        ("Los Angeles, CA", "Chicago, IL"): 25.0,
    }
    
    optimizer = NetworkOptimizer(G, project_root=PROJECT_ROOT)
    opt_res = optimizer.solve_network_flow(demands=demands)

    print(f"   ├─ Statut du solveur    : {opt_res['status']}")
    print(f"   ├─ Coût Total Minimisé  : ${opt_res['total_cost']:,.2f}")
    print(f"   ├─ Part Transport  : ${opt_res['transport_cost']:,.2f}")
    print(f"   ├─ Part Tampons    : ${opt_res['buffer_cost']:,.2f}")
    print(f"   └─ Part Congestion : ${opt_res['congestion_cost']:,.2f}")

    # 4. Simulation Monte-Carlo Comparative
    print("\n🎲 [4/5] Lancement des simulations Monte-Carlo de propagation des retards...")
    optimal_buffers = dict(
        zip(opt_res["df_buffers"]["hub"], opt_res["df_buffers"]["optimal_buffer_min"])
    )
    
    sim = StochasticSimulator(G, seed=42)
    df_before = sim.run_monte_carlo(num_simulations=150, buffers=30.0)
    df_after = sim.run_monte_carlo(num_simulations=150, buffers=optimal_buffers)

    # Calculs du bilan financier et opérationnel
    avg_delay_before = df_before["avg_total_network_delay_min"].mean()
    avg_delay_after = df_after["avg_total_network_delay_min"].mean()
    saved_delay_min = avg_delay_before - avg_delay_after
    saved_hours = saved_delay_min / 60.0

    # Hypothèses économiques
    fuel_savings_monthly = saved_hours * 0.9 * 4.10 * 20
    revenue_gain_monthly = saved_hours * 85.0 * 20
    pct_improvement = (saved_delay_min / avg_delay_before) * 100

    print("\n==================================================================")
    print("               BILAN DES PERFORMANCES ET GAINS METIER            ")
    print("==================================================================")
    print(f"• Temps de retard réseau économisé : {saved_delay_min:.1f} min / choc")
    print(f"• Gain de Chiffre d'Affaires estimé : ${revenue_gain_monthly:,.2f} / mois")
    print(f"• Économies de Carburant estimées  : ${fuel_savings_monthly:,.2f} / mois")
    print(f"• Réduction de la variance (retard) : -{pct_improvement:.1f} %")
    print("==================================================================")

    # 5. Génération du Graphe et Sauvegarde PNG
    print("\n📸 [5/5] Rendu topologique et cartographie du réseau...")
    plot_network_graph(G, opt_res)

    print("\n✅ Pipeline exécuté avec succès. Prêt pour le déploiement !")


if __name__ == "__main__":
    main()