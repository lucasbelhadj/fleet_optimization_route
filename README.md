# Stochastic Logistics Network Optimization & Resilience Framework

A data-driven, convex optimization and stochastic simulation framework designed to model, analyze, and optimize flow distribution and buffer allocation across complex logistics networks ($\vert{}V\vert{}=25$, $\vert{}E\vert{}=58$).

By combining **Monte-Carlo Graph Diffusion** with a **Multi-Commodity Flow (MCF) Convex Optimizer**, this project reduces delay propagation cascades by ~27% while minimizing combined transport, buffer, and congestion costs.

---

## Key Features

* **Graph-Based Infrastructure Modeling**: Builds a directed multi-attribute network using `NetworkX` representing logistics hubs, route distances, capacities, base tariffs, and historical detention noise.
* **Stochastic Monte-Carlo Simulation Engine**: Simulates heavy-tailed delay propagation (Log-Normal shock injections and Gamma-distributed route transit noise) to quantify vulnerability and amplification metrics ($A_i$) across hubs.
* **Convex Multi-Commodity Flow (MCF) Optimizer**: Formulates and solves a Disciplined Convex Programming (DCP) problem via `CVXPY` (utilizing `CLARABEL` or `GUROBI`) to optimize flow routes and hub buffer times ($b_v^*$).
* **Percolation Resilience Constraints**: Dynamically guarantees buffer absorption bounds ($z_{\alpha} \cdot \sigma$) across primary origin-destination paths under configurable risk confidence levels ($1-\alpha$).
* **Financial & Operational Impact Evaluation**: Translates delay reduction into concrete KPIs including fuel consumption savings from reduced idling, truck-hour revenue gains, and transit time variance reduction.
* **Topological Network Rendering**: Generates high-resolution visualization maps indicating hub buffer sizing and edge capacity utilization.

---

## Mathematical Formalization

### 1. Network Graph

Let $G = (V, E)$ be a directed graph where $V$ denotes logistics hubs ($\vert{}V\vert{}=25$) and $E$ represents transit routes ($\vert{}E\vert{}=58$). Each commodity $k = (s, t)$ carries a demand $d_k \ge 0$.

### 2. Decision Variables

* $x_{uv}^k \ge 0$: Flow on edge $(u,v) \in E$ for commodity $k$.
* $x_{uv} = \sum_{k} x_{uv}^k$: Total aggregated flow on edge $(u,v)$.
* $b_v \ge 0$: Buffer time allocation (in minutes) at hub $v \in V$.

### 3. Convex Objective Function

The objective function $f(\mathbf{x}, \mathbf{b})$ is strictly convex on its open domain $\Omega$:

$$\min_{\mathbf{x}, \mathbf{b}} \quad f(\mathbf{x}, \mathbf{b}) = f_{\text{transport}}(\mathbf{x}) + f_{\text{buffer}}(\mathbf{b}) + f_{\text{congestion}}(\mathbf{x})$$

$$f(\mathbf{x}, \mathbf{b}) = \sum_{(u,v) \in E} (r_{uv} + g_{uv}) d_{uv} x_{uv} + \sum_{v \in V} h_v b_v^2 + \sum_{(u,v) \in E} \frac{\gamma_{uv}}{C_{uv} - x_{uv}}$$

Where:

* $r_{uv}, g_{uv}$: Base rate and fuel surcharge per mile on route $(u,v)$.
* $d_{uv}$: Physical distance between hub $u$ and hub $v$.
* $h_v$: Buffer holding penalty coefficient at hub $v$.
* $C_{uv}$: Maximum volumetric transit capacity of edge $(u,v)$.
* $\gamma_{uv}$: Congestion scaling factor (BPR-style barrier penalty).

### 4. Constraints Domain ($\Omega$)

* **Flow Conservation (Kirchhoff's Law per Commodity)**:

$$\forall v \in V, \, \forall k=(s,t): \quad \sum_{w \in \delta^+(v)} x_{vw}^k - \sum_{u \in \delta^-(v)} x_{uv}^k = \begin{cases} d_k & \text{if } v = s \\ -d_k & \text{if } v = t \\ 0 & \text{otherwise} \end{cases}$$


* **Edge Capacity Bound**:

$$x_{uv} < C_{uv}, \quad \forall (u,v) \in E$$


* **Stochastic Cascade Absorption Bound**:

$$\sum_{v \in P_{st}} b_v \ge \sum_{(u,w) \in P_{st}} \mu_{uw} + z_{\alpha} \sqrt{\sum_{(u,w) \in P_{st}} \sigma_{uw}^2}, \quad \forall P_{st} \in \mathcal{P}_{st}$$



---

## Project Architecture

```text
Logistic_Stochastic_Optimization/
├── data/                           # Input datasets (CSV / DuckDB tables)
│   ├── facilities.csv              # Hub metadata (locations, types)
│   ├── routes.csv                  # Route attributes (distances, capacities)
│   ├── trips.csv                   # Historical trip data
│   └── delivery_events.csv         # Detention and delay records
├── src/                            # Source code modules
│   ├── data_loader.py              # Data ingestion and preprocessing engine
│   ├── graph_builder.py            # NetworkX graph instantiation pipeline
│   ├── stochastic_sim.py           # Monte-Carlo delay propagation engine
│   ├── network_optimizer.py        # CVXPY Multi-Commodity Convex Solver
│   └── evaluate_and_plot.py        # Financial metrics & matplotlib visualization
├── network_topology_optimized.png  # Generated network topology plot
├── requirements.txt                # Python dependency specifications
└── README.md                       # Documentation

```

---

## Installation & Setup

### Prerequisites

* Python 3.10+
* Virtual Environment (recommended)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/your-username/Logistic_Stochastic_Optimization.git
cd Logistic_Stochastic_Optimization

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt

```

### 2. Dependencies Summary

* `cvxpy`: Convex optimization modeling framework.
* `clarabel`: High-performance interior-point SOCP solver.
* `networkx`: Graph structures and shortest path routing.
* `numpy` / `pandas`: Numerical computations and data tabularization.
* `matplotlib`: Topographical network plotting.

---

## Execution Workflow

### 1. Run Convex Optimization

Solves the Multi-Commodity Flow problem and outputs optimal hub buffer allocations ($ b_v^* $) and route flow loads ($ x_{uv}^* $):

```bash
python src/network_optimizer.py

```

### 2. Run Comparative Stochastic Simulation

Executes Monte-Carlo simulations under both unoptimized (baseline) and optimized ($b_v^*$) buffer allocations to measure vulnerability reduction:

```bash
python src/stochastic_sim.py

```

### 3. Generate Evaluation Metrics & Network Visualization

Computes financial gains, transit time improvements, and outputs `network_topology_optimized.png`:

```bash
python src/evaluate_and_plot.py

```

---

## Validated Results & Benchmark

| Performance Metric | Baseline (Fixed 30m Buffer) | Optimized Allocation ($b^*$) | Delta / Gain |
| --- | --- | --- | --- |
| **Max Delay Amplification Factor** | $130.8$ (Seattle, WA) | $95.2$ (Atlanta, GA) | **-27.2% reduction** |
| **Avg Network Total Delay / Shock** | $4,964.5$ min | $3,531.8$ min | **-1,432.7 min saved** |
| **P95 Peak Amplification Risk** | $370.5$ | $230.5$ | **-37.8% lower tail risk** |
| **Estimated Monthly Fuel Savings** | — | — | **~$4,000 – $6,000 / month** |
| **Truck Idle Capacity Value** | — | — | **+$15,000 – $35,000 / month** |

---

## Network Limitations & Structural Analysis

While the convex optimization and Monte-Carlo framework successfully reduces stochastic delay propagation, the model relies on several core operational abstractions that must be addressed before real-world deployment.

### Key Model Constraints

* **Absence of Multi-Drop / LTL Routing**: The current formulation models continuous point-to-point flows ($x_{uv}$) under a Full Truckload (FTL) assumption. It lacks support for Less-than-Truckload (LTL) multi-stop consolidations, where a single vehicle services multiple intermediate pickup/delivery nodes without returning to a hub.
* **Continuous Flow vs. Discrete Fleet Mechanics**: Flows are treated as continuous variables rather than integer-valued truck units. This abstracts away critical operational constraints including fleet sizing, driver Hours-of-Service (HOS) regulations, and empty backhaul minimization (*deadheading*).
* **Network Volumetric Underutilization**: Peak edge utilization across the optimized network reaches only ~7% (35 out of 500 capacity units). This highlights a structural gap: either the baseline test demand vector is severely under-scaled, or the existing infrastructure suffers from costly capacity over-provisioning.
* **Lack of Hard Time Windows (Customer SLAs)**: Allocated hub buffers ($\mathbf{b}^*$) absorb mean stochastic detention noise, but the model does not enforce hard delivery time-window constraints (e.g., strict client appointment slots or penalty-heavy Service Level Agreements).
