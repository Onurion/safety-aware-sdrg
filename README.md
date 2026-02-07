# Safety-Aware Similarity Formation Control via State-Dependent Reference Generation

## 📢 Publication Notice

This repository contains the **official source code and simulation suite** for the research paper:

> **“Safety-Aware Similarity Formation Control via State-Dependent Reference Generation”**

📄 *Currently under review at the* **International Journal of Systems Science (IJSS)**.

If you use this code in your research, please cite the paper (BibTeX provided below) **once published**.

---

## 📖 Overview

This project implements the **Safety-Critical Dynamic Reference Governor (SDRG)**, a novel control framework for **multi-agent formation control in cluttered environments**.

The code provides a **comparative analysis** against state-of-the-art methods, including:

- **MPC** — Model Predictive Control (sampling-based)
- **CBF-QP** — Control Barrier Functions (Quadratic Programming)
- **APF** — Artificial Potential Fields (velocity-aware)

The suite **automatically generates** all figures and statistical tables (Monte Carlo analysis) presented in the manuscript.

---

## 📂 Repository Structure

The codebase is modularized for readability and extensibility:

```plaintext
.
├── main.py              # Entry point: runs simulations and generates all figures/tables
├── config.py            # Global simulation parameters, physical constants, plotting styles
├── scenarios.py         # Obstacles, reference trajectories, and formation definitions
├── controllers.py       # SDRG, MPC, CBF-QP, and APF control logic
├── simulation.py        # Physics engine and time-stepping (single & multi-agent)
├── analysis.py          # Monte Carlo engine and LaTeX table generation
├── plotting.py          # Matplotlib scripts for Figures 1–7
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip package manager


## Installation

- Clone the repository:

```bash
git clone https://github.com/Onurion/safety-aware-sdrg.git
cd safety-aware-sdrg
```

- Install dependencies:
```bash
python main.py
```
This will perform the following:
- Run the Monte Carlo simulations ($n=50$ trials).
- Generate LaTeX tables (table1_monte_carlo.tex, table2_percentiles.tex) in the output directory.
- Generate Figures 1–7 (PDF format) corresponding to the manuscript.

---

## 📊 Figures & Results

The code generates the following outputs in the ./figures directory:

| File | Description |
|------|-------------|
| `fig1_trajectory.pdf` | Trajectory overview with time-synchronized snapshots |
| `fig2_clearance.pdf` | Surface clearance evolution over time |
| `fig3_computation.pdf` | Computation time comparison (SDRG vs. MPC vs. CBF) |
| `fig4_sequential.pdf` | Sequential obstacle scenario demonstrating recovery |
| `fig5_mpc_horizons.pdf` | Ablation study on MPC horizon lengths |
| `fig6_formation_error.pdf` | **Flagship**: Safety vs. Formation Coherence trade-off |
| `fig7_formation.pdf` | Complete multi-agent formation demonstration (Leader–Follower) |

---

## 📝 Citation

Please use the following BibTeX entry for this repository (to be updated upon paper acceptance):
```bash
@article{SDRG_IJSS_2026,
  title={Safety-Aware Similarity Formation Control via State-Dependent Reference Generation},
  author={Akgün, Onur and İlhan, Ferruh},
  journal={International Journal of Systems Science},
  year={2026},
  note={Under Review}
}

```
## 📄 License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.