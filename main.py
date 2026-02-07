#!/usr/bin/env python3
"""
IJSS Paper - Complete Figure Generation Suite (v6 - Final with Formation)
Splitted into modular files for GitHub/Zenodo
"""

import os
import matplotlib.pyplot as plt
from analysis import run_monte_carlo, generate_latex_tables
from plotting import (
    generate_figure_1, generate_figure_2, generate_figure_3,
    generate_figure_4, generate_figure_5, generate_figure_6, generate_figure_7
)

def generate_all(output_dir: str = "./figures", run_mc: bool = True):
    """
    Generate all figures and tables for the paper
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("  IJSS Paper - Complete Figure & Table Generation (v6 Final)")
    print("=" * 70)
    print(f"\n  Output directory: {output_dir}")
    print(f"  Monte Carlo: {'Enabled' if run_mc else 'Disabled'}")
    
    # Run Monte Carlo for tables
    mc_results = None
    if run_mc:
        mc_results = run_monte_carlo(n_trials=50)
        generate_latex_tables(mc_results, output_dir)
    
    # Generate all figures
    figures = [
        ("fig1_trajectory.pdf", generate_figure_1),
        ("fig2_clearance.pdf", generate_figure_2),
        ("fig3_computation.pdf", lambda p: generate_figure_3(p, mc_results)),
        ("fig4_sequential.pdf", generate_figure_4),
        ("fig5_mpc_horizons.pdf", generate_figure_5),
        ("fig6_formation_error.pdf", generate_figure_6),
        ("fig7_formation.pdf", generate_figure_7),
    ]
    
    for filename, gen_func in figures:
        filepath = os.path.join(output_dir, filename)
        try:
            gen_func(filepath)
        except Exception as e:
            print(f"  ERROR generating {filename}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("  Generation Complete!")
    print("=" * 70)
    plt.show()

if __name__ == "__main__":
    generate_all(output_dir="./figures", run_mc=True)