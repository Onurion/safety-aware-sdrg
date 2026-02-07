import numpy as np
import os
from typing import Dict
from config import SimulationConfig
from scenarios import create_headon_scenario
from simulation import run_simulation
from controllers import (
    SDRGController, SDRGBaselineController, MPCController, 
    CBFQPController, APFController
)

def run_monte_carlo(n_trials: int = 50, seed: int = 42) -> Dict:
    print(f"\n{'='*60}")
    print(f"  Running Monte Carlo Simulation ({n_trials} trials)")
    print(f"{'='*60}")
    
    np.random.seed(seed)
    config = SimulationConfig(duration=20.0).with_noise(pos_noise=0.05, vel_noise=0.02)
    ref_traj, obstacles_func = create_headon_scenario(config)
    
    methods = ['sdrg', 'sdrg_b', 'mpc', 'cbf_qp', 'apf']
    results = {method: {
        'min_clearances': [], 'tracking_rmses': [], 'max_controls': [],
        'computation_times': [], 'collisions': 0,
    } for method in methods}
    
    for trial in range(n_trials):
        if (trial + 1) % 10 == 0:
            print(f"  Trial {trial + 1}/{n_trials}...")
        
        init_offset = np.random.randn(2) * 0.2
        controllers = {
            'sdrg': SDRGController(config),
            'sdrg_b': SDRGBaselineController(config),
            'mpc': MPCController(config, horizon=25),
            'cbf_qp': CBFQPController(config),
            'apf': APFController(config),
        }
        
        for method, ctrl in controllers.items():
            data = run_simulation(ctrl, config, ref_traj, obstacles_func, init_offset)
            results[method]['min_clearances'].append(data['min_clearance'])
            results[method]['tracking_rmses'].append(data['tracking_rmse'])
            results[method]['max_controls'].append(data['max_control_norm'])
            results[method]['computation_times'].extend(ctrl.computation_times)
            if data['collision']:
                results[method]['collisions'] += 1
    
    for method in methods:
        mc = np.array(results[method]['min_clearances'])
        results[method]['stats'] = {
            'success_rate': 100 * (1 - results[method]['collisions'] / n_trials),
            'min_clearance_mean': np.mean(mc),
            'min_clearance_std': np.std(mc),
            'min_clearance_5pct': np.percentile(mc, 5),
            'min_clearance_median': np.median(mc),
            'min_clearance_95pct': np.percentile(mc, 95),
            'min_clearance_worst': np.min(mc),
            'tracking_rmse': np.mean(results[method]['tracking_rmses']),
            'max_control': np.mean(results[method]['max_controls']),
            'comp_time_mean': np.mean(results[method]['computation_times']) * 1000,
            'comp_time_std': np.std(results[method]['computation_times']) * 1000,
        }
    print(f"  Monte Carlo complete!")
    return results

def generate_latex_tables(mc_results: Dict, output_dir: str = "./"):
    methods_order = ['sdrg', 'sdrg_b', 'mpc', 'cbf_qp', 'apf']
    method_names = {
        'sdrg': 'SDRG (proposed)', 'sdrg_b': 'SDRG-B (dist-based)',
        'mpc': 'MPC ($N=25$)', 'cbf_qp': 'CBF-QP', 'apf': 'APF',
    }
    
    # Table I Generation
    table1 = r"""
\begin{table}[!t]
\centering
\caption{Monte Carlo Performance Summary ($n=50$ trials, head-on scenario)}
\label{tab:monte_carlo}
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{l c c c c c}
\toprule
\textbf{Method} & \textbf{Success} & \textbf{Min Clearance} & \textbf{Formation RMSE} & \textbf{Comp. Time} & \textbf{Max Control} \\
                & \textbf{Rate (\%)} & \textbf{(m), mean $\pm$ std} & \textbf{(m)} & \textbf{(ms)} & \textbf{(m/s$^2$)} \\
\midrule
"""
    for method in methods_order:
        s = mc_results[method]['stats']
        sr = f"\\textbf{{{s['success_rate']:.0f}}}" if s['success_rate'] == 100 else f"{s['success_rate']:.0f}"
        table1 += f"{method_names[method]} & {sr} & "
        table1 += f"${s['min_clearance_mean']:.2f} \\pm {s['min_clearance_std']:.2f}$ & "
        table1 += f"{s['tracking_rmse']:.2f} & {s['comp_time_mean']:.3f} & {s['max_control']:.2f} \\\\\n"
    table1 += r"""\bottomrule
\end{tabular}
\vspace{1mm}
\raggedright
\footnotesize{Success defined as min clearance $>0$ throughout trial. Bold indicates 100\% safety.}
\end{table}
"""

    # Table II Generation
    table2 = r"""
\begin{table}[!t]
\centering
\caption{Safety Margin Distribution ($n=50$ trials)}
\label{tab:percentiles}
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{l c c c c}
\toprule
\textbf{Method} & \textbf{5th \%ile} & \textbf{Median} & \textbf{95th \%ile} & \textbf{Worst Case} \\
                & \textbf{(m)}        & \textbf{(m)}    & \textbf{(m)}        & \textbf{(m)} \\
\midrule
"""
    for method in methods_order:
        s = mc_results[method]['stats']
        def fmt_val(v): return f"$-{abs(v):.2f}$" if v < 0 else f"{v:.2f}"
        table2 += f"{method_names[method]} & {fmt_val(s['min_clearance_5pct'])} & "
        table2 += f"{fmt_val(s['min_clearance_median'])} & {fmt_val(s['min_clearance_95pct'])} & "
        table2 += f"{fmt_val(s['min_clearance_worst'])} \\\\\n"
    table2 += r"""\bottomrule
\end{tabular}
\vspace{1mm}
\raggedright
\footnotesize{Negative values indicate collision penetration depth.}
\end{table}
"""
    
    with open(os.path.join(output_dir, "table1_monte_carlo.tex"), 'w') as f: f.write(table1)
    with open(os.path.join(output_dir, "table2_percentiles.tex"), 'w') as f: f.write(table2)
    print(f"\n  LaTeX tables saved to {output_dir}")
    return table1, table2