import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from typing import Dict

from config import SimulationConfig, COLORS, LABELS, MARKERS, LINESTYLES, LINEWIDTHS
from controllers import (
    SDRGController, SDRGBaselineController, MPCController, 
    CBFQPController, APFController
)
from simulation import run_simulation, run_formation_simulation
from scenarios import (
    create_headon_scenario, create_sequential_scenario, 
    create_formation_obstacle_scenario
)

def generate_figure_1(save_path: str = None):
    print("\nGenerating Figure 1: Trajectory Overview...")
    config = SimulationConfig(duration=20.0)
    ref_traj, obstacles_func = create_headon_scenario(config)
    
    methods = ['sdrg', 'sdrg_b', 'mpc', 'cbf_qp', 'apf']
    controllers = {
        'sdrg': SDRGController(config), 'sdrg_b': SDRGBaselineController(config),
        'mpc': MPCController(config, horizon=25), 'cbf_qp': CBFQPController(config),
        'apf': APFController(config),
    }
    
    results = {}
    for name, ctrl in controllers.items():
        results[name] = run_simulation(ctrl, config, ref_traj, obstacles_func)
    
    fig = plt.figure(figsize=(16, 11))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.5, 1], hspace=0.35, wspace=0.25, bottom=0.12)
    
    ax_main = fig.add_subplot(gs[0, :])
    t_arr = results['sdrg']['time']
    ref_x = t_arr * 1.5
    ax_main.plot(ref_x, np.zeros_like(ref_x), '--', color=COLORS['nominal'], linewidth=2, zorder=1)
    
    obs_x = 35.0 - t_arr * 2.0
    ax_main.plot(obs_x, np.zeros_like(obs_x), ':', color='gray', alpha=0.5, linewidth=1)
    ax_main.annotate('Obstacle path (v = −2 m/s)', xy=(25, 0.4), fontsize=10, fontstyle='italic', color='gray')
    
    collision_info = {}
    for method in methods:
        min_clear = np.min(results[method]['clearance'])
        min_idx = np.argmin(results[method]['clearance'])
        min_time = results[method]['time'][min_idx]
        collision_info[method] = {'min': min_clear, 'time': min_time, 'collided': min_clear < 0}
    
    for method in ['apf', 'cbf_qp', 'mpc', 'sdrg_b', 'sdrg']:
        pos = results[method]['position']
        ax_main.plot(pos[:, 0], pos[:, 1], LINESTYLES[method], color=COLORS[method], 
                     linewidth=LINEWIDTHS[method], zorder=2)
        min_idx = np.argmin(results[method]['clearance'])
        marker = 'x' if collision_info[method]['collided'] else 'o'
        ax_main.plot(pos[min_idx, 0], pos[min_idx, 1], marker, color=COLORS[method], 
                     markersize=10, markeredgewidth=2, zorder=3)
    
    ax_main.set_xlabel('X Position (m)')
    ax_main.set_ylabel('Y Position (m)')
    ax_main.set_title('(a) Trajectory Overview', fontsize=12)
    ax_main.set_xlim(-2, 38)
    ax_main.set_ylim(-4, 4)
    ax_main.grid(True, alpha=0.3)
    ax_main.set_aspect('equal')
    
    snapshot_times = [8.0, 9.5, 10.5, 12.0]
    for i, t_snap in enumerate(snapshot_times):
        ax = fig.add_subplot(gs[1, i])
        step_idx = int(t_snap / config.dt)
        obs_pos = results['sdrg']['obs_position'][step_idx]
        
        ax.add_patch(plt.Circle(obs_pos, config.obstacle_radius, color=COLORS['obstacle'], alpha=0.8, zorder=10))
        ax.add_patch(plt.Circle(obs_pos, config.obstacle_radius + config.vehicle_radius + 0.5, 
                                fill=False, linestyle='--', color='#ff6b6b', linewidth=1.5, alpha=0.7))
        
        for method in methods:
            pos = results[method]['position'][step_idx]
            ax.plot(pos[0], pos[1], MARKERS[method], color=COLORS[method], 
                    markersize=12, markeredgewidth=2, markeredgecolor='white', zorder=11)
            clearance = results[method]['clearance'][step_idx]
            if method in ['sdrg', 'sdrg_b', 'mpc'] and abs(clearance) < 5:
                color = '#2ca02c' if clearance > 0 else '#d62728'
                ax.annotate(f'{clearance:.2f}m', xy=(pos[0], pos[1]), xytext=(pos[0]+0.5, pos[1]+0.5),
                            fontsize=8, color=color, fontweight='bold')
        
        ax.set_xlim(obs_pos[0] - 6, obs_pos[0] + 6)
        ax.set_ylim(-4, 4)
        ax.set_xlabel('X (m)')
        if i == 0: ax.set_ylabel('Y (m)')
        ax.set_title(f't = {t_snap}s', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    legend_elements = [Line2D([0], [0], color=COLORS['nominal'], linestyle='--', linewidth=2, label='Nominal Reference')]
    for method in methods:
        info = collision_info[method]
        label = f"{LABELS[method]} — collision at t={info['time']:.1f}s" if info['collided'] else f"{LABELS[method]} — min: {info['min']:.2f}m"
        legend_elements.append(Line2D([0], [0], color=COLORS[method], linestyle=LINESTYLES[method], 
                                      linewidth=2, marker=MARKERS[method], markersize=8, label=label))
    legend_elements.append(patches.Patch(facecolor=COLORS['obstacle'], label='Obstacle'))
    
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.01), framealpha=0.95, fontsize=10)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig

def generate_figure_2(save_path: str = None):
    print("\nGenerating Figure 2: Surface Clearance...")
    config = SimulationConfig(duration=20.0)
    ref_traj, obstacles_func = create_headon_scenario(config)
    
    methods = ['sdrg', 'sdrg_b', 'mpc', 'cbf_qp', 'apf']
    results = {}
    for name in methods:
        ctrl = {'sdrg': SDRGController, 'sdrg_b': SDRGBaselineController, 'mpc': MPCController, 
                'cbf_qp': CBFQPController, 'apf': APFController}[name](config)
        results[name] = run_simulation(ctrl, config, ref_traj, obstacles_func)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axhspan(-2, 0, alpha=0.15, color='red', label='Collision Zone')
    ax.axhline(y=0, color='black', linewidth=2)
    
    snapshot_times = [8.0, 9.5, 10.5, 12.0]
    for t_snap in snapshot_times:
        ax.axvline(x=t_snap, color='gray', linestyle=':', alpha=0.5)
        ax.text(t_snap, 5.3, f't={t_snap}s', ha='center', fontsize=9, color='gray')
    
    for method in ['apf', 'cbf_qp', 'mpc', 'sdrg_b', 'sdrg']:
        time_arr = results[method]['time']
        clearance = results[method]['clearance']
        min_clear = np.min(clearance)
        min_idx = np.argmin(clearance)
        label = f"{LABELS[method]} (min: {min_clear:.2f}m)"
        ax.plot(time_arr, clearance, LINESTYLES[method], color=COLORS[method], linewidth=2.5, label=label)
        marker = 'x' if min_clear < 0 else 'o'
        ax.plot(time_arr[min_idx], min_clear, marker, color=COLORS[method], markersize=12, markeredgewidth=2.5, zorder=10)
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Surface Clearance (m)')
    ax.set_title('Surface Clearance Over Time')
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_xlim(0, 20)
    ax.set_ylim(-1.5, 5.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig

def generate_figure_3(save_path: str = None, mc_results: Dict = None):
    print("\nGenerating Figure 3: Computation Time...")
    config = SimulationConfig(duration=20.0)
    ref_traj, obstacles_func = create_headon_scenario(config)
    methods = ['sdrg', 'sdrg_b', 'cbf_qp', 'mpc', 'apf']
    
    mean_times, std_times, labels, colors = [], [], [], []
    for method in methods:
        ctrl = {'sdrg': SDRGController, 'sdrg_b': SDRGBaselineController, 'mpc': MPCController, 
                'cbf_qp': CBFQPController, 'apf': APFController}[method](config)
        run_simulation(ctrl, config, ref_traj, obstacles_func)
        times_ms = np.array(ctrl.computation_times) * 1000
        mean_times.append(np.mean(times_ms))
        std_times.append(np.std(times_ms))
        labels.append(LABELS[method])
        colors.append(COLORS[method])
    
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(methods))
    bars = ax.bar(x, mean_times, yerr=std_times, capsize=5, color=colors, edgecolor='black', linewidth=1.2, alpha=0.85)
    
    for i, (bar, mean_val, std_val) in enumerate(zip(bars, mean_times, std_times)):
        height = bar.get_height()
        if mean_val > 1.0:
            ax.annotate(f'{mean_val:.2f} ± {std_val:.2f} ms', xy=(bar.get_x() + bar.get_width()/2, height*0.4),
                        ha='center', va='center', fontsize=11, fontweight='bold', color='white',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        else:
            ax.annotate(f'{mean_val:.3f} ms', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 5), textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Computation Time (ms)')
    ax.set_title('Mean Computation Time per Control Step')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_yscale('log')
    ax.set_ylim(1e-3, 50)
    ax.grid(True, axis='y', alpha=0.3)
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.annotate('1 ms (1 kHz control)', xy=(4.3, 1.3), fontsize=9, color='red')
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig

def generate_figure_4(save_path: str = None):
    print("\nGenerating Figure 4: Sequential Obstacles...")
    config = SimulationConfig(duration=40.0)
    ref_traj, obstacles_func = create_sequential_scenario(config)
    methods = ['sdrg', 'sdrg_b', 'mpc']
    results = {}
    for name in methods:
        ctrl = {'sdrg': SDRGController, 'sdrg_b': SDRGBaselineController, 'mpc': MPCController}[name](config)
        results[name] = run_simulation(ctrl, config, ref_traj, obstacles_func)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[1.2, 1])
    ax1 = axes[0]
    t_arr = results['sdrg']['time']
    ref_x = t_arr * 1.2
    ax1.plot(ref_x, np.zeros_like(ref_x), '--', color=COLORS['nominal'], linewidth=2, label='Nominal Reference')
    
    for obs_x in [12.0, 25.0, 38.0]:
        ax1.add_patch(plt.Circle((obs_x, 0), 1.2, color=COLORS['obstacle'], alpha=0.8))
        ax1.add_patch(plt.Circle((obs_x, 0), 1.2 + config.vehicle_radius + 0.5, fill=False, linestyle='--', color='#ff6b6b', alpha=0.5))
    
    for method in methods:
        pos = results[method]['position']
        ax1.plot(pos[:, 0], pos[:, 1], '-', color=COLORS[method], linewidth=2.5, label=LABELS[method])
    
    ax1.set_title('(a) Trajectory: Sequential Static Obstacles')
    ax1.legend(loc='upper left')
    ax1.set_xlim(-2, 50)
    ax1.set_ylim(-5, 5)
    ax1.set_aspect('equal')
    
    ax2 = axes[1]
    ax2.axhspan(-2, 0, alpha=0.15, color='red')
    ax2.axhline(y=0, color='black', linewidth=2)
    for method in methods:
        clearance = results[method]['clearance']
        min_clear = np.min(clearance)
        ax2.plot(results[method]['time'], clearance, '-', color=COLORS[method], linewidth=2.5, label=f"{LABELS[method]} (min: {min_clear:.2f}m)")
    
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Surface Clearance (m)')
    ax2.set_title('(b) Safety Margin Over Time')
    ax2.legend(loc='upper right')
    ax2.set_xlim(0, 40)
    ax2.set_ylim(-1, 5.5)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig

def generate_figure_5(save_path: str = None):
    print("\nGenerating Figure 5: MPC Horizon Comparison...")
    config = SimulationConfig(duration=20.0)
    ref_traj, obstacles_func = create_headon_scenario(config)
    controllers = {
        'sdrg': SDRGController(config),
        'mpc_20': MPCController(config, horizon=20),
        'mpc_50': MPCController(config, horizon=50),
    }
    results = {}
    for name, ctrl in controllers.items():
        results[name] = run_simulation(ctrl, config, ref_traj, obstacles_func)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax1 = axes[0]
    ax1.axhspan(-2, 0, alpha=0.15, color='red')
    ax1.axhline(y=0, color='black', linewidth=2)
    
    plot_configs = [('sdrg', 'SDRG', COLORS['sdrg'], '-'), ('mpc_20', 'MPC (N=20)', COLORS['mpc'], '-'), ('mpc_50', 'MPC (N=50)', '#1a5f1a', '--')]
    for name, label, color, ls in plot_configs:
        clearance = results[name]['clearance']
        min_clear = np.min(clearance)
        ax1.plot(results[name]['time'], clearance, ls, color=color, linewidth=2.5, label=f"{label} (min: {min_clear:.2f}m)")
    
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Surface Clearance (m)')
    ax1.set_title('(a) Safety Comparison')
    ax1.legend()
    ax1.set_xlim(0, 20)
    ax1.set_ylim(-1.5, 5.5)
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    mean_times = []
    std_times = []
    methods = ['sdrg', 'mpc_20', 'mpc_50']
    for name in methods:
        times_ms = np.array(controllers[name].computation_times) * 1000
        mean_times.append(np.mean(times_ms))
        std_times.append(np.std(times_ms))
    
    bars = ax2.bar(np.arange(3), mean_times, yerr=std_times, capsize=5, color=[COLORS['sdrg'], COLORS['mpc'], '#1a5f1a'], edgecolor='black')
    for bar, mean_val in zip(bars, mean_times):
        height = bar.get_height()
        xy_pos = (bar.get_x() + bar.get_width()/2, height*0.4) if mean_val > 1.0 else (bar.get_x() + bar.get_width()/2, height)
        va = 'center' if mean_val > 1.0 else 'bottom'
        color = 'white' if mean_val > 1.0 else 'black'
        ax2.annotate(f'{mean_val:.2f}ms', xy=xy_pos, ha='center', va=va, color=color, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7) if mean_val > 1.0 else None)
    
    ax2.set_ylabel('Computation Time (ms)')
    ax2.set_title('(b) Computational Cost')
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(['SDRG', 'MPC (N=20)', 'MPC (N=50)'])
    ax2.set_yscale('log')
    ax2.set_ylim(1e-2, 50)
    ax2.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig

def generate_figure_6(save_path: str = None):
    print("\nGenerating Figure 6: Formation Error (FLAGSHIP)...")
    config = SimulationConfig(duration=20.0)
    ref_traj, obstacles_func = create_headon_scenario(config)
    results = {}
    for name in ['sdrg', 'mpc', 'cbf_qp']:
        ctrl = {'sdrg': SDRGController, 'mpc': MPCController, 'cbf_qp': CBFQPController}[name](config)
        results[name] = run_simulation(ctrl, config, ref_traj, obstacles_func)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax1 = axes[0]
    for method in ['cbf_qp', 'mpc', 'sdrg']:
        error = results[method]['tracking_error']
        rmse = np.sqrt(np.mean(error**2))
        ls = '--' if method == 'cbf_qp' else '-'
        ax1.plot(results[method]['time'], error, ls, color=COLORS[method], linewidth=2.5,
                 label=f"{LABELS[method]}\n(RMSE: {rmse:.2f}m)")
    
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Formation Error [m]')
    ax1.set_title('(a) Formation Coherence')
    ax1.legend()
    ax1.set_xlim(0, 20)
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    rmse_vals, min_clears = [], []
    for method in ['sdrg', 'mpc', 'cbf_qp']:
        rmse_vals.append(np.sqrt(np.mean(results[method]['tracking_error']**2)))
        min_clears.append(np.min(results[method]['clearance']))
    
    x = np.arange(3)
    width = 0.35
    ax2.bar(x - width/2, rmse_vals, width, label='Formation RMSE (m)', color=[COLORS[m] for m in ['sdrg','mpc','cbf_qp']], alpha=0.85, edgecolor='black')
    bars2 = ax2.bar(x + width/2, min_clears, width, label='Min Clearance (m)', color=[COLORS[m] for m in ['sdrg','mpc','cbf_qp']], alpha=0.4, edgecolor='black', hatch='//')
    
    for bar, val in zip(bars2, min_clears):
        color = '#2ca02c' if val > 0 else '#d62728'
        ax2.annotate(f'{val:.2f}', xy=(bar.get_x() + bar.get_width()/2, max(val, 0)), xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10, fontweight='bold', color=color)
    
    ax2.axhline(y=0, color='black', linewidth=1)
    ax2.set_ylabel('Value (m)')
    ax2.set_title('(b) Safety vs. Task Coherence Trade-off')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['SDRG', 'MPC', 'CBF-QP'])
    ax2.legend()
    ax2.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    fig.patch.set_linewidth(2)
    fig.patch.set_edgecolor(COLORS['sdrg'])
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig

def generate_figure_7(save_path: str = None):
    print("\nGenerating Figure 7: Multi-Agent Formation...")
    config = SimulationConfig(duration=30.0)
    formation_offsets = [[-3.0, 2.0], [-3.0, -2.0], [-6.0, 0.0]]
    obstacles_func = create_formation_obstacle_scenario(config)
    data = run_formation_simulation(config, obstacles_func, formation_offsets, leader_speed=1.5)
    
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.5, 1, 1], hspace=0.3, wspace=0.3)
    agent_colors = [COLORS['leader'], COLORS['follower1'], COLORS['follower2'], COLORS['follower3']]
    agent_markers = ['o', 's', '^', 'D']
    
    ax_main = fig.add_subplot(gs[0, :])
    ax_main.plot(data['leader_position'][:, 0], data['leader_position'][:, 1], '-', color=agent_colors[0], linewidth=2.5, label='Leader')
    for i in range(3):
        pos = data['follower_positions'][:, i, :]
        ax_main.plot(pos[:, 0], pos[:, 1], '-', color=agent_colors[i+1], linewidth=2.0, label=f'Follower {i+1}', alpha=0.8)
    
    t_arr = data['time']
    ax_main.plot(t_arr * 1.5, np.zeros_like(t_arr), '--', color=COLORS['nominal'], linewidth=1.5, label='Nominal Path', alpha=0.7)
    
    snapshot_times = [5.0, 12.0, 20.0, 28.0]
    for t_snap in snapshot_times:
        step = int(t_snap / config.dt)
        if step >= len(data['time']): continue
        l_pos = data['leader_position'][step]
        f_positions = [data['follower_positions'][step, i, :] for i in range(3)]
        all_positions = [l_pos] + f_positions
        
        for i, pos_i in enumerate(all_positions):
            for j, pos_j in enumerate(all_positions):
                if i < j: ax_main.plot([pos_i[0], pos_j[0]], [pos_i[1], pos_j[1]], ':', color=COLORS['formation_link'], linewidth=1, alpha=0.5)
        
        for i, pos in enumerate(all_positions):
            ax_main.plot(pos[0], pos[1], agent_markers[i], color=agent_colors[i], markersize=10, markeredgecolor='white', zorder=10)
        ax_main.annotate(f't={t_snap:.0f}s', xy=(l_pos[0], l_pos[1] + 1.5), fontsize=9, ha='center', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    
    ax_main.set_xlabel('X Position (m)')
    ax_main.set_ylabel('Y Position (m)')
    ax_main.set_title('(a) Multi-Agent Formation Trajectory')
    ax_main.legend(loc='upper left', ncol=2)
    ax_main.set_xlim(-5, 50)
    ax_main.set_ylim(-10, 10)
    ax_main.set_aspect('equal')
    
    for i, t_snap in enumerate(snapshot_times):
        ax = fig.add_subplot(gs[1, i])
        step = int(t_snap / config.dt)
        if step >= len(data['time']): continue
        l_pos = data['leader_position'][step]
        f_positions = [data['follower_positions'][step, j, :] for j in range(3)]
        all_positions = [l_pos] + f_positions
        center_x, center_y = np.mean([p[0] for p in all_positions]), np.mean([p[1] for p in all_positions])
        
        if step < len(data['obs_positions']):
            for obs_pos in data['obs_positions'][step]:
                ax.add_patch(plt.Circle(obs_pos, 1.2, color=COLORS['obstacle'], alpha=0.8))
        
        for j, pos_j in enumerate(all_positions):
            for k, pos_k in enumerate(all_positions):
                if j < k: ax.plot([pos_j[0], pos_k[0]], [pos_j[1], pos_k[1]], '-', color=COLORS['formation_link'], linewidth=1.5, alpha=0.6)
        
        for j, (pos, marker, color) in enumerate(zip(all_positions, agent_markers, agent_colors)):
            ax.plot(pos[0], pos[1], marker, color=color, markersize=14, markeredgecolor='white', zorder=10)
            clearance = data['clearances'][step, j]
            c_color = '#2ca02c' if clearance > 0.5 else ('#ff8c00' if clearance > 0 else '#d62728')
            ax.annotate(f'{clearance:.1f}m', xy=(pos[0], pos[1] - 0.8), fontsize=8, ha='center', color=c_color, fontweight='bold')
        
        ax.set_xlim(center_x - 8, center_x + 8)
        ax.set_ylim(center_y - 6, center_y + 6)
        ax.set_title(f't = {t_snap:.0f}s')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    ax_clear = fig.add_subplot(gs[2, :2])
    ax_clear.axhspan(-1, 0, alpha=0.15, color='red')
    ax_clear.axhline(y=0, color='black', linewidth=2)
    names = ['Leader', 'Follower 1', 'Follower 2', 'Follower 3']
    for i in range(4):
        clearance = data['clearances'][:, i]
        ax_clear.plot(data['time'], clearance, '-', color=agent_colors[i], linewidth=2, label=names[i])
    ax_clear.set_xlabel('Time (s)')
    ax_clear.set_ylabel('Surface Clearance (m)')
    ax_clear.set_title('(b) Obstacle Clearance')
    ax_clear.legend(ncol=2, fontsize=9)
    ax_clear.grid(True, alpha=0.3)
    
    ax_form = fig.add_subplot(gs[2, 2:])
    for i in range(3):
        ax_form.plot(data['time'], data['formation_errors'][:, i], '-', color=COLORS[f'follower{i+1}'], linewidth=2, label=f'Follower {i+1}')
    ax_form.set_xlabel('Time (s)')
    ax_form.set_ylabel('Formation Error (m)')
    ax_form.set_title('(c) Formation Tracking Error')
    ax_form.legend(fontsize=9)
    ax_form.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig