import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

# =============================================================================
# PUBLICATION-QUALITY SETTINGS
# =============================================================================
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'serif',
    'mathtext.fontset': 'dejavuserif',
})

# =============================================================================
# COLOR SCHEME AND LABELS
# =============================================================================
COLORS = {
    'sdrg': '#1f77b4',      # Blue - Proposed method
    'sdrg_b': '#ff7f0e',    # Orange - Ablation baseline
    'mpc': '#2ca02c',       # Green - MPC
    'cbf_qp': '#9467bd',    # Purple - CBF-QP
    'apf': '#d62728',       # Red - APF
    'nominal': '#7f7f7f',   # Gray - Reference trajectory
    'obstacle': '#404040',  # Dark gray - Obstacles
    'collision_zone': '#ffcccc',  # Light red - Collision zone
    'leader': '#1f77b4',    # Blue - Leader
    'follower1': '#ff7f0e', # Orange - Follower 1
    'follower2': '#2ca02c', # Green - Follower 2
    'follower3': '#d62728', # Red - Follower 3
    'formation_link': '#888888',  # Gray - Formation links
}

LABELS = {
    'sdrg': 'SDRG (proposed)',
    'sdrg_b': 'SDRG-B (distance-based)',
    'mpc': 'MPC (N=25)',
    'cbf_qp': 'CBF-QP (vel-dependent)',
    'apf': 'APF (velocity-aware)',
}

MARKERS = {
    'sdrg': 'o', 'sdrg_b': 's', 'mpc': '^', 'cbf_qp': 'D', 'apf': 'X',
}

LINESTYLES = {
    'sdrg': '-', 'sdrg_b': '-', 'mpc': '-', 'cbf_qp': '--', 'apf': '-',
}

LINEWIDTHS = {
    'sdrg': 2.5, 'sdrg_b': 2.0, 'mpc': 2.0, 'cbf_qp': 2.0, 'apf': 2.0,
}

# =============================================================================
# DATACLASSES
# =============================================================================
@dataclass
class SimulationConfig:
    """Configuration parameters for simulation"""
    dt: float = 0.05
    duration: float = 20.0
    vehicle_radius: float = 0.3
    safety_margin: float = 0.5
    max_velocity: float = 3.0
    max_acceleration: float = 2.0
    max_deceleration: float = 2.5
    max_lateral_accel: float = 1.8
    obstacle_radius: float = 1.0
    
    # Noise parameters for Monte Carlo
    position_noise: float = 0.0
    velocity_noise: float = 0.0
    
    def with_noise(self, pos_noise: float = 0.1, vel_noise: float = 0.05):
        return SimulationConfig(
            dt=self.dt, duration=self.duration,
            vehicle_radius=self.vehicle_radius, safety_margin=self.safety_margin,
            max_velocity=self.max_velocity, max_acceleration=self.max_acceleration,
            max_deceleration=self.max_deceleration, max_lateral_accel=self.max_lateral_accel,
            obstacle_radius=self.obstacle_radius,
            position_noise=pos_noise, velocity_noise=vel_noise
        )

@dataclass
class ObstacleState:
    """Dynamic obstacle state"""
    position: np.ndarray
    velocity: np.ndarray
    radius: float