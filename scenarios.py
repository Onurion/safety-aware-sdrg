import numpy as np
from config import SimulationConfig, ObstacleState

def create_headon_scenario(config: SimulationConfig):
    """Head-on collision scenario: Agent +x, Obstacle -x"""
    def ref_traj(t):
        return np.array([t * 1.5, 0.0]), np.array([1.5, 0.0])
    
    def obstacles(t):
        return [ObstacleState(
            position=np.array([35.0 - t * 2.0, 0.0]),
            velocity=np.array([-2.0, 0.0]),
            radius=config.obstacle_radius
        )]
    return ref_traj, obstacles

def create_sequential_scenario(config: SimulationConfig):
    """Sequential static obstacles scenario"""
    def ref_traj(t):
        return np.array([t * 1.2, 0.0]), np.array([1.2, 0.0])
    
    def obstacles(t):
        return [
            ObstacleState(np.array([12.0, 0.0]), np.zeros(2), 1.2),
            ObstacleState(np.array([25.0, 0.0]), np.zeros(2), 1.2),
            ObstacleState(np.array([38.0, 0.0]), np.zeros(2), 1.2),
        ]
    return ref_traj, obstacles

def create_formation_obstacle_scenario(config: SimulationConfig):
    """Formation scenario with dynamic obstacle crossing"""
    def obstacles(t):
        # Dynamic obstacle crossing the formation path
        obs1_pos = np.array([20.0 - t * 1.0, -8.0 + t * 0.8])
        # Static obstacle in the path
        obs2_pos = np.array([35.0, 0.0])
        
        return [
            ObstacleState(obs1_pos, np.array([-1.0, 0.8]), 1.2),
            ObstacleState(obs2_pos, np.zeros(2), 1.5),
        ]
    return obstacles