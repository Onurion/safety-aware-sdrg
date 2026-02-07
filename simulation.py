import numpy as np
from typing import Dict, List, Callable
from config import SimulationConfig
from controllers import BaseController, SDRGController

def run_simulation(controller: BaseController, config: SimulationConfig,
                   ref_traj_func: Callable, obstacles_func: Callable,
                   init_offset: np.ndarray = None) -> Dict:
    """Run single agent simulation"""
    controller.reset()
    dt = config.dt
    steps = int(config.duration / dt)
    
    ref_pos_0, _ = ref_traj_func(0)
    if init_offset is None:
        init_offset = np.zeros(2)
    
    current_pos = ref_pos_0 + init_offset
    current_vel = np.zeros(2)
    
    data = {
        'time': np.zeros(steps),
        'position': np.zeros((steps, 2)),
        'velocity': np.zeros((steps, 2)),
        'control': np.zeros((steps, 2)),
        'clearance': np.zeros(steps),
        'tracking_error': np.zeros(steps),
        'ref_position': np.zeros((steps, 2)),
        'obs_position': np.zeros((steps, 2)),
    }
    
    for step in range(steps):
        t = step * dt
        data['time'][step] = t
        
        ref_pos, ref_vel = ref_traj_func(t)
        data['ref_position'][step] = ref_pos
        
        obstacles = obstacles_func(t)
        if obstacles:
            data['obs_position'][step] = obstacles[0].position
        
        measured_pos = current_pos + np.random.randn(2) * config.position_noise
        measured_vel = current_vel + np.random.randn(2) * config.velocity_noise
        
        control = controller.compute_control(measured_pos, measured_vel, 
                                             ref_pos, ref_vel, obstacles)
        
        data['position'][step] = current_pos
        data['velocity'][step] = current_vel
        data['control'][step] = control
        data['tracking_error'][step] = np.linalg.norm(current_pos - ref_pos)
        
        min_clearance = float('inf')
        for obs in obstacles:
            dist = np.linalg.norm(current_pos - obs.position)
            clearance = dist - obs.radius - config.vehicle_radius
            min_clearance = min(min_clearance, clearance)
        data['clearance'][step] = min_clearance if min_clearance != float('inf') else 10.0
        
        current_vel = current_vel + control * dt
        vel_mag = np.linalg.norm(current_vel)
        if vel_mag > config.max_velocity:
            current_vel = current_vel / vel_mag * config.max_velocity
        current_pos = current_pos + current_vel * dt
    
    data['min_clearance'] = np.min(data['clearance'])
    data['mean_clearance'] = np.mean(data['clearance'])
    data['tracking_rmse'] = np.sqrt(np.mean(data['tracking_error']**2))
    data['max_tracking_error'] = np.max(data['tracking_error'])
    data['max_control_norm'] = np.max(np.linalg.norm(data['control'], axis=1))
    data['collision'] = data['min_clearance'] < 0
    return data

def run_formation_simulation(config: SimulationConfig, 
                             obstacles_func: Callable,
                             formation_offsets: List[np.ndarray],
                             leader_speed: float = 1.5) -> Dict:
    """Run multi-agent formation simulation"""
    dt = config.dt
    steps = int(config.duration / dt)
    n_followers = len(formation_offsets)
    n_agents = 1 + n_followers
    
    controllers = [SDRGController(config) for _ in range(n_agents)]
    
    leader_pos = np.array([0.0, 0.0])
    leader_vel = np.array([leader_speed, 0.0])
    
    positions = [leader_pos.copy()]
    velocities = [leader_vel.copy()]
    
    for offset in formation_offsets:
        positions.append(leader_pos + np.array(offset))
        velocities.append(leader_vel.copy())
    
    data = {
        'time': np.zeros(steps),
        'leader_position': np.zeros((steps, 2)),
        'leader_velocity': np.zeros((steps, 2)),
        'follower_positions': np.zeros((steps, n_followers, 2)),
        'follower_velocities': np.zeros((steps, n_followers, 2)),
        'formation_errors': np.zeros((steps, n_followers)),
        'clearances': np.zeros((steps, n_agents)),
        'obs_positions': [],
    }
    
    for step in range(steps):
        t = step * dt
        data['time'][step] = t
        
        obstacles = obstacles_func(t)
        obs_pos_list = [obs.position.copy() for obs in obstacles]
        data['obs_positions'].append(obs_pos_list)
        
        leader_desired = np.array([t * leader_speed, 0.0])
        leader_ref_vel = np.array([leader_speed, 0.0])
        
        leader_control = controllers[0].compute_control(
            positions[0], velocities[0], leader_desired, leader_ref_vel, obstacles
        )
        
        data['leader_position'][step] = positions[0].copy()
        data['leader_velocity'][step] = velocities[0].copy()
        
        for i, offset in enumerate(formation_offsets):
            follower_idx = i + 1
            follower_desired = positions[0] + np.array(offset)
            
            follower_control = controllers[follower_idx].compute_control(
                positions[follower_idx], velocities[follower_idx],
                follower_desired, leader_ref_vel, obstacles
            )
            
            data['follower_positions'][step, i] = positions[follower_idx].copy()
            data['follower_velocities'][step, i] = velocities[follower_idx].copy()
            
            actual_offset = positions[follower_idx] - positions[0]
            data['formation_errors'][step, i] = np.linalg.norm(actual_offset - np.array(offset))
            
            velocities[follower_idx] = velocities[follower_idx] + follower_control * dt
            vel_mag = np.linalg.norm(velocities[follower_idx])
            if vel_mag > config.max_velocity:
                velocities[follower_idx] = velocities[follower_idx] / vel_mag * config.max_velocity
            positions[follower_idx] = positions[follower_idx] + velocities[follower_idx] * dt
        
        for agent_idx in range(n_agents):
            min_clear = float('inf')
            agent_pos = positions[agent_idx]
            for obs in obstacles:
                dist = np.linalg.norm(agent_pos - obs.position)
                clearance = dist - obs.radius - config.vehicle_radius
                min_clear = min(min_clear, clearance)
            data['clearances'][step, agent_idx] = min_clear if min_clear != float('inf') else 10.0
        
        velocities[0] = velocities[0] + leader_control * dt
        vel_mag = np.linalg.norm(velocities[0])
        if vel_mag > config.max_velocity:
            velocities[0] = velocities[0] / vel_mag * config.max_velocity
        positions[0] = positions[0] + velocities[0] * dt
    
    return data