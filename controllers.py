import numpy as np
import time
from typing import List
from config import SimulationConfig, ObstacleState

class BaseController:
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.computation_times: List[float] = []
    
    def reset(self):
        self.computation_times = []
    
    def compute_control(self, agent_pos, agent_vel, desired_pos, ref_vel, obstacles):
        raise NotImplementedError
    
    def _saturate_control(self, control: np.ndarray) -> np.ndarray:
        control_mag = np.linalg.norm(control)
        if control_mag > self.config.max_acceleration:
            control = control / control_mag * self.config.max_acceleration
        return control

class SDRGController(BaseController):
    def __init__(self, config: SimulationConfig):
        super().__init__(config)
        self.t_critical = 3.0
        self.t_margin = 1.0
        self.tau_gain = 1.5
        self.d_emergency = 0.8
    
    def compute_control(self, agent_pos, agent_vel, desired_pos, ref_vel, obstacles):
        t0 = time.perf_counter()
        formation_error = desired_pos - agent_pos
        avoidance_vel = np.zeros(2)
        emergency_active = False
        max_urgency = 0.0
        
        for obs in obstacles:
            rel_pos = obs.position - agent_pos
            rel_vel = obs.velocity - agent_vel
            dist = np.linalg.norm(rel_pos)
            d_surface = dist - obs.radius - self.config.vehicle_radius
            
            # TTC Calculation
            if dist > 0.01:
                closing_speed = -np.dot(rel_vel, rel_pos / dist)
            else:
                closing_speed = np.linalg.norm(rel_vel)
            
            if closing_speed > 0.01:
                t_collision = max(d_surface / closing_speed, 0.01)
            else:
                t_collision = float('inf')
            
            # TTA Calculation
            speed = np.linalg.norm(agent_vel)
            t_brake = speed / self.config.max_deceleration if speed > 0.01 else 0.0
            lateral_dist = obs.radius + self.config.vehicle_radius + self.config.safety_margin
            t_steer = np.sqrt(2 * lateral_dist / self.config.max_lateral_accel)
            t_avoid = max(t_brake, t_steer)
            t_critical = t_avoid + self.t_margin
            
            if d_surface < self.d_emergency:
                emergency_active = True
            
            if t_collision < t_critical + 2.0:
                urgency = np.clip((t_critical - t_collision) / self.tau_gain + 0.5, 0.0, 1.0)
                max_urgency = max(max_urgency, urgency)
                
                if dist > 0.01:
                    obs_dir = rel_pos / dist
                    perp = np.array([-obs_dir[1], obs_dir[0]])
                    if np.dot(agent_pos - obs.position, perp) < 0:
                        perp = -perp
                    
                    avoid_strength = urgency * (5.0 + 10.0 / max(d_surface, 0.1))
                    avoidance_vel += perp * avoid_strength - obs_dir * avoid_strength * 0.3
        
        if emergency_active:
            k_form, k_avoid, k_damp = 0.2, 12.0, 1.0
        elif max_urgency > 0.5:
            k_form, k_avoid, k_damp = 0.4, 8.0, 0.9
        else:
            k_form, k_avoid, k_damp = 1.0, 4.0, 0.8
        
        control = k_form * formation_error + k_avoid * avoidance_vel - k_damp * agent_vel
        control = self._saturate_control(control)
        self.computation_times.append(time.perf_counter() - t0)
        return control

class SDRGBaselineController(BaseController):
    def __init__(self, config: SimulationConfig):
        super().__init__(config)
        self.activation_distance = 6.0
        self.k_rep = 4.0
    
    def compute_control(self, agent_pos, agent_vel, desired_pos, ref_vel, obstacles):
        t0 = time.perf_counter()
        formation_error = desired_pos - agent_pos
        avoidance_vel = np.zeros(2)
        
        for obs in obstacles:
            to_obs = obs.position - agent_pos
            dist = np.linalg.norm(to_obs)
            d_surface = dist - obs.radius - self.config.vehicle_radius
            
            if dist < self.activation_distance and dist > 0.01:
                obs_dir = to_obs / dist
                perp = np.array([-obs_dir[1], obs_dir[0]])
                if np.dot(agent_pos - obs.position, perp) < 0:
                    perp = -perp
                
                avoid_strength = self.k_rep / max(d_surface, 0.1) ** 1.5
                avoidance_vel += perp * avoid_strength - obs_dir * avoid_strength * 0.2
        
        control = 1.0 * formation_error + 4.0 * avoidance_vel - 0.8 * agent_vel
        control = self._saturate_control(control)
        self.computation_times.append(time.perf_counter() - t0)
        return control

class APFController(BaseController):
    def __init__(self, config: SimulationConfig):
        super().__init__(config)
        self.k_att = 1.2
        self.k_rep = 12.0
        self.d0 = 10.0
        self.k_damp = 0.7
        self.velocity_factor = 2.5
    
    def compute_control(self, agent_pos, agent_vel, desired_pos, ref_vel, obstacles):
        t0 = time.perf_counter()
        F_att = self.k_att * (desired_pos - agent_pos)
        F_rep = np.zeros(2)
        
        for obs in obstacles:
            to_obs = obs.position - agent_pos
            dist = np.linalg.norm(to_obs)
            d_surface = dist - obs.radius - self.config.vehicle_radius
            rel_vel = agent_vel - obs.velocity
            closing_speed = max(0, -np.dot(rel_vel, to_obs / max(dist, 0.01)))
            effective_d0 = self.d0 + self.velocity_factor * closing_speed
            
            if d_surface < effective_d0 and d_surface > 0.01:
                rep_mag = self.k_rep * (1/d_surface - 1/effective_d0) / (d_surface**2)
                velocity_boost = 1.0 + 0.8 * closing_speed
                rep_mag *= velocity_boost
                
                away_dir = -to_obs / dist
                lateral = np.array([-away_dir[1], away_dir[0]])
                if np.dot(agent_pos, lateral) < np.dot(obs.position, lateral):
                    lateral = -lateral
                
                lateral_weight = np.clip(d_surface / 3.0, 0.3, 0.8)
                rep_dir = (1 - lateral_weight) * away_dir + lateral_weight * lateral
                rep_dir = rep_dir / (np.linalg.norm(rep_dir) + 1e-6)
                F_rep += rep_mag * rep_dir
        
        control = F_att + F_rep - self.k_damp * agent_vel
        control = self._saturate_control(control)
        self.computation_times.append(time.perf_counter() - t0)
        return control

class MPCController(BaseController):
    def __init__(self, config: SimulationConfig, horizon: int = 25):
        super().__init__(config)
        self.horizon = horizon
        self.dt_mpc = 0.1
        self.Q_pos = 1.0
        self.Q_vel = 0.1
        self.R = 0.05
        self.Q_terminal = 3.0
        self.obstacle_weight = 80.0
        self.safe_distance = 3.0
    
    def compute_control(self, agent_pos, agent_vel, desired_pos, ref_vel, obstacles):
        t0 = time.perf_counter()
        best_control = np.zeros(2)
        best_cost = float('inf')
        
        n_radii = 8
        n_angles = 20
        candidates = [np.zeros(2)]
        for r_idx in range(1, n_radii + 1):
            r = (r_idx / n_radii) * self.config.max_acceleration
            for a_idx in range(n_angles):
                angle = (a_idx / n_angles) * 2 * np.pi
                candidates.append(np.array([r * np.cos(angle), r * np.sin(angle)]))
        
        for control in candidates:
            cost = self._evaluate_trajectory(agent_pos, agent_vel, control, 
                                             desired_pos, ref_vel, obstacles)
            if cost < best_cost:
                best_cost = cost
                best_control = control.copy()
        
        self.computation_times.append(time.perf_counter() - t0)
        return best_control
    
    def _evaluate_trajectory(self, pos, vel, control, desired, ref_vel, obstacles):
        cost = 0.0
        p, v = pos.copy(), vel.copy()
        for step in range(self.horizon):
            v = v + control * self.dt_mpc
            v_mag = np.linalg.norm(v)
            if v_mag > self.config.max_velocity:
                v = v / v_mag * self.config.max_velocity
            p = p + v * self.dt_mpc
            t_future = step * self.dt_mpc
            
            cost += self.Q_pos * np.linalg.norm(p - desired) ** 2
            cost += self.Q_vel * np.linalg.norm(v - ref_vel) ** 2
            
            for obs in obstacles:
                obs_pos_future = obs.position + obs.velocity * t_future
                dist = np.linalg.norm(p - obs_pos_future)
                clearance = dist - obs.radius - self.config.vehicle_radius
                if clearance < self.safe_distance:
                    violation = self.safe_distance - clearance
                    cost += self.obstacle_weight * violation ** 2
                if clearance < 0:
                    cost += 2000.0 * (-clearance) ** 2
            cost += self.R * np.linalg.norm(control) ** 2
        
        cost += self.Q_terminal * np.linalg.norm(p - desired) ** 2
        return cost

class CBFQPController(BaseController):
    def __init__(self, config: SimulationConfig):
        super().__init__(config)
        self.alpha = 0.8
        self.nominal_gain = 1.2
        self.damping = 0.6
        self.braking_factor = 0.35
    
    def compute_control(self, agent_pos, agent_vel, desired_pos, ref_vel, obstacles):
        t0 = time.perf_counter()
        pos_error = desired_pos - agent_pos
        u_nom = self.nominal_gain * pos_error - self.damping * agent_vel
        u_nom = self._saturate_control(u_nom)
        
        if not obstacles:
            self.computation_times.append(time.perf_counter() - t0)
            return u_nom
        
        min_h = float('inf')
        critical_obs = None
        for obs in obstacles:
            rel_pos = agent_pos - obs.position
            rel_vel = agent_vel - obs.velocity
            dist = np.linalg.norm(rel_pos)
            R_safe = obs.radius + self.config.vehicle_radius + self.config.safety_margin
            
            if dist > 0.01:
                closing_speed = max(0, -np.dot(rel_vel, rel_pos / dist))
            else:
                closing_speed = np.linalg.norm(rel_vel)
            
            braking_dist = closing_speed ** 2 / (2 * self.config.max_deceleration * self.braking_factor)
            h = dist - R_safe - braking_dist
            if h < min_h:
                min_h = h
                critical_obs = obs
        
        if critical_obs is None or min_h > 8.0:
            self.computation_times.append(time.perf_counter() - t0)
            return u_nom
        
        obs = critical_obs
        rel_pos = agent_pos - obs.position
        rel_vel = agent_vel - obs.velocity
        dist = max(np.linalg.norm(rel_pos), 0.01)
        R_safe = obs.radius + self.config.vehicle_radius + self.config.safety_margin
        
        n = rel_pos / dist
        closing_speed = max(0, -np.dot(rel_vel, rel_pos / dist))
        braking_dist = closing_speed ** 2 / (2 * self.config.max_deceleration * self.braking_factor)
        h = dist - R_safe - braking_dist
        
        Lf_h = np.dot(n, rel_vel)
        if closing_speed > 0.01:
            Lf_h -= closing_speed * np.dot(n, -rel_vel) / (self.config.max_deceleration * self.braking_factor)
        
        Lg_h = n * self.config.dt
        constraint_value = Lf_h + np.dot(Lg_h, u_nom) + self.alpha * h
        
        if constraint_value >= 0:
            self.computation_times.append(time.perf_counter() - t0)
            return u_nom
        
        Lg_norm_sq = np.dot(Lg_h, Lg_h)
        if Lg_norm_sq < 1e-10:
            self.computation_times.append(time.perf_counter() - t0)
            return u_nom
        
        lam = max(0, (-Lf_h - self.alpha * h - np.dot(Lg_h, u_nom)) / Lg_norm_sq)
        u_safe = u_nom + lam * Lg_h
        u_safe = self._saturate_control(u_safe)
        self.computation_times.append(time.perf_counter() - t0)
        return u_safe