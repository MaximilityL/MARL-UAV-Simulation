"""
Mathematical utilities for UAV simulation.
"""

import numpy as np
import math
from typing import Tuple, List, Optional, Dict


def distance_3d(point1: np.ndarray, point2: np.ndarray) -> float:
    """Calculate 3D Euclidean distance between two points."""
    return np.linalg.norm(point1 - point2)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Normalize a vector to unit length."""
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Calculate angle between two vectors in radians."""
    v1_norm = normalize_vector(v1)
    v2_norm = normalize_vector(v2)
    
    cos_angle = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
    return np.arccos(cos_angle)


def rotation_matrix_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Create rotation matrix from Euler angles."""
    # Roll (x-axis)
    R_x = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    
    # Pitch (y-axis)
    R_y = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    
    # Yaw (z-axis)
    R_z = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    
    # Combined rotation matrix
    return R_z @ R_y @ R_x


def quaternion_to_euler(q: np.ndarray) -> Tuple[float, float, float]:
    """Convert quaternion to Euler angles (roll, pitch, yaw)."""
    # Normalize quaternion
    q = normalize_vector(q)
    
    # Extract components
    w, x, y, z = q[0], q[1], q[2], q[3]
    
    # Compute Euler angles
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x**2 + y**2))
    pitch = np.arcsin(2 * (w * y - z * x))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2))
    
    return roll, pitch, yaw


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert Euler angles to quaternion."""
    # Half angles
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    
    # Quaternion components
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    
    return np.array([w, x, y, z])


def smooth_path(path: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Apply moving average smoothing to a path."""
    if len(path) < window_size:
        return path
    
    smoothed = np.zeros_like(path)
    half_window = window_size // 2
    
    for i in range(len(path)):
        start_idx = max(0, i - half_window)
        end_idx = min(len(path), i + half_window + 1)
        smoothed[i] = np.mean(path[start_idx:end_idx], axis=0)
    
    return smoothed


def interpolate_path(path: np.ndarray, num_points: int) -> np.ndarray:
    """Interpolate path to have specified number of points."""
    if len(path) < 2:
        return path
    
    # Parameterize path by arc length
    distances = np.zeros(len(path))
    for i in range(1, len(path)):
        distances[i] = distances[i-1] + distance_3d(path[i], path[i-1])
    
    # Create new parameter values
    new_distances = np.linspace(0, distances[-1], num_points)
    
    # Interpolate each dimension
    interpolated = np.zeros((num_points, 3))
    for dim in range(3):
        interpolated[:, dim] = np.interp(new_distances, distances, path[:, dim])
    
    return interpolated


def compute_path_length(path: np.ndarray) -> float:
    """Compute total length of a path."""
    if len(path) < 2:
        return 0.0
    
    total_length = 0.0
    for i in range(1, len(path)):
        total_length += distance_3d(path[i], path[i-1])
    
    return total_length


def compute_path_smoothness(path: np.ndarray) -> float:
    """Compute path smoothness (lower is smoother)."""
    if len(path) < 3:
        return 0.0
    
    # Compute angle changes between consecutive segments
    angles = []
    for i in range(1, len(path) - 1):
        v1 = path[i] - path[i-1]
        v2 = path[i+1] - path[i]
        
        if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
            angle = angle_between_vectors(v1, v2)
            angles.append(angle)
    
    # Smoothness is average angle change (lower is smoother)
    return np.mean(angles) if angles else 0.0


def generate_waypoints_circle(
    center: np.ndarray,
    radius: float,
    num_waypoints: int,
    height: float = 1.0
) -> np.ndarray:
    """Generate waypoints in a circular pattern."""
    waypoints = []
    
    for i in range(num_waypoints):
        angle = 2 * np.pi * i / num_waypoints
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        z = center[2] + height
        
        waypoints.append([x, y, z])
    
    return np.array(waypoints)


def generate_waypoints_grid(
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    grid_size: Tuple[int, int, int],
    height: float = 1.0
) -> np.ndarray:
    """Generate waypoints in a 3D grid pattern."""
    x_bounds, y_bounds, z_bounds = bounds
    nx, ny, nz = grid_size
    
    waypoints = []
    
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x = np.linspace(x_bounds[0], x_bounds[1], nx)[i]
                y = np.linspace(y_bounds[0], y_bounds[1], ny)[j]
                z = np.linspace(z_bounds[0], z_bounds[1], nz)[k] if nz > 1 else height
                
                waypoints.append([x, y, z])
    
    return np.array(waypoints)


def generate_waypoints_random(
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    num_waypoints: int,
    min_distance: float = 0.5,
    max_attempts: int = 100
) -> np.ndarray:
    """Generate random waypoints with minimum distance constraint."""
    x_bounds, y_bounds, z_bounds = bounds
    waypoints = []
    
    for _ in range(num_waypoints):
        for attempt in range(max_attempts):
            # Generate random waypoint
            waypoint = np.array([
                np.random.uniform(x_bounds[0], x_bounds[1]),
                np.random.uniform(y_bounds[0], y_bounds[1]),
                np.random.uniform(z_bounds[0], z_bounds[1])
            ])
            
            # Check minimum distance constraint
            if len(waypoints) == 0:
                waypoints.append(waypoint)
                break
            
            distances = [distance_3d(waypoint, wp) for wp in waypoints]
            if min(distances) >= min_distance:
                waypoints.append(waypoint)
                break
        
        # If couldn't find valid position, just add anyway
        if len(waypoints) < _ + 1:
            waypoints.append(waypoint)
    
    return np.array(waypoints)


def compute_collision_probability(
    positions: np.ndarray,
    collision_distance: float,
    time_horizon: float = 1.0,
    velocities: Optional[np.ndarray] = None
) -> float:
    """Compute collision probability between agents."""
    num_agents = len(positions)
    collision_count = 0
    total_pairs = num_agents * (num_agents - 1) // 2
    
    if total_pairs == 0:
        return 0.0
    
    for i in range(num_agents):
        for j in range(i + 1, num_agents):
            distance = distance_3d(positions[i], positions[j])
            
            if velocities is not None:
                # Predict future positions
                future_i = positions[i] + velocities[i] * time_horizon
                future_j = positions[j] + velocities[j] * time_horizon
                future_distance = distance_3d(future_i, future_j)
                
                # Check current or future collision
                if distance < collision_distance or future_distance < collision_distance:
                    collision_count += 1
            else:
                if distance < collision_distance:
                    collision_count += 1
    
    return collision_count / total_pairs


def compute_formation_metrics(
    positions: np.ndarray,
    target_formation: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Compute formation quality metrics."""
    if len(positions) < 2:
        return {"cohesion": 0.0, "separation": 0.0, "alignment": 0.0}
    
    # Compute centroid
    centroid = np.mean(positions, axis=0)
    
    # Cohesion: average distance to centroid
    distances_to_centroid = [distance_3d(pos, centroid) for pos in positions]
    cohesion = np.mean(distances_to_centroid)
    
    # Separation: average distance between agents
    separation_distances = []
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            separation_distances.append(distance_3d(positions[i], positions[j]))
    separation = np.mean(separation_distances) if separation_distances else 0.0
    
    # Alignment: variance in distances (lower is more aligned)
    alignment = np.var(separation_distances) if separation_distances else 0.0
    
    metrics = {
        "cohesion": cohesion,
        "separation": separation,
        "alignment": alignment
    }
    
    # Add formation error if target formation specified
    if target_formation is not None and len(target_formation) == len(positions):
        formation_error = np.mean([distance_3d(positions[i], target_formation[i]) 
                                 for i in range(len(positions))])
        metrics["formation_error"] = formation_error
    
    return metrics


def clip_to_bounds(value: float, bounds: Tuple[float, float]) -> float:
    """Clip value to specified bounds."""
    return max(bounds[0], min(bounds[1], value))


def smooth_signal(signal: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Apply exponential moving average smoothing."""
    if len(signal) == 0:
        return signal
    
    smoothed = np.zeros_like(signal)
    smoothed[0] = signal[0]
    
    for i in range(1, len(signal)):
        smoothed[i] = alpha * signal[i] + (1 - alpha) * smoothed[i-1]
    
    return smoothed
