"""
Advanced 3D visualization for UAV simulation.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Any, Optional, Tuple
import json


class Visualizer3D:
    """Advanced 3D visualization using both matplotlib and plotly."""
    
    def __init__(self, backend: str = "matplotlib"):
        """
        Initialize 3D visualizer.
        
        Args:
            backend: Visualization backend ("matplotlib" or "plotly")
        """
        self.backend = backend
        self.fig = None
        self.ax = None
        
    def create_interactive_plot(
        self,
        trajectories: List[np.ndarray],
        waypoints: Optional[np.ndarray] = None,
        agent_labels: Optional[List[str]] = None,
        title: str = "Interactive UAV Trajectories",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Create interactive 3D plot using plotly."""
        if self.backend != "plotly":
            print("Plotly backend required for interactive plots")
            return None
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set1
        
        # Add trajectories
        for i, trajectory in enumerate(trajectories):
            if len(trajectory) > 0:
                label = agent_labels[i] if agent_labels else f"Agent {i+1}"
                color = colors[i % len(colors)]
                
                # Add trajectory line
                fig.add_trace(go.Scatter3d(
                    x=trajectory[:, 0],
                    y=trajectory[:, 1],
                    z=trajectory[:, 2],
                    mode='lines+markers',
                    line=dict(color=color, width=4),
                    marker=dict(size=2),
                    name=label,
                    hovertemplate='<b>%{fullData.name}</b><br>' +
                                 'X: %{x:.2f}m<br>' +
                                 'Y: %{y:.2f}m<br>' +
                                 'Z: %{z:.2f}m<extra></extra>'
                ))
                
                # Add start point
                fig.add_trace(go.Scatter3d(
                    x=[trajectory[0, 0]],
                    y=[trajectory[0, 1]],
                    z=[trajectory[0, 2]],
                    mode='markers',
                    marker=dict(color=color, size=10, symbol='circle', line=dict(color='black', width=2)),
                    name=f'{label} Start',
                    showlegend=False
                ))
                
                # Add end point
                fig.add_trace(go.Scatter3d(
                    x=[trajectory[-1, 0]],
                    y=[trajectory[-1, 1]],
                    z=[trajectory[-1, 2]],
                    mode='markers',
                    marker=dict(color=color, size=10, symbol='square', line=dict(color='black', width=2)),
                    name=f'{label} End',
                    showlegend=False
                ))
        
        # Add waypoints
        if waypoints is not None:
            fig.add_trace(go.Scatter3d(
                x=waypoints[:, 0],
                y=waypoints[:, 1],
                z=waypoints[:, 2],
                mode='markers',
                marker=dict(color='red', size=15, symbol='star', line=dict(color='black', width=2)),
                name='Waypoints',
                hovertemplate='<b>Waypoint</b><br>' +
                             'X: %{x:.2f}m<br>' +
                             'Y: %{y:.2f}m<br>' +
                             'Z: %{z:.2f}m<extra></extra>'
            ))
        
        # Update layout
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)',
                aspectmode='cube'
            ),
            width=900,
            height=700,
            showlegend=True
        )
        
        if save_path:
            if save_path.endswith('.html'):
                fig.write_html(save_path)
            else:
                fig.write_image(save_path)
        
        return fig
    
    def create_static_plot(
        self,
        trajectories: List[np.ndarray],
        waypoints: Optional[np.ndarray] = None,
        agent_labels: Optional[List[str]] = None,
        title: str = "UAV Trajectories",
        save_path: Optional[str] = None,
        show_grid: bool = True,
        show_legend: bool = True
    ) -> plt.Figure:
        """Create static 3D plot using matplotlib."""
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))
        
        # Plot trajectories
        for i, (trajectory, color) in enumerate(zip(trajectories, colors)):
            if len(trajectory) > 0:
                label = agent_labels[i] if agent_labels else f"Agent {i+1}"
                
                # Plot trajectory with gradient color
                points = trajectory.reshape(-1, 1, 3)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                
                from matplotlib.collections import LineCollection
                lc = LineCollection(segments, linewidths=2, alpha=0.8)
                lc.set_array(np.linspace(0, 1, len(segments)))
                lc.set_cmap(color)
                ax.add_collection3d(lc)
                
                # Add start and end points
                ax.scatter(trajectory[0, 0], trajectory[0, 1], trajectory[0, 2],
                          color=color, s=100, marker='o', edgecolors='black', linewidth=2, label=label)
                ax.scatter(trajectory[-1, 0], trajectory[-1, 1], trajectory[-1, 2],
                          color=color, s=100, marker='s', edgecolors='black', linewidth=2)
        
        # Add waypoints
        if waypoints is not None:
            ax.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                      color='red', s=200, marker='*', label='Waypoints',
                      edgecolors='black', linewidth=2)
        
        # Formatting
        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        ax.set_zlabel('Z (m)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        if show_grid:
            ax.grid(True, alpha=0.3)
        
        if show_legend and agent_labels and len(agent_labels) <= 5:
            ax.legend(loc='upper right', fontsize=10)
        
        # Set equal aspect ratio
        self._set_equal_aspect_3d(ax, trajectories, waypoints)
        
        # Add viewing angle controls
        ax.view_init(elev=20, azim=45)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def _set_equal_aspect_3d(self, ax, trajectories: List[np.ndarray], waypoints: Optional[np.ndarray] = None):
        """Set equal aspect ratio for 3D plot."""
        all_points = []
        
        for trajectory in trajectories:
            if len(trajectory) > 0:
                all_points.append(trajectory)
        
        if waypoints is not None:
            all_points.append(waypoints)
        
        if not all_points:
            return
        
        all_points = np.concatenate(all_points)
        
        max_range = np.array([
            all_points[:, 0].max() - all_points[:, 0].min(),
            all_points[:, 1].max() - all_points[:, 1].min(),
            all_points[:, 2].max() - all_points[:, 2].min()
        ]).max() / 2.0
        
        mid_x = (all_points[:, 0].max() + all_points[:, 0].min()) * 0.5
        mid_y = (all_points[:, 1].max() + all_points[:, 1].min()) * 0.5
        mid_z = (all_points[:, 2].max() + all_points[:, 2].min()) * 0.5
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    def create_heatmap_3d(
        self,
        positions: np.ndarray,
        values: np.ndarray,
        title: str = "3D Heatmap",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Create 3D heatmap visualization."""
        if self.backend != "plotly":
            print("Plotly backend required for 3D heatmap")
            return None
        
        fig = go.Figure(data=go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                color=values,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Value")
            ),
            text=[f'Value: {v:.3f}' for v in values],
            hovertemplate='<b>X:</b> %{x:.2f}m<br>' +
                         '<b>Y:</b> %{y:.2f}m<br>' +
                         '<b>Z:</b> %{z:.2f}m<br>' +
                         '<b>%{text}</b><extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)'
            ),
            width=800,
            height=600
        )
        
        if save_path:
            if save_path.endswith('.html'):
                fig.write_html(save_path)
            else:
                fig.write_image(save_path)
        
        return fig
    
    def create_animation(
        self,
        trajectories: List[np.ndarray],
        waypoints: Optional[np.ndarray] = None,
        agent_labels: Optional[List[str]] = None,
        title: str = "UAV Trajectory Animation",
        save_path: Optional[str] = None,
        fps: int = 30
    ) -> go.Figure:
        """Create animated 3D visualization."""
        if self.backend != "plotly":
            print("Plotly backend required for animation")
            return None
        
        # Find maximum trajectory length
        max_length = max(len(traj) for traj in trajectories)
        
        # Create figure
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set1
        
        # Add traces for each agent
        for i, trajectory in enumerate(trajectories):
            if len(trajectory) == 0:
                continue
            
            label = agent_labels[i] if agent_labels else f"Agent {i+1}"
            color = colors[i % len(colors)]
            
            # Add trajectory trace
            fig.add_trace(go.Scatter3d(
                x=trajectory[:, 0],
                y=trajectory[:, 1],
                z=trajectory[:, 2],
                mode='lines',
                line=dict(color=color, width=4),
                name=label,
                visible=False
            ))
            
            # Add current position trace
            fig.add_trace(go.Scatter3d(
                x=[trajectory[0, 0]],
                y=[trajectory[0, 1]],
                z=[trajectory[0, 2]],
                mode='markers',
                marker=dict(color=color, size=10, symbol='circle'),
                name=f'{label} Position',
                visible=False
            ))
        
        # Add waypoints
        if waypoints is not None:
            fig.add_trace(go.Scatter3d(
                x=waypoints[:, 0],
                y=waypoints[:, 1],
                z=waypoints[:, 2],
                mode='markers',
                marker=dict(color='red', size=15, symbol='star'),
                name='Waypoints',
                visible=True  # Always visible
            ))
        
        # Create animation frames
        frames = []
        for frame_idx in range(max_length):
            frame_data = []
            
            # Always show waypoints
            if waypoints is not None:
                frame_data.append(go.Scatter3d(
                    x=waypoints[:, 0],
                    y=waypoints[:, 1],
                    z=waypoints[:, 2],
                    mode='markers',
                    marker=dict(color='red', size=15, symbol='star'),
                    name='Waypoints'
                ))
            
            # Add agent positions at this frame
            for i, trajectory in enumerate(trajectories):
                if len(trajectory) == 0:
                    continue
                
                if frame_idx < len(trajectory):
                    # Show trajectory up to current frame
                    frame_data.append(go.Scatter3d(
                        x=trajectory[:frame_idx+1, 0],
                        y=trajectory[:frame_idx+1, 1],
                        z=trajectory[:frame_idx+1, 2],
                        mode='lines',
                        line=dict(color=colors[i % len(colors)], width=4),
                        name=f'Agent {i+1}'
                    ))
                    
                    # Show current position
                    frame_data.append(go.Scatter3d(
                        x=[trajectory[frame_idx, 0]],
                        y=[trajectory[frame_idx, 1]],
                        z=[trajectory[frame_idx, 2]],
                        mode='markers',
                        marker=dict(color=colors[i % len(colors)], size=10, symbol='circle'),
                        name=f'Agent {i+1} Position'
                    ))
            
            frames.append(go.Frame(data=frame_data, name=str(frame_idx)))
        
        # Add frames to figure
        fig.frames = frames
        
        # Add animation controls
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)',
                aspectmode='cube'
            ),
            width=900,
            height=700,
            updatemenus=[{
                'type': 'buttons',
                'showactive': False,
                'buttons': [
                    {
                        'label': 'Play',
                        'method': 'animate',
                        'args': [None, {
                            'frame': {'duration': 1000/fps, 'redraw': True},
                            'fromcurrent': True,
                            'transition': {'duration': 0}
                        }]
                    },
                    {
                        'label': 'Pause',
                        'method': 'animate',
                        'args': [[None], {
                            'frame': {'duration': 0, 'redraw': False},
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }]
                    }
                ]
            }],
            sliders=[{
                'steps': [
                    {
                        'args': [[frame.name], {
                            'frame': {'duration': 0, 'redraw': True},
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }],
                        'label': str(frame_idx),
                        'method': 'animate'
                    }
                    for frame_idx, frame in enumerate(frames)
                ],
                'active': 0,
                'currentvalue': {'prefix': 'Frame: '},
                'len': len(frames),
                'x': 0.1,
                'xanchor': 'left',
                'y': 0,
                'yanchor': 'top'
            }]
        )
        
        if save_path:
            if save_path.endswith('.html'):
                fig.write_html(save_path)
            else:
                fig.write_image(save_path)
        
        return fig
    
    def create_comparison_view(
        self,
        experiment_data: Dict[str, Dict[str, Any]],
        title: str = "Experiment Comparison",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Create comparison view for multiple experiments."""
        if self.backend != "plotly":
            print("Plotly backend required for comparison view")
            return None
        
        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{'type': 'scatter3d'}, {'type': 'scatter'}],
                   [{'type': 'bar'}, {'type': 'table'}]],
            subplot_titles=['3D Trajectories', 'Performance Over Time', 'Success Rates', 'Summary'],
            horizontal_spacing=0.05,
            vertical_spacing=0.1
        )
        
        colors = px.colors.qualitative.Set1
        
        # Add 3D trajectories
        for i, (exp_name, exp_data) in enumerate(experiment_data.items()):
            if 'trajectories' in exp_data:
                trajectories = exp_data['trajectories']
                for j, trajectory in enumerate(trajectories):
                    if len(trajectory) > 0:
                        fig.add_trace(
                            go.Scatter3d(
                                x=trajectory[:, 0],
                                y=trajectory[:, 1],
                                z=trajectory[:, 2],
                                mode='lines',
                                line=dict(color=colors[i % len(colors)], width=2),
                                name=f'{exp_name} Agent {j+1}',
                                showlegend=False
                            ),
                            row=1, col=1
                        )
        
        # Add performance plots
        for i, (exp_name, exp_data) in enumerate(experiment_data.items()):
            if 'rewards' in exp_data:
                episodes = list(range(len(exp_data['rewards'])))
                fig.add_trace(
                    go.Scatter(
                        x=episodes,
                        y=exp_data['rewards'],
                        mode='lines',
                        line=dict(color=colors[i % len(colors)], width=2),
                        name=exp_name
                    ),
                    row=1, col=2
                )
        
        # Add success rates
        exp_names = list(experiment_data.keys())
        success_rates = []
        for exp_data in experiment_data.values():
            rewards = exp_data.get('rewards', [])
            success_rate = sum(1 for r in rewards if r > 0) / len(rewards) if rewards else 0
            success_rates.append(success_rate)
        
        fig.add_trace(
            go.Bar(x=exp_names, y=success_rates, name='Success Rate'),
            row=2, col=1
        )
        
        # Add summary table
        table_data = [['Experiment', 'Episodes', 'Avg Reward', 'Success Rate']]
        for exp_name, exp_data in experiment_data.items():
            rewards = exp_data.get('rewards', [])
            avg_reward = np.mean(rewards) if rewards else 0
            success_rate = sum(1 for r in rewards if r > 0) / len(rewards) if rewards else 0
            table_data.append([exp_name, len(rewards), f'{avg_reward:.3f}', f'{success_rate:.3f}'])
        
        fig.add_trace(
            go.Table(
                header=dict(values=table_data[0], fill_color='lightblue'),
                cells=dict(values=list(zip(*table_data[1:])), fill_color='white')
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title=title,
            height=800,
            showlegend=True
        )
        
        # Update 3D scene
        fig.update_layout(scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)'
        ))
        
        # Update 2D plots
        fig.update_xaxes(title_text="Episode", row=1, col=2)
        fig.update_yaxes(title_text="Reward", row=1, col=2)
        fig.update_yaxes(title_text="Success Rate", row=2, col=1)
        
        if save_path:
            if save_path.endswith('.html'):
                fig.write_html(save_path)
            else:
                fig.write_image(save_path)
        
        return fig
