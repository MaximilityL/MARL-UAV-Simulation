"""
Curriculum learning for progressive difficulty scaling.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
import logging


@dataclass
class CurriculumStage:
    """Single stage in curriculum learning."""
    name: str
    duration: int  # Number of episodes
    config_updates: Dict[str, Any]  # Environment/agent config changes
    completion_criteria: Optional[Dict[str, Any]] = None
    next_stage: Optional[str] = None


class Curriculum:
    """Curriculum learning manager for progressive training."""
    
    def __init__(
        self,
        stages: List[CurriculumStage],
        auto_advance: bool = True,
        fallback_on_failure: bool = True
    ):
        """
        Initialize curriculum.
        
        Args:
            stages: List of curriculum stages
            auto_advance: Automatically advance to next stage
            fallback_on_failure: Fall back to previous stage on failure
        """
        self.stages = stages
        self.auto_advance = auto_advance
        self.fallback_on_failure = fallback_on_failure
        
        # State tracking
        self.current_stage_idx = 0
        self.episodes_in_stage = 0
        self.stage_history: List[Dict[str, Any]] = []
        self.logger = logging.getLogger(__name__)
        
        # Performance tracking
        self.recent_rewards: List[float] = []
        self.recent_success_rates: List[float] = []
        self.window_size = 20
    
    def get_current_stage(self) -> Optional[CurriculumStage]:
        """Get current curriculum stage."""
        if 0 <= self.current_stage_idx < len(self.stages):
            return self.stages[self.current_stage_idx]
        return None
    
    def update_progress(
        self,
        episode_reward: float,
        episode_info: Dict[str, Any],
        episode: int
    ) -> Dict[str, Any]:
        """Update curriculum progress based on episode results."""
        current_stage = self.get_current_stage()
        if not current_stage:
            return {}
        
        self.episodes_in_stage += 1
        
        # Track performance
        self.recent_rewards.append(episode_reward)
        if len(self.recent_rewards) > self.window_size:
            self.recent_rewards.pop(0)
        
        success_rate = float(episode_info.get("success", False))
        self.recent_success_rates.append(success_rate)
        if len(self.recent_success_rates) > self.window_size:
            self.recent_success_rates.pop(0)
        
        # Check stage completion
        stage_complete = self._check_stage_completion(current_stage, episode_info)
        
        # Handle stage transitions
        updates = {}
        if stage_complete and self.auto_advance:
            updates = self._advance_stage()
        elif self._should_fallback(current_stage, episode_info):
            updates = self._fallback_stage()
        
        # Log progress
        if self.episodes_in_stage % 10 == 0:
            avg_reward = np.mean(self.recent_rewards) if self.recent_rewards else 0
            avg_success = np.mean(self.recent_success_rates) if self.recent_success_rates else 0
            self.logger.info(
                f"Stage '{current_stage.name}' - Episode {self.episodes_in_stage}: "
                f"Avg reward = {avg_reward:.3f}, Success rate = {avg_success:.3f}"
            )
        
        return updates
    
    def _check_stage_completion(self, stage: CurriculumStage, episode_info: Dict) -> bool:
        """Check if current stage is completed."""
        # Duration-based completion
        if self.episodes_in_stage >= stage.duration:
            return True
        
        # Performance-based completion
        if stage.completion_criteria:
            return self._evaluate_completion_criteria(stage.completion_criteria, episode_info)
        
        return False
    
    def _evaluate_completion_criteria(self, criteria: Dict[str, Any], episode_info: Dict) -> bool:
        """Evaluate stage completion criteria."""
        for metric, threshold in criteria.items():
            if metric == "avg_reward":
                avg_reward = np.mean(self.recent_rewards) if self.recent_rewards else 0
                if avg_reward < threshold:
                    return False
            elif metric == "success_rate":
                avg_success = np.mean(self.recent_success_rates) if self.recent_success_rates else 0
                if avg_success < threshold:
                    return False
            elif metric == "min_reward":
                if not self.recent_rewards or min(self.recent_rewards) < threshold:
                    return False
            else:
                # Check episode info directly
                value = episode_info.get(metric, 0)
                if value < threshold:
                    return False
        
        return True
    
    def _should_fallback(self, stage: CurriculumStage, episode_info: Dict) -> bool:
        """Check if should fallback to previous stage."""
        if not self.fallback_on_failure or self.current_stage_idx == 0:
            return False
        
        # Check for severe performance degradation
        if len(self.recent_rewards) >= self.window_size:
            avg_reward = np.mean(self.recent_rewards)
            if avg_reward < -10:  # Severe failure threshold
                return True
        
        return False
    
    def _advance_stage(self) -> Dict[str, Any]:
        """Advance to next curriculum stage."""
        if self.current_stage_idx >= len(self.stages) - 1:
            self.logger.info("Curriculum completed!")
            return {}
        
        # Save current stage history
        current_stage = self.stages[self.current_stage_idx]
        self.stage_history.append({
            "stage_name": current_stage.name,
            "episodes": self.episodes_in_stage,
            "avg_reward": np.mean(self.recent_rewards) if self.recent_rewards else 0,
            "success_rate": np.mean(self.recent_success_rates) if self.recent_success_rates else 0
        })
        
        # Move to next stage
        self.current_stage_idx += 1
        self.episodes_in_stage = 0
        self.recent_rewards.clear()
        self.recent_success_rates.clear()
        
        next_stage = self.stages[self.current_stage_idx]
        self.logger.info(f"Advanced to stage: {next_stage.name}")
        
        return next_stage.config_updates
    
    def _fallback_stage(self) -> Dict[str, Any]:
        """Fallback to previous curriculum stage."""
        if self.current_stage_idx == 0:
            return {}
        
        # Move to previous stage
        self.current_stage_idx -= 1
        self.episodes_in_stage = 0
        self.recent_rewards.clear()
        self.recent_success_rates.clear()
        
        prev_stage = self.stages[self.current_stage_idx]
        self.logger.warning(f"Fallback to stage: {prev_stage.name}")
        
        return prev_stage.config_updates
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """Get curriculum progress summary."""
        current_stage = self.get_current_stage()
        
        return {
            "current_stage": current_stage.name if current_stage else None,
            "stage_index": self.current_stage_idx,
            "episodes_in_stage": self.episodes_in_stage,
            "total_stages": len(self.stages),
            "completed_stages": len(self.stage_history),
            "stage_history": self.stage_history,
            "recent_avg_reward": np.mean(self.recent_rewards) if self.recent_rewards else 0,
            "recent_success_rate": np.mean(self.recent_success_rates) if self.recent_success_rates else 0
        }


class WaypointCurriculum:
    """Pre-defined curriculum for waypoint navigation tasks."""
    
    @staticmethod
    def create_basic_curriculum() -> Curriculum:
        """Create basic waypoint navigation curriculum."""
        stages = [
            CurriculumStage(
                name="Single Waypoint",
                duration=100,
                config_updates={
                    "num_waypoints": 1,
                    "collision_distance": 0.5,
                    "waypoint_radius": 1.0
                },
                completion_criteria={"success_rate": 0.8}
            ),
            CurriculumStage(
                name="Multiple Waypoints",
                duration=200,
                config_updates={
                    "num_waypoints": 3,
                    "collision_distance": 0.4,
                    "waypoint_radius": 0.8
                },
                completion_criteria={"success_rate": 0.7}
            ),
            CurriculumStage(
                name="Complex Navigation",
                duration=300,
                config_updates={
                    "num_waypoints": 5,
                    "collision_distance": 0.3,
                    "waypoint_radius": 0.5
                },
                completion_criteria={"success_rate": 0.6}
            ),
            CurriculumStage(
                name="Expert Level",
                duration=500,
                config_updates={
                    "num_waypoints": 8,
                    "collision_distance": 0.2,
                    "waypoint_radius": 0.3
                }
            )
        ]
        
        return Curriculum(stages)
    
    @staticmethod
    def create_multi_agent_curriculum() -> Curriculum:
        """Create curriculum focusing on multi-agent coordination."""
        stages = [
            CurriculumStage(
                name="Single Agent",
                duration=50,
                config_updates={
                    "num_agents": 1,
                    "num_waypoints": 2,
                    "collision_distance": 0.5
                }
            ),
            CurriculumStage(
                name="Two Agents",
                duration=100,
                config_updates={
                    "num_agents": 2,
                    "num_waypoints": 3,
                    "collision_distance": 0.4
                },
                completion_criteria={"success_rate": 0.6}
            ),
            CurriculumStage(
                name="Three Agents",
                duration=200,
                config_updates={
                    "num_agents": 3,
                    "num_waypoints": 4,
                    "collision_distance": 0.3
                },
                completion_criteria={"success_rate": 0.5}
            ),
            CurriculumStage(
                name="Multi-Agent Expert",
                duration=300,
                config_updates={
                    "num_agents": 5,
                    "num_waypoints": 6,
                    "collision_distance": 0.25
                }
            )
        ]
        
        return Curriculum(stages)
