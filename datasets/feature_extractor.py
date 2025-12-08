"""
Feature extraction from real tutoring data.
"""

import numpy as np
from typing import List, Tuple
from .data_structures import StudentTrajectory, Interaction


class FeatureExtractor:
    """Extract state features from student trajectories."""
    
    def __init__(self):
        """Initialize feature extractor."""
        self.mastery_decay = 0.9  # EMA decay for mastery
        self.response_time_percentiles = None
    
    def fit(self, trajectories: List[StudentTrajectory]):
        """
        Fit extractor on training data (compute normalization stats).
        
        Args:
            trajectories: List of student trajectories
        """
        # Compute response time percentiles for normalization
        all_times = []
        for traj in trajectories:
            for interaction in traj.interactions:
                if interaction.response_time_ms > 0:
                    all_times.append(interaction.response_time_ms)
        
        if all_times:
            self.response_time_percentiles = {
                'p10': np.percentile(all_times, 10),
                'p90': np.percentile(all_times, 90)
            }
        else:
            self.response_time_percentiles = {'p10': 1000, 'p90': 30000}
        
        print(f"Response time percentiles: {self.response_time_percentiles}")
    
    def extract_trajectory_features(self, trajectory: StudentTrajectory) -> Tuple[List[np.ndarray], List[int], List[float]]:
        """
        Extract features for entire trajectory.
        
        Returns:
            Tuple of (states, actions, rewards)
        """
        states = []
        actions = []
        rewards = []
        
        # Initialize tracking variables
        mastery = 0.5
        engagement = 0.5
        profile_estimate = np.ones(4) / 4.0  # Uniform prior
        last_action = np.zeros(5)  # No previous action
        
        for i, interaction in enumerate(trajectory.interactions):
            # Build current state
            state = self._build_state(mastery, engagement, profile_estimate, last_action)
            states.append(state)
            
            # Get action
            action = interaction.action_type.value
            actions.append(action)
            
            # Update mastery (EMA based on correctness)
            old_mastery = mastery
            if interaction.correctness:
                mastery = self.mastery_decay * mastery + (1 - self.mastery_decay) * 1.0
            else:
                mastery = self.mastery_decay * mastery + (1 - self.mastery_decay) * 0.0
            mastery = np.clip(mastery, 0.0, 1.0)
            
            # Update engagement
            engagement = self._compute_engagement(interaction, trajectory.interactions[:i+1])
            
            # Compute reward
            reward = self._compute_reward(interaction.correctness, mastery - old_mastery, engagement)
            rewards.append(reward)
            
            # Update last action
            last_action = np.zeros(5)
            last_action[action] = 1.0
        
        return states, actions, rewards
    
    def _build_state(self, mastery: float, engagement: float, 
                     profile: np.ndarray, last_action: np.ndarray) -> np.ndarray:
        """
        Build 11-dimensional state vector.
        
        State: [mastery, engagement, profile (4-dim), last_action (5-dim)]
        """
        state = np.concatenate([
            [mastery],
            [engagement],
            profile,
            last_action
        ])
        return state.astype(np.float32)
    
    def _compute_engagement(self, interaction: Interaction, history: List[Interaction]) -> float:
        """
        Compute engagement from behavioral signals.
        
        Factors:
        - Response time (normalized)
        - Hint usage rate
        """
        # Normalize response time
        if self.response_time_percentiles:
            p10 = self.response_time_percentiles['p10']
            p90 = self.response_time_percentiles['p90']
            norm_time = (interaction.response_time_ms - p10) / (p90 - p10)
            norm_time = np.clip(norm_time, 0.0, 1.0)
        else:
            norm_time = 0.5
        
        # Compute hint rate from recent history
        recent_history = history[-10:] if len(history) > 10 else history
        hint_rate = sum(1 for i in recent_history if i.hint_count > 0) / max(len(recent_history), 1)
        
        # Engagement formula: fast response + low hints = high engagement
        engagement = 0.7 * (1 - norm_time) + 0.3 * (1 - hint_rate)
        engagement = np.clip(engagement, 0.0, 1.0)
        
        return engagement
    
    def _compute_reward(self, correctness: bool, mastery_gain: float, engagement: float) -> float:
        """
        Compute reward signal matching simulator.
        
        Formula:
        - Base: +1.0 if correct, -0.5 if incorrect
        - Improvement bonus: +2.0 * mastery_gain
        - Engagement bonus: +0.1 * engagement
        """
        base_reward = 1.0 if correctness else -0.5
        improvement_bonus = 2.0 * mastery_gain
        engagement_bonus = 0.1 * engagement
        
        return base_reward + improvement_bonus + engagement_bonus
