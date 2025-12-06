"""
Synthetic Student Simulator
Simulates 4 different student learning profiles:
1. Slow Learner - Improves gradually
2. Fast Learner - Quickly adapts
3. Forgetful - Loses past learning
4. Resistant/Low Engagement - Hard to teach
"""

import numpy as np
from enum import Enum
from typing import Tuple, Dict


class StudentType(Enum):
    SLOW_LEARNER = "slow_learner"
    FAST_LEARNER = "fast_learner"
    FORGETFUL = "forgetful"
    RESISTANT = "resistant"


class StudentSimulator:
    """Simulates student responses based on learning profile and mastery level."""
    
    def __init__(self, student_type: StudentType, seed: int = None):
        """
        Initialize student simulator.
        
        Args:
            student_type: Type of student profile
            seed: Random seed for reproducibility
        """
        self.student_type = student_type
        self.mastery = 0.0  # Current mastery level [0, 1]
        self.engagement = 0.5  # Current engagement level [0, 1]
        self.step_count = 0
        
        if seed is not None:
            np.random.seed(seed)
        
        # Type-specific parameters
        self._init_type_parameters()
    
    def _init_type_parameters(self):
        """Initialize parameters based on student type."""
        if self.student_type == StudentType.SLOW_LEARNER:
            self.learning_rate = 0.05
            self.retention_rate = 0.95
            self.engagement_decay = 0.98
            self.base_engagement = 0.6
            
        elif self.student_type == StudentType.FAST_LEARNER:
            self.learning_rate = 0.15
            self.retention_rate = 0.98
            self.engagement_decay = 0.99
            self.base_engagement = 0.8
            
        elif self.student_type == StudentType.FORGETFUL:
            self.learning_rate = 0.1
            self.retention_rate = 0.7  # Low retention
            self.engagement_decay = 0.95
            self.base_engagement = 0.5
            
        elif self.student_type == StudentType.RESISTANT:
            self.learning_rate = 0.02
            self.retention_rate = 0.9
            self.engagement_decay = 0.92
            self.base_engagement = 0.3
    
    def reset(self):
        """Reset student to initial state."""
        self.mastery = 0.0
        self.engagement = self.base_engagement
        self.step_count = 0
        return self.get_state()
    
    def get_state(self) -> Dict:
        """Get current student state."""
        return {
            'mastery': self.mastery,
            'engagement': self.engagement,
            'step_count': self.step_count
        }
    
    def respond(self, action: int, action_effectiveness: float = 1.0) -> Tuple[bool, float, Dict]:
        """
        Simulate student response to a tutoring action.
        
        Args:
            action: Action taken by tutor (0-4)
            action_effectiveness: How effective the action is (0-1)
            
        Returns:
            Tuple of (correct: bool, reward: float, updated_state: dict)
        """
        self.step_count += 1
        
        # Calculate learning gain based on action and student type
        learning_gain = self._calculate_learning_gain(action, action_effectiveness)
        
        # Update mastery (with retention)
        old_mastery = self.mastery
        self.mastery = self.mastery * self.retention_rate + learning_gain
        self.mastery = np.clip(self.mastery, 0.0, 1.0)
        
        # Update engagement
        self._update_engagement(action, learning_gain)
        
        # Determine if response is correct (stochastic based on mastery)
        # Add some noise for realism
        correctness_prob = self.mastery + np.random.normal(0, 0.1)
        correctness_prob = np.clip(correctness_prob, 0.1, 0.95)
        is_correct = np.random.random() < correctness_prob
        
        # Calculate reward
        reward = self._calculate_reward(is_correct, learning_gain, old_mastery)
        
        return is_correct, reward, self.get_state()
    
    def _calculate_learning_gain(self, action: int, action_effectiveness: float) -> float:
        """
        Calculate learning gain based on action type.
        
        Actions:
        0: Teach concept
        1: Give practice problem
        2: Give hint
        3: Give advanced question
        4: Skip/reinforce
        """
        base_gains = {
            0: 0.15,  # Teaching concept
            1: 0.20,  # Practice problem
            2: 0.10,  # Hint
            3: 0.25,  # Advanced question (if ready)
            4: 0.05   # Skip/reinforce
        }
        
        base_gain = base_gains.get(action, 0.1)
        
        # Adjust based on student type
        gain = base_gain * self.learning_rate * 10  # Scale up
        
        # Adjust based on current mastery (diminishing returns)
        if action == 3:  # Advanced question
            # Only effective if mastery is high enough
            if self.mastery < 0.5:
                gain *= 0.3
        elif action == 0:  # Teaching concept
            # More effective when mastery is low
            if self.mastery > 0.7:
                gain *= 0.5
        
        # Apply engagement modifier
        gain *= (0.5 + self.engagement)
        
        # Apply action effectiveness
        gain *= action_effectiveness
        
        return np.clip(gain, 0.0, 0.3)
    
    def _update_engagement(self, action: int, learning_gain: float):
        """Update engagement based on action and learning progress."""
        # Engagement increases with successful learning
        engagement_boost = learning_gain * 0.5
        
        # Different actions affect engagement differently
        action_engagement_effects = {
            0: 0.05,   # Teaching can be boring
            1: 0.10,   # Practice is engaging
            2: 0.15,   # Hints are helpful
            3: 0.20,   # Challenges are exciting (if appropriate)
            4: -0.05   # Skipping can reduce engagement
        }
        
        engagement_change = action_engagement_effects.get(action, 0.0) + engagement_boost
        
        # Apply decay
        self.engagement = self.engagement * self.engagement_decay + engagement_change
        self.engagement = np.clip(self.engagement, 0.0, 1.0)
    
    def _calculate_reward(self, is_correct: bool, learning_gain: float, old_mastery: float) -> float:
        """Calculate reward signal."""
        # Base reward for correctness
        reward = 1.0 if is_correct else -0.5
        
        # Bonus for improvement
        improvement = self.mastery - old_mastery
        reward += improvement * 2.0
        
        # Small shaping reward for engagement
        reward += self.engagement * 0.1
        
        # Type-specific adjustments
        if self.student_type == StudentType.RESISTANT:
            # Lower rewards overall
            reward *= 0.7
        elif self.student_type == StudentType.FAST_LEARNER:
            # Higher rewards for fast progress
            if improvement > 0.1:
                reward *= 1.2
        
        return reward

