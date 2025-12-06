"""
Tutoring Environment
Gym-style environment that wraps the student simulator.
"""

import numpy as np
from typing import Tuple, Dict, Any
from envs.student_simulator import StudentSimulator, StudentType


class TutoringEnv:
    """
    Tutoring environment for personalized learning.
    
    State features:
    - Mastery level [0, 1]
    - Engagement [0, 1]
    - Learning profile estimate [4-dim one-hot]
    - Last action [5-dim one-hot]
    
    Actions:
    0: Teach concept
    1: Give practice problem
    2: Give hint
    3: Give advanced question
    4: Skip/reinforce
    """
    
    def __init__(self, student_type: StudentType = None, seed: int = None):
        """
        Initialize tutoring environment.
        
        Args:
            student_type: Type of student (if None, randomly selected)
            seed: Random seed
        """
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
        
        # Select student type
        if student_type is None:
            student_type = np.random.choice(list(StudentType))
        
        self.student_type = student_type
        self.student = StudentSimulator(student_type, seed=seed)
        
        # Environment parameters
        self.n_actions = 5
        self.max_steps = 50
        self.current_step = 0
        self.last_action = None
        
        # Learning profile estimate (initially uniform)
        self.profile_estimate = np.ones(4) / 4.0
        
    def reset(self) -> np.ndarray:
        """Reset environment to initial state."""
        self.student.reset()
        self.current_step = 0
        self.last_action = None
        self.profile_estimate = np.ones(4) / 4.0
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """
        Get current state as feature vector.
        
        Returns:
            State vector: [mastery, engagement, profile_estimate (4), last_action (5)]
            Total: 11 dimensions
        """
        student_state = self.student.get_state()
        
        # One-hot encoding for student type
        type_idx = list(StudentType).index(self.student_type)
        profile_onehot = np.zeros(4)
        profile_onehot[type_idx] = 1.0
        
        # Blend with estimate (for partial observability)
        profile = 0.7 * profile_onehot + 0.3 * self.profile_estimate
        
        # One-hot encoding for last action
        action_onehot = np.zeros(5)
        if self.last_action is not None:
            action_onehot[self.last_action] = 1.0
        
        # Concatenate all features
        state = np.concatenate([
            [student_state['mastery']],
            [student_state['engagement']],
            profile,
            action_onehot
        ])
        
        return state.astype(np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to take (0-4)
            
        Returns:
            Tuple of (next_state, reward, done, info)
        """
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"Invalid action: {action}. Must be in [0, {self.n_actions-1}]")
        
        # Execute action on student
        is_correct, reward, student_state = self.student.respond(action)
        
        # Update last action
        self.last_action = action
        
        # Update learning profile estimate (simple Bayesian update)
        self._update_profile_estimate(action, is_correct, reward)
        
        # Get next state
        next_state = self._get_state()
        
        # Check if done
        self.current_step += 1
        done = (self.current_step >= self.max_steps) or (student_state['mastery'] >= 0.95)
        
        # Info dictionary
        info = {
            'correct': is_correct,
            'mastery': student_state['mastery'],
            'engagement': student_state['engagement'],
            'student_type': self.student_type.value,
            'step': self.current_step
        }
        
        return next_state, reward, done, info
    
    def _update_profile_estimate(self, action: int, is_correct: bool, reward: float):
        """
        Update learning profile estimate based on observed behavior.
        Simple heuristic-based update.
        """
        # Learning rate for profile update
        lr = 0.1
        
        # Create likelihood based on response pattern
        likelihood = np.ones(4) * 0.25
        
        # Fast learner: high rewards, quick improvement
        if reward > 1.0:
            likelihood[1] += 0.3  # Fast learner
        
        # Slow learner: gradual improvement
        if 0.3 < reward < 0.8:
            likelihood[0] += 0.2  # Slow learner
        
        # Forgetful: fluctuating performance
        if self.current_step > 5 and reward < 0.5:
            likelihood[2] += 0.2  # Forgetful
        
        # Resistant: consistently low rewards
        if reward < 0.3:
            likelihood[3] += 0.2  # Resistant
        
        # Normalize likelihood
        likelihood = likelihood / likelihood.sum()
        
        # Bayesian update
        self.profile_estimate = (1 - lr) * self.profile_estimate + lr * likelihood
        self.profile_estimate = self.profile_estimate / self.profile_estimate.sum()
    
    def render(self, mode: str = 'human'):
        """Render environment state (for debugging)."""
        state = self._get_state()
        student_state = self.student.get_state()
        
        print(f"\n=== Step {self.current_step} ===")
        print(f"Student Type: {self.student_type.value}")
        print(f"Mastery: {student_state['mastery']:.3f}")
        print(f"Engagement: {student_state['engagement']:.3f}")
        print(f"Last Action: {self.last_action}")
        print(f"Profile Estimate: {self.profile_estimate}")
        print("=" * 30)
