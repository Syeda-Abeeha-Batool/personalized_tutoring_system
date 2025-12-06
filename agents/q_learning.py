"""
Baseline Q-Learning Agent
Standard Q-table implementation with epsilon-greedy exploration.
"""

import numpy as np
from typing import Tuple, Dict
import pickle
import os


class QLearningAgent:
    """
    Baseline Q-learning agent with tabular Q-function.
    
    Q[s,a] ← Q[s,a] + α * (r + γ * max(Q[s', :]) - Q[s,a])
    """
    
    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 0.1,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01,
        seed: int = None
    ):
        """
        Initialize Q-learning agent.
        
        Args:
            state_dim: Dimension of state space
            n_actions: Number of actions
            learning_rate: Learning rate α
            discount_factor: Discount factor γ
            epsilon: Initial exploration rate
            epsilon_decay: Epsilon decay per episode
            epsilon_min: Minimum epsilon value
            seed: Random seed
        """
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        if seed is not None:
            np.random.seed(seed)
        
        # Discretize state space for tabular Q-learning
        # We'll use state binning for continuous states
        self.bins_per_dim = 10
        self.state_bins = self._create_state_bins()
        
        # Q-table: dictionary mapping (state_tuple) -> Q-values array
        self.q_table = {}
        
        # Statistics
        self.training_stats = {
            'episodes': 0,
            'total_rewards': [],
            'episode_lengths': []
        }
    
    def _create_state_bins(self):
        """Create bins for discretizing continuous state space."""
        # State has 11 dimensions
        # First 2 are mastery and engagement [0, 1]
        # Next 4 are profile estimate [0, 1] (sum to 1)
        # Last 5 are action one-hot [0, 1]
        bins = []
        for i in range(self.state_dim):
            if i < 2:  # Mastery and engagement
                bins.append(np.linspace(0, 1, self.bins_per_dim + 1))
            elif i < 6:  # Profile estimate
                bins.append(np.linspace(0, 1, self.bins_per_dim + 1))
            else:  # Action one-hot
                bins.append(np.linspace(0, 1, 3))  # Binary, so fewer bins
        return bins
    
    def _discretize_state(self, state: np.ndarray) -> Tuple:
        """Convert continuous state to discrete tuple for Q-table lookup."""
        discrete = []
        for i, value in enumerate(state):
            bins = self.state_bins[i]
            idx = np.digitize(value, bins) - 1
            idx = np.clip(idx, 0, len(bins) - 2)
            discrete.append(idx)
        return tuple(discrete)
    
    def _get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values for a given state."""
        state_key = self._discretize_state(state)
        
        if state_key not in self.q_table:
            # Initialize with small random values
            self.q_table[state_key] = np.random.normal(0, 0.01, self.n_actions)
        
        return self.q_table[state_key]
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: If False, always use greedy policy
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(0, self.n_actions)
        else:
            # Exploit: greedy action
            q_values = self._get_q_values(state)
            return np.argmax(q_values)
    
    def update(self, state: np.ndarray, action: int, reward: float, 
               next_state: np.ndarray, done: bool):
        """
        Update Q-value using Q-learning update rule.
        
        Q[s,a] ← Q[s,a] + α * (r + γ * max(Q[s', :]) - Q[s,a])
        """
        state_key = self._discretize_state(state)
        next_state_key = self._discretize_state(next_state)
        
        # Get current Q-value
        q_values = self._get_q_values(state)
        current_q = q_values[action]
        
        # Get next state Q-values
        if done:
            next_q_max = 0.0
        else:
            next_q_values = self._get_q_values(next_state)
            next_q_max = np.max(next_q_values)
        
        # Q-learning update
        target = reward + self.discount_factor * next_q_max
        td_error = target - current_q
        new_q = current_q + self.learning_rate * td_error
        
        # Update Q-table
        q_values[action] = new_q
        self.q_table[state_key] = q_values
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filepath: str):
        """Save agent to file."""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'state_bins': self.state_bins,
                'learning_rate': self.learning_rate,
                'discount_factor': self.discount_factor,
                'epsilon': self.epsilon,
                'training_stats': self.training_stats
            }, f)
    
    def load(self, filepath: str):
        """Load agent from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.q_table = data['q_table']
            self.state_bins = data['state_bins']
            self.learning_rate = data['learning_rate']
            self.discount_factor = data['discount_factor']
            self.epsilon = data['epsilon']
            self.training_stats = data.get('training_stats', {
                'episodes': 0,
                'total_rewards': [],
                'episode_lengths': []
            })

