"""
Meta-Q-Learning Agent
Learns adaptive learning rates per state and action bias using meta-gradients.
"""

import numpy as np
from typing import Tuple, Dict, List
import pickle
import os


class MetaQLearningAgent:
    """
    Meta-Q-learning agent that adapts learning rates per state.
    
    The meta-learner tunes the base Q-learner's learning rate α online:
    α ← α + β * ∂Loss/∂α
    """
    
    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        base_learning_rate: float = 0.1,
        meta_learning_rate: float = 0.01,
        discount_factor: float = 0.95,
        epsilon: float = 0.1,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01,
        seed: int = None
    ):
        """
        Initialize Meta-Q-learning agent.
        
        Args:
            state_dim: Dimension of state space
            n_actions: Number of actions
            base_learning_rate: Initial learning rate α
            meta_learning_rate: Meta-learning rate β
            discount_factor: Discount factor γ
            epsilon: Initial exploration rate
            epsilon_decay: Epsilon decay per episode
            epsilon_min: Minimum epsilon value
            seed: Random seed
        """
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.base_learning_rate = base_learning_rate
        self.meta_learning_rate = meta_learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        if seed is not None:
            np.random.seed(seed)
        
        # Discretize state space
        self.bins_per_dim = 10
        self.state_bins = self._create_state_bins()
        
        # Q-table: dictionary mapping (state_tuple) -> Q-values array
        self.q_table = {}
        
        # Adaptive learning rates: per state-action pair
        # α[s,a] - learned learning rate for each state-action
        self.alpha_table = {}
        
        # Action bias: learned bias per state
        self.action_bias_table = {}
        
        # Experience buffer for meta-learning (stores recent transitions)
        self.experience_buffer = []
        self.buffer_size = 100
        
        # Statistics
        self.training_stats = {
            'episodes': 0,
            'total_rewards': [],
            'episode_lengths': [],
            'alpha_history': []
        }
    
    def _create_state_bins(self):
        """Create bins for discretizing continuous state space."""
        bins = []
        for i in range(self.state_dim):
            if i < 2:  # Mastery and engagement
                bins.append(np.linspace(0, 1, self.bins_per_dim + 1))
            elif i < 6:  # Profile estimate
                bins.append(np.linspace(0, 1, self.bins_per_dim + 1))
            else:  # Action one-hot
                bins.append(np.linspace(0, 1, 3))
        return bins
    
    def _discretize_state(self, state: np.ndarray) -> Tuple:
        """Convert continuous state to discrete tuple."""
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
            # Initialize Q-values
            self.q_table[state_key] = np.random.normal(0, 0.01, self.n_actions)
            # Initialize adaptive learning rates
            self.alpha_table[state_key] = np.full(self.n_actions, self.base_learning_rate)
            # Initialize action bias
            self.action_bias_table[state_key] = np.zeros(self.n_actions)
        
        return self.q_table[state_key]
    
    def _get_alpha(self, state: np.ndarray, action: int) -> float:
        """Get adaptive learning rate for state-action pair."""
        state_key = self._discretize_state(state)
        if state_key not in self.alpha_table:
            self.alpha_table[state_key] = np.full(self.n_actions, self.base_learning_rate)
        return self.alpha_table[state_key][action]
    
    def _get_action_bias(self, state: np.ndarray) -> np.ndarray:
        """Get action bias for state."""
        state_key = self._discretize_state(state)
        if state_key not in self.action_bias_table:
            self.action_bias_table[state_key] = np.zeros(self.n_actions)
        return self.action_bias_table[state_key]
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy with action bias.
        
        Args:
            state: Current state
            training: If False, always use greedy policy
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            # Explore: sample from biased distribution
            q_values = self._get_q_values(state)
            bias = self._get_action_bias(state)
            # Softmax with temperature for exploration
            logits = q_values + bias
            probs = np.exp(logits / 0.5)  # Temperature = 0.5
            probs = probs / probs.sum()
            return np.random.choice(self.n_actions, p=probs)
        else:
            # Exploit: greedy action with bias
            q_values = self._get_q_values(state)
            bias = self._get_action_bias(state)
            biased_q = q_values + bias
            return np.argmax(biased_q)
    
    def update(self, state: np.ndarray, action: int, reward: float,
               next_state: np.ndarray, done: bool):
        """
        Update Q-value using adaptive learning rate.
        Then update learning rate using meta-gradient.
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
            bias = self._get_action_bias(next_state)
            next_q_max = np.max(next_q_values + bias)
        
        # Q-learning update with adaptive learning rate
        target = reward + self.discount_factor * next_q_max
        td_error = target - current_q
        alpha = self._get_alpha(state, action)
        new_q = current_q + alpha * td_error
        
        # Update Q-table
        q_values[action] = new_q
        self.q_table[state_key] = q_values
        
        # Store experience for meta-learning
        self.experience_buffer.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'td_error': td_error,
            'alpha': alpha
        })
        
        # Keep buffer size limited
        if len(self.experience_buffer) > self.buffer_size:
            self.experience_buffer.pop(0)
        
        # Meta-learning update (every few steps)
        if len(self.experience_buffer) >= 10:
            self._meta_update()
    
    def _meta_update(self):
        """
        Meta-learning update: adjust learning rates based on performance.
        
        We approximate the meta-gradient by looking at how well recent
        updates performed (using TD error as a proxy).
        """
        if len(self.experience_buffer) < 10:
            return
        
        # Use recent experiences
        recent_experiences = self.experience_buffer[-10:]
        
        for exp in recent_experiences:
            state_key = self._discretize_state(exp['state'])
            action = exp['action']
            
            # Meta-gradient approximation:
            # If TD error is large, increase learning rate
            # If TD error is small, decrease learning rate
            # But also consider the sign: positive TD error means we're
            # underestimating, negative means overestimating
            
            td_error = exp['td_error']
            current_alpha = self.alpha_table[state_key][action]
            
            # Meta-gradient: ∂Loss/∂α ≈ -td_error^2 * sign(td_error)
            # We want to increase α if we're consistently wrong
            meta_gradient = -np.sign(td_error) * min(abs(td_error), 1.0)
            
            # Update learning rate
            new_alpha = current_alpha + self.meta_learning_rate * meta_gradient
            # Clip to reasonable range
            new_alpha = np.clip(new_alpha, 0.01, 0.5)
            
            self.alpha_table[state_key][action] = new_alpha
            
            # Also update action bias based on performance
            # If action led to good outcomes, increase its bias
            if td_error > 0:  # Positive TD error = better than expected
                self.action_bias_table[state_key][action] += 0.01 * td_error
            else:
                self.action_bias_table[state_key][action] += 0.005 * td_error
            
            # Normalize bias to prevent explosion
            bias = self.action_bias_table[state_key]
            bias = bias - np.mean(bias)  # Center around zero
            self.action_bias_table[state_key] = np.clip(bias, -1.0, 1.0)
        
        # Track alpha statistics
        if len(self.alpha_table) > 0:
            all_alphas = [alphas for alphas in self.alpha_table.values()]
            mean_alpha = np.mean([np.mean(alphas) for alphas in all_alphas])
            self.training_stats['alpha_history'].append(mean_alpha)
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filepath: str):
        """Save agent to file."""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'alpha_table': self.alpha_table,
                'action_bias_table': self.action_bias_table,
                'state_bins': self.state_bins,
                'base_learning_rate': self.base_learning_rate,
                'meta_learning_rate': self.meta_learning_rate,
                'discount_factor': self.discount_factor,
                'epsilon': self.epsilon,
                'training_stats': self.training_stats
            }, f)
    
    def load(self, filepath: str):
        """Load agent from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.q_table = data['q_table']
            self.alpha_table = data.get('alpha_table', {})
            self.action_bias_table = data.get('action_bias_table', {})
            self.state_bins = data['state_bins']
            self.base_learning_rate = data['base_learning_rate']
            self.meta_learning_rate = data.get('meta_learning_rate', 0.01)
            self.discount_factor = data['discount_factor']
            self.epsilon = data['epsilon']
            self.training_stats = data.get('training_stats', {
                'episodes': 0,
                'total_rewards': [],
                'episode_lengths': [],
                'alpha_history': []
            })
    
    def train_offline(self, replay_buffer, n_iterations: int = 10000, batch_size: int = 32):
        """
        Train agent on offline data from replay buffer.
        
        Args:
            replay_buffer: OfflineReplayBuffer with transitions
            n_iterations: Number of training iterations
            batch_size: Batch size for sampling
        """
        print(f"Starting offline training for {n_iterations} iterations...")
        
        td_errors = []
        
        for iteration in range(n_iterations):
            # Sample batch
            batch = replay_buffer.sample_batch(batch_size)
            
            if len(batch) == 0:
                print("Warning: Empty batch, skipping iteration")
                continue
            
            # Update on each transition
            iteration_td_errors = []
            for transition in batch:
                # Standard Q-learning update
                self.update(
                    transition.state,
                    transition.action,
                    transition.reward,
                    transition.next_state,
                    transition.done
                )
                
                # Track TD error for monitoring
                q_values = self._get_q_values(transition.state)
                current_q = q_values[transition.action]
                
                if transition.done:
                    target = transition.reward
                else:
                    next_q_values = self._get_q_values(transition.next_state)
                    target = transition.reward + self.discount_factor * np.max(next_q_values)
                
                td_error = abs(target - current_q)
                iteration_td_errors.append(td_error)
            
            # Log progress
            if len(iteration_td_errors) > 0:
                avg_td_error = np.mean(iteration_td_errors)
                td_errors.append(avg_td_error)
            
            if (iteration + 1) % 1000 == 0:
                recent_td = np.mean(td_errors[-1000:]) if td_errors else 0
                print(f"Iteration {iteration + 1}/{n_iterations} - Avg TD Error: {recent_td:.4f}")
        
        print(f"Offline training complete. Final TD Error: {np.mean(td_errors[-100:]):.4f}")
        
        return td_errors

