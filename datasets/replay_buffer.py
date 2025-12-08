"""
Offline replay buffer for real tutoring data.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class Transition:
    """Single transition in MDP."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    student_id: str
    timestep: int


class OfflineReplayBuffer:
    """Store and sample transitions from offline data."""
    
    def __init__(self, capacity: int = 1000000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.transitions: List[Transition] = []
        self.trajectories: Dict[str, List[Transition]] = {}
    
    def add_trajectory(self, student_id: str, states: List[np.ndarray], 
                      actions: List[int], rewards: List[float]):
        """
        Add complete trajectory to buffer.
        
        Args:
            student_id: Student identifier
            states: List of state vectors
            actions: List of actions
            rewards: List of rewards
        """
        trajectory_transitions = []
        
        for t in range(len(states) - 1):
            transition = Transition(
                state=states[t],
                action=actions[t],
                reward=rewards[t],
                next_state=states[t + 1],
                done=False,
                student_id=student_id,
                timestep=t
            )
            trajectory_transitions.append(transition)
            self.transitions.append(transition)
        
        # Mark last transition as done
        if len(states) > 1:
            final_transition = Transition(
                state=states[-2],
                action=actions[-1],
                reward=rewards[-1],
                next_state=states[-1],
                done=True,
                student_id=student_id,
                timestep=len(states) - 1
            )
            trajectory_transitions.append(final_transition)
            self.transitions.append(final_transition)
        
        # Store by student ID
        self.trajectories[student_id] = trajectory_transitions
        
        # Enforce capacity
        if len(self.transitions) > self.capacity:
            excess = len(self.transitions) - self.capacity
            self.transitions = self.transitions[excess:]
    
    def sample_batch(self, batch_size: int, 
                    student_ids: Optional[List[str]] = None) -> List[Transition]:
        """
        Sample random batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            student_ids: Optional list of student IDs to sample from
            
        Returns:
            List of sampled transitions
        """
        if student_ids:
            # Filter transitions by student IDs
            valid_transitions = [t for t in self.transitions if t.student_id in student_ids]
        else:
            valid_transitions = self.transitions
        
        if len(valid_transitions) == 0:
            return []
        
        # Sample with replacement
        indices = np.random.choice(len(valid_transitions), size=min(batch_size, len(valid_transitions)), replace=False)
        return [valid_transitions[i] for i in indices]
    
    def get_student_data(self, student_id: str) -> List[Transition]:
        """Get all transitions for specific student."""
        return self.trajectories.get(student_id, [])
    
    def get_statistics(self) -> Dict[str, Any]:
        """Return buffer statistics."""
        return {
            'total_transitions': len(self.transitions),
            'n_students': len(self.trajectories),
            'avg_trajectory_length': np.mean([len(t) for t in self.trajectories.values()]) if self.trajectories else 0,
            'capacity': self.capacity,
            'utilization': len(self.transitions) / self.capacity
        }
    
    def split_students(self, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple[List[str], List[str], List[str]]:
        """
        Split students into train/val/test sets.
        
        Args:
            train_ratio: Fraction for training
            val_ratio: Fraction for validation
            
        Returns:
            Tuple of (train_ids, val_ids, test_ids)
        """
        student_ids = list(self.trajectories.keys())
        n_students = len(student_ids)
        
        # Shuffle
        np.random.shuffle(student_ids)
        
        # Split
        n_train = int(n_students * train_ratio)
        n_val = int(n_students * val_ratio)
        
        train_ids = student_ids[:n_train]
        val_ids = student_ids[n_train:n_train + n_val]
        test_ids = student_ids[n_train + n_val:]
        
        print(f"Split: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test students")
        
        return train_ids, val_ids, test_ids
