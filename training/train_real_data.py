"""
Training script for Meta-Q-learning on real tutoring data.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from agents.meta_q_learning import MetaQLearningAgent
from datasets import ASSISTmentsLoader
from datasets.feature_extractor import FeatureExtractor
from datasets.replay_buffer import OfflineReplayBuffer


def train_on_real_data(
    data_path: str,
    max_students: int = 1000,
    n_iterations: int = 10000,
    batch_size: int = 32,
    save_path: str = 'models/meta_q_real_data.pkl',
    plot_path: str = 'results/real_data_training.png'
):
    """
    Train Meta-Q-learning agent on real tutoring data.
    
    Args:
        data_path: Path to ASSISTments CSV file
        max_students: Maximum number of students to load
        n_iterations: Number of training iterations
        batch_size: Batch size for training
        save_path: Path to save trained agent
        plot_path: Path to save training plot
    """
    print("=" * 60)
    print("Training Meta-Q-Learning on Real Data")
    print("=" * 60)
    
    # Load dataset
    loader = ASSISTmentsLoader()
    trajectories = loader.load(data_path, max_students=max_students)
    
    if len(trajectories) == 0:
        raise ValueError("No trajectories loaded!")
    
    print(f"\nDataset statistics:")
    for key, value in loader.get_metadata().items():
        print(f"  {key}: {value}")
    
    # Split into train/val/test
    n_train = int(len(trajectories) * 0.7)
    n_val = int(len(trajectories) * 0.15)
    
    train_trajectories = trajectories[:n_train]
    val_trajectories = trajectories[n_train:n_train + n_val]
    test_trajectories = trajectories[n_train + n_val:]
    
    print(f"\nSplit: {len(train_trajectories)} train, {len(val_trajectories)} val, {len(test_trajectories)} test")
    
    # Extract features
    print("\nExtracting features...")
    feature_extractor = FeatureExtractor()
    feature_extractor.fit(train_trajectories)
    
    # Build replay buffer
    print("Building replay buffer...")
    replay_buffer = OfflineReplayBuffer()
    
    for traj in train_trajectories:
        states, actions, rewards = feature_extractor.extract_trajectory_features(traj)
        if len(states) > 1:
            replay_buffer.add_trajectory(traj.student_id, states, actions, rewards)
    
    buffer_stats = replay_buffer.get_statistics()
    print(f"\nReplay buffer statistics:")
    for key, value in buffer_stats.items():
        print(f"  {key}: {value}")
    
    # Initialize agent
    print("\nInitializing agent...")
    agent = MetaQLearningAgent(
        state_dim=11,
        n_actions=5,
        base_learning_rate=0.1,
        meta_learning_rate=0.01,
        discount_factor=0.95,
        epsilon=0.1,
        epsilon_decay=0.999,
        epsilon_min=0.01
    )
    
    # Train offline
    print(f"\nTraining for {n_iterations} iterations...")
    td_errors = agent.train_offline(replay_buffer, n_iterations, batch_size)
    
    # Save agent
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    agent.save(save_path)
    print(f"\nAgent saved to {save_path}")
    
    # Plot training curve
    os.makedirs(os.path.dirname(plot_path) if os.path.dirname(plot_path) else '.', exist_ok=True)
    plot_training_curve(td_errors, plot_path)
    print(f"Training plot saved to {plot_path}")
    
    return agent, feature_extractor, replay_buffer, val_trajectories, test_trajectories


def plot_training_curve(td_errors, save_path):
    """Plot TD error over training."""
    plt.figure(figsize=(10, 6))
    
    # Smooth curve
    window = 100
    if len(td_errors) > window:
        smooth_errors = np.convolve(td_errors, np.ones(window)/window, mode='valid')
        x = np.arange(window-1, len(td_errors))
    else:
        smooth_errors = td_errors
        x = np.arange(len(td_errors))
    
    plt.plot(x, smooth_errors, alpha=0.7, color='blue', linewidth=2)
    plt.xlabel('Training Iteration', fontsize=12)
    plt.ylabel('Average TD Error', fontsize=12)
    plt.title('Meta-Q-Learning: Offline Training on Real Data', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Meta-Q-learning on real data')
    parser.add_argument('--data', type=str, required=True, help='Path to ASSISTments CSV')
    parser.add_argument('--students', type=int, default=1000, help='Max students to load')
    parser.add_argument('--iterations', type=int, default=10000, help='Training iterations')
    parser.add_argument('--batch', type=int, default=32, help='Batch size')
    parser.add_argument('--save', type=str, default='models/meta_q_real_data.pkl', help='Save path')
    parser.add_argument('--plot', type=str, default='results/real_data_training.png', help='Plot path')
    
    args = parser.parse_args()
    
    train_on_real_data(
        data_path=args.data,
        max_students=args.students,
        n_iterations=args.iterations,
        batch_size=args.batch,
        save_path=args.save,
        plot_path=args.plot
    )
