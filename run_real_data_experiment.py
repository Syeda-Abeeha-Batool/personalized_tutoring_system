"""
Complete pipeline for training and evaluating on real data.
"""

import sys
import os
import pickle
import numpy as np

from agents.meta_q_learning import MetaQLearningAgent
from datasets import ASSISTmentsLoader
from datasets.feature_extractor import FeatureExtractor
from datasets.replay_buffer import OfflineReplayBuffer
from training.train_real_data import train_on_real_data, plot_training_curve
from training.evaluate_real_data import compare_agents


def run_experiment(
    data_path: str,
    max_students: int = 1000,
    n_iterations: int = 10000,
    batch_size: int = 32,
    output_dir: str = 'results'
):
    """
    Run complete experiment: load data, train, evaluate.
    
    Args:
        data_path: Path to ASSISTments CSV
        max_students: Max students to load
        n_iterations: Training iterations
        batch_size: Batch size
        output_dir: Directory for outputs
    """
    print("=" * 70)
    print(" " * 15 + "REAL DATA INTEGRATION EXPERIMENT")
    print("=" * 70)
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Step 1: Load and prepare data
    print("\n[1/4] Loading ASSISTments dataset...")
    loader = ASSISTmentsLoader()
    trajectories = loader.load(data_path, max_students=max_students)
    
    if len(trajectories) == 0:
        raise ValueError("No trajectories loaded! Check data path.")
    
    print(f"\nLoaded {len(trajectories)} student trajectories")
    print(f"Total interactions: {sum(len(t) for t in trajectories)}")
    
    # Step 2: Split data
    print("\n[2/4] Splitting into train/val/test...")
    n_train = int(len(trajectories) * 0.7)
    n_val = int(len(trajectories) * 0.15)
    
    np.random.shuffle(trajectories)
    train_trajectories = trajectories[:n_train]
    val_trajectories = trajectories[n_train:n_train + n_val]
    test_trajectories = trajectories[n_train + n_val:]
    
    print(f"Train: {len(train_trajectories)} students")
    print(f"Validation: {len(val_trajectories)} students")
    print(f"Test: {len(test_trajectories)} students (completely unseen)")
    
    # Step 3: Extract features and build buffer
    print("\n[3/4] Extracting features and building replay buffer...")
    feature_extractor = FeatureExtractor()
    feature_extractor.fit(train_trajectories)
    
    replay_buffer = OfflineReplayBuffer()
    for traj in train_trajectories:
        states, actions, rewards = feature_extractor.extract_trajectory_features(traj)
        if len(states) > 1:
            replay_buffer.add_trajectory(traj.student_id, states, actions, rewards)
    
    buffer_stats = replay_buffer.get_statistics()
    print(f"Replay buffer: {buffer_stats['total_transitions']} transitions")
    
    # Step 4: Train agent
    print(f"\n[4/4] Training Meta-Q-Learning agent ({n_iterations} iterations)...")
    agent = MetaQLearningAgent(
        state_dim=11,
        n_actions=5,
        base_learning_rate=0.1,
        meta_learning_rate=0.01,
        discount_factor=0.95,
        epsilon=0.1
    )
    
    td_errors = agent.train_offline(replay_buffer, n_iterations, batch_size)
    
    # Save agent
    agent_path = os.path.join('models', 'meta_q_real_data.pkl')
    agent.save(agent_path)
    print(f"\nAgent saved to {agent_path}")
    
    # Save training plot
    plot_path = os.path.join(output_dir, 'training_curve.png')
    plot_training_curve(td_errors, plot_path)
    print(f"Training curve saved to {plot_path}")
    
    # Step 5: Evaluate
    print("\n" + "=" * 70)
    print(" " * 20 + "EVALUATION RESULTS")
    print("=" * 70)
    
    comparison_path = os.path.join(output_dir, 'val_vs_test_comparison.png')
    val_metrics, test_metrics, gen_gap = compare_agents(
        val_trajectories, test_trajectories, feature_extractor, agent, comparison_path
    )
    
    # Save evaluation data
    eval_data_path = os.path.join(output_dir, 'evaluation_data.pkl')
    with open(eval_data_path, 'wb') as f:
        pickle.dump({
            'val_trajectories': val_trajectories,
            'test_trajectories': test_trajectories,
            'feature_extractor': feature_extractor,
            'val_metrics': val_metrics,
            'test_metrics': test_metrics,
            'generalization_gap': gen_gap
        }, f)
    print(f"\nEvaluation data saved to {eval_data_path}")
    
    # Summary
    print("\n" + "=" * 70)
    print(" " * 25 + "SUMMARY")
    print("=" * 70)
    print(f"✓ Trained on {len(train_trajectories)} students")
    print(f"✓ Validated on {len(val_trajectories)} students")
    print(f"✓ Tested on {len(test_trajectories)} unseen students")
    print(f"✓ Final TD Error: {np.mean(td_errors[-100:]):.4f}")
    print(f"✓ Validation Reward: {val_metrics['mean_reward']:.2f}")
    print(f"✓ Test Reward: {test_metrics['mean_reward']:.2f}")
    print(f"✓ Generalization Gap: {gen_gap * 100:.1f}%")
    
    if abs(gen_gap) <= 0.20:
        print(f"✓ SUCCESS: Generalization within 20% threshold!")
    else:
        print(f"⚠ WARNING: Generalization gap exceeds 20%")
    
    print("\nAll outputs saved to:", output_dir)
    print("=" * 70)
    
    return agent, feature_extractor, val_metrics, test_metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run complete real data experiment')
    parser.add_argument('--data', type=str, required=True, 
                       help='Path to ASSISTments CSV file')
    parser.add_argument('--students', type=int, default=1000,
                       help='Maximum number of students to load (default: 1000)')
    parser.add_argument('--iterations', type=int, default=10000,
                       help='Training iterations (default: 10000)')
    parser.add_argument('--batch', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory (default: results)')
    
    args = parser.parse_args()
    
    run_experiment(
        data_path=args.data,
        max_students=args.students,
        n_iterations=args.iterations,
        batch_size=args.batch,
        output_dir=args.output
    )
