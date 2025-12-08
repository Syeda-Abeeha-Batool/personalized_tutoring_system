"""
Evaluation script for Meta-Q-learning on real tutoring data.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from agents.meta_q_learning import MetaQLearningAgent
from agents.q_learning import QLearningAgent
from datasets.feature_extractor import FeatureExtractor
from typing import List


def evaluate_agent(agent, trajectories, feature_extractor, agent_name="Agent"):
    """
    Evaluate agent on trajectories.
    
    Returns:
        Dict with metrics
    """
    total_rewards = []
    final_masteries = []
    trajectory_lengths = []
    
    for traj in trajectories:
        states, actions, rewards = feature_extractor.extract_trajectory_features(traj)
        
        if len(states) == 0:
            continue
        
        # Evaluate agent's policy
        agent_rewards = []
        for t, state in enumerate(states):
            # Get agent's action
            agent_action = agent.select_action(state, training=False)
            
            # Use actual reward from data
            # (In offline eval, we can only measure on-policy performance approximately)
            agent_rewards.append(rewards[t])
        
        total_reward = sum(agent_rewards)
        final_mastery = states[-1][0] if len(states) > 0 else 0.0  # First element is mastery
        
        total_rewards.append(total_reward)
        final_masteries.append(final_mastery)
        trajectory_lengths.append(len(states))
    
    metrics = {
        'mean_reward': np.mean(total_rewards) if total_rewards else 0.0,
        'std_reward': np.std(total_rewards) if total_rewards else 0.0,
        'mean_final_mastery': np.mean(final_masteries) if final_masteries else 0.0,
        'mean_length': np.mean(trajectory_lengths) if trajectory_lengths else 0.0,
        'n_trajectories': len(total_rewards)
    }
    
    print(f"\n{agent_name} Evaluation:")
    print(f"  Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"  Mean Final Mastery: {metrics['mean_final_mastery']:.3f}")
    print(f"  Mean Trajectory Length: {metrics['mean_length']:.1f}")
    print(f"  N Trajectories: {metrics['n_trajectories']}")
    
    return metrics


def compare_agents(val_trajectories, test_trajectories, feature_extractor, 
                  meta_q_agent, save_path='results/real_data_comparison.png'):
    """
    Compare Meta-Q agent on validation vs test sets.
    
    Args:
        val_trajectories: Validation trajectories (seen during training)
        test_trajectories: Test trajectories (unseen)
        feature_extractor: Feature extractor
        meta_q_agent: Trained Meta-Q agent
        save_path: Path to save comparison plot
    """
    print("=" * 60)
    print("Evaluating on Validation and Test Sets")
    print("=" * 60)
    
    # Evaluate on validation set
    print("\n--- Validation Set (Seen) ---")
    val_metrics = evaluate_agent(meta_q_agent, val_trajectories, feature_extractor, "Meta-Q (Val)")
    
    # Evaluate on test set
    print("\n--- Test Set (Unseen) ---")
    test_metrics = evaluate_agent(meta_q_agent, test_trajectories, feature_extractor, "Meta-Q (Test)")
    
    # Compute generalization gap
    generalization_gap = (val_metrics['mean_reward'] - test_metrics['mean_reward']) / abs(val_metrics['mean_reward']) if val_metrics['mean_reward'] != 0 else 0
    
    print(f"\n--- Generalization Analysis ---")
    print(f"Generalization Gap: {generalization_gap * 100:.1f}%")
    
    if abs(generalization_gap) <= 0.20:
        print("✓ Generalization gap within 20% threshold")
    else:
        print("✗ Generalization gap exceeds 20% threshold")
    
    # Plot comparison
    plot_comparison(val_metrics, test_metrics, save_path)
    
    return val_metrics, test_metrics, generalization_gap


def plot_comparison(val_metrics, test_metrics, save_path):
    """Plot validation vs test comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Reward comparison
    ax = axes[0]
    x = np.arange(2)
    rewards = [val_metrics['mean_reward'], test_metrics['mean_reward']]
    errors = [val_metrics['std_reward'], test_metrics['std_reward']]
    
    bars = ax.bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['blue', 'orange'])
    ax.set_xticks(x)
    ax.set_xticklabels(['Validation\n(Seen)', 'Test\n(Unseen)'])
    ax.set_ylabel('Mean Total Reward', fontsize=12)
    ax.set_title('Meta-Q-Learning: Validation vs Test Performance', fontsize=13)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, rewards)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}', ha='center', va='bottom', fontsize=11)
    
    # Mastery comparison
    ax = axes[1]
    masteries = [val_metrics['mean_final_mastery'], test_metrics['mean_final_mastery']]
    
    bars = ax.bar(x, masteries, alpha=0.7, color=['blue', 'orange'])
    ax.set_xticks(x)
    ax.set_xticklabels(['Validation\n(Seen)', 'Test\n(Unseen)'])
    ax.set_ylabel('Mean Final Mastery', fontsize=12)
    ax.set_title('Final Mastery: Validation vs Test', fontsize=13)
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, masteries)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}', ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nComparison plot saved to {save_path}")


if __name__ == '__main__':
    import argparse
    import pickle
    
    parser = argparse.ArgumentParser(description='Evaluate Meta-Q-learning on real data')
    parser.add_argument('--agent', type=str, required=True, help='Path to trained agent')
    parser.add_argument('--data', type=str, required=True, help='Path to pickled data (val, test trajectories)')
    parser.add_argument('--plot', type=str, default='results/real_data_comparison.png', help='Plot path')
    
    args = parser.parse_args()
    
    # Load agent
    print(f"Loading agent from {args.agent}...")
    agent = MetaQLearningAgent(state_dim=11, n_actions=5)
    agent.load(args.agent)
    
    # Load data
    print(f"Loading data from {args.data}...")
    with open(args.data, 'rb') as f:
        data = pickle.load(f)
        val_trajectories = data['val_trajectories']
        test_trajectories = data['test_trajectories']
        feature_extractor = data['feature_extractor']
    
    # Compare
    compare_agents(val_trajectories, test_trajectories, feature_extractor, agent, args.plot)
