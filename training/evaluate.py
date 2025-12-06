"""
Evaluation script to compare Q-learning and Meta-Q-learning agents.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import json
import matplotlib.pyplot as plt
from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType
from agents.q_learning import QLearningAgent
from agents.meta_q_learning import MetaQLearningAgent
from tqdm import tqdm


def evaluate_agent(agent, student_type: StudentType, n_episodes: int = 20, seed: int = 42):
    """
    Evaluate an agent on a specific student type.
    
    Returns:
        Dictionary with evaluation metrics
    """
    np.random.seed(seed)
    
    rewards = []
    episode_lengths = []
    final_mastery = []
    correctness_rates = []
    
    for episode in range(n_episodes):
        env = TutoringEnv(student_type=student_type, seed=seed + episode)
        state = env.reset()
        
        episode_reward = 0
        episode_length = 0
        correct_count = 0
        total_actions = 0
        
        done = False
        while not done:
            # Select action (no exploration during evaluation)
            action = agent.select_action(state, training=False)
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            # Update statistics
            state = next_state
            episode_reward += reward
            episode_length += 1
            if info['correct']:
                correct_count += 1
            total_actions += 1
        
        rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        final_mastery.append(info['mastery'])
        correctness_rates.append(correct_count / total_actions if total_actions > 0 else 0)
    
    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths),
        'mean_mastery': np.mean(final_mastery),
        'std_mastery': np.std(final_mastery),
        'mean_correctness': np.mean(correctness_rates),
        'std_correctness': np.std(correctness_rates),
        'rewards': rewards,
        'mastery': final_mastery
    }


def compare_agents(
    q_agent_path: str = 'models/q_learning_agent.pkl',
    meta_q_agent_path: str = 'models/meta_q_learning_agent.pkl',
    n_episodes: int = 20,
    output_dir: str = 'results'
):
    """
    Compare Q-learning and Meta-Q-learning agents across all student types.
    
    Args:
        q_agent_path: Path to trained Q-learning agent
        meta_q_agent_path: Path to trained Meta-Q-learning agent
        n_episodes: Number of evaluation episodes per student type
        output_dir: Directory to save results
    """
    print("=" * 60)
    print("Evaluating and Comparing Agents")
    print("=" * 60)
    
    # Load agents
    print("\nLoading agents...")
    state_dim = 11
    n_actions = 5
    
    q_agent = QLearningAgent(state_dim=state_dim, n_actions=n_actions)
    if os.path.exists(q_agent_path):
        q_agent.load(q_agent_path)
        print(f"✓ Loaded Q-learning agent from {q_agent_path}")
    else:
        print(f"✗ Q-learning agent not found at {q_agent_path}")
        print("  Please train the agent first using: python training/train_q.py")
        return
    
    meta_q_agent = MetaQLearningAgent(state_dim=state_dim, n_actions=n_actions)
    if os.path.exists(meta_q_agent_path):
        meta_q_agent.load(meta_q_agent_path)
        print(f"✓ Loaded Meta-Q-learning agent from {meta_q_agent_path}")
    else:
        print(f"✗ Meta-Q-learning agent not found at {meta_q_agent_path}")
        print("  Please train the agent first using: python training/train_meta_q.py")
        return
    
    # Evaluate on all student types
    student_types = list(StudentType)
    results = {
        'q_learning': {},
        'meta_q_learning': {}
    }
    
    print("\nEvaluating agents on all student types...")
    for student_type in tqdm(student_types, desc="Student Types"):
        type_name = student_type.value
        
        # Evaluate Q-learning
        q_results = evaluate_agent(q_agent, student_type, n_episodes=n_episodes)
        results['q_learning'][type_name] = q_results
        
        # Evaluate Meta-Q-learning
        meta_q_results = evaluate_agent(meta_q_agent, student_type, n_episodes=n_episodes)
        results['meta_q_learning'][type_name] = meta_q_results
        
        print(f"\n{type_name.upper().replace('_', ' ')}:")
        print(f"  Q-Learning:      Reward={q_results['mean_reward']:.2f}±{q_results['std_reward']:.2f}, "
              f"Mastery={q_results['mean_mastery']:.3f}±{q_results['std_mastery']:.3f}")
        print(f"  Meta-Q-Learning: Reward={meta_q_results['mean_reward']:.2f}±{meta_q_results['std_reward']:.2f}, "
              f"Mastery={meta_q_results['mean_mastery']:.3f}±{meta_q_results['std_mastery']:.3f}")
    
    # Save results to JSON
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, 'comparison.json')
    
    # Convert numpy arrays to lists for JSON serialization
    json_results = {}
    for agent_name, agent_results in results.items():
        json_results[agent_name] = {}
        for student_type, metrics in agent_results.items():
            json_results[agent_name][student_type] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in metrics.items()
                if k not in ['rewards', 'mastery']  # Exclude raw data for JSON
            }
    
    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"\n✓ Results saved to {results_path}")
    
    # Generate comparison plots
    plot_comparison(results, output_dir)
    
    # Generate summary table
    print_summary_table(results)
    
    return results


def plot_comparison(results, output_dir):
    """Generate comparison plots."""
    student_types = list(StudentType)
    type_names = [st.value.replace('_', ' ').title() for st in student_types]
    
    # Extract metrics
    q_rewards = [results['q_learning'][st.value]['mean_reward'] for st in student_types]
    meta_q_rewards = [results['meta_q_learning'][st.value]['mean_reward'] for st in student_types]
    
    q_mastery = [results['q_learning'][st.value]['mean_mastery'] for st in student_types]
    meta_q_mastery = [results['meta_q_learning'][st.value]['mean_mastery'] for st in student_types]
    
    q_reward_std = [results['q_learning'][st.value]['std_reward'] for st in student_types]
    meta_q_reward_std = [results['meta_q_learning'][st.value]['std_reward'] for st in student_types]
    
    q_mastery_std = [results['q_learning'][st.value]['std_mastery'] for st in student_types]
    meta_q_mastery_std = [results['meta_q_learning'][st.value]['std_mastery'] for st in student_types]
    
    # Create comparison plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    x = np.arange(len(type_names))
    width = 0.35
    
    # Reward comparison
    axes[0].bar(x - width/2, q_rewards, width, label='Q-Learning', alpha=0.8, color='blue', yerr=q_reward_std, capsize=5)
    axes[0].bar(x + width/2, meta_q_rewards, width, label='Meta-Q-Learning', alpha=0.8, color='orange', yerr=meta_q_reward_std, capsize=5)
    axes[0].set_xlabel('Student Type')
    axes[0].set_ylabel('Mean Reward')
    axes[0].set_title('Reward Comparison Across Student Types')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(type_names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Mastery comparison
    axes[1].bar(x - width/2, q_mastery, width, label='Q-Learning', alpha=0.8, color='blue', yerr=q_mastery_std, capsize=5)
    axes[1].bar(x + width/2, meta_q_mastery, width, label='Meta-Q-Learning', alpha=0.8, color='orange', yerr=meta_q_mastery_std, capsize=5)
    axes[1].set_xlabel('Student Type')
    axes[1].set_ylabel('Mean Final Mastery')
    axes[1].set_title('Mastery Comparison Across Student Types')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(type_names, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim([0, 1])
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'comparison.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Comparison plot saved to {plot_path}")
    
    # Learning curves comparison (if available)
    if 'rewards' in results['q_learning'][student_types[0].value]:
        plot_learning_curves(results, output_dir)


def plot_learning_curves(results, output_dir):
    """Plot learning curves for each student type."""
    student_types = list(StudentType)
    n_types = len(student_types)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, student_type in enumerate(student_types):
        type_name = student_type.value.replace('_', ' ').title()
        
        q_rewards = results['q_learning'][student_type.value]['rewards']
        meta_q_rewards = results['meta_q_learning'][student_type.value]['rewards']
        
        episodes = np.arange(1, len(q_rewards) + 1)
        
        axes[idx].plot(episodes, q_rewards, label='Q-Learning', alpha=0.7, color='blue', marker='o', markersize=3)
        axes[idx].plot(episodes, meta_q_rewards, label='Meta-Q-Learning', alpha=0.7, color='orange', marker='s', markersize=3)
        axes[idx].set_xlabel('Episode')
        axes[idx].set_ylabel('Total Reward')
        axes[idx].set_title(f'{type_name}')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'learning_curves.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Learning curves saved to {plot_path}")


def print_summary_table(results):
    """Print a summary comparison table."""
    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON TABLE")
    print("=" * 80)
    
    student_types = list(StudentType)
    type_names = [st.value.replace('_', ' ').title() for st in student_types]
    
    print(f"\n{'Student Type':<20} {'Metric':<15} {'Q-Learning':<20} {'Meta-Q-Learning':<20} {'Improvement':<15}")
    print("-" * 90)
    
    for st, type_name in zip(student_types, type_names):
        q_r = results['q_learning'][st.value]['mean_reward']
        mq_r = results['meta_q_learning'][st.value]['mean_reward']
        imp_r = ((mq_r - q_r) / abs(q_r) * 100) if q_r != 0 else 0
        
        q_m = results['q_learning'][st.value]['mean_mastery']
        mq_m = results['meta_q_learning'][st.value]['mean_mastery']
        imp_m = ((mq_m - q_m) / abs(q_m) * 100) if q_m != 0 else 0
        
        print(f"{type_name:<20} {'Reward':<15} {q_r:>8.2f} ± {results['q_learning'][st.value]['std_reward']:>6.2f}  "
              f"{mq_r:>8.2f} ± {results['meta_q_learning'][st.value]['std_reward']:>6.2f}  {imp_r:>6.1f}%")
        print(f"{'':<20} {'Mastery':<15} {q_m:>8.3f} ± {results['q_learning'][st.value]['std_mastery']:>6.3f}  "
              f"{mq_m:>8.3f} ± {results['meta_q_learning'][st.value]['std_mastery']:>6.3f}  {imp_m:>6.1f}%")
        print("-" * 90)
    
    # Overall averages
    q_avg_r = np.mean([results['q_learning'][st.value]['mean_reward'] for st in student_types])
    mq_avg_r = np.mean([results['meta_q_learning'][st.value]['mean_reward'] for st in student_types])
    q_avg_m = np.mean([results['q_learning'][st.value]['mean_mastery'] for st in student_types])
    mq_avg_m = np.mean([results['meta_q_learning'][st.value]['mean_mastery'] for st in student_types])
    
    print(f"\n{'OVERALL AVERAGE':<20} {'Reward':<15} {q_avg_r:>8.2f}              {mq_avg_r:>8.2f}              "
          f"{((mq_avg_r - q_avg_r) / abs(q_avg_r) * 100) if q_avg_r != 0 else 0:>6.1f}%")
    print(f"{'':<20} {'Mastery':<15} {q_avg_m:>8.3f}              {mq_avg_m:>8.3f}              "
          f"{((mq_avg_m - q_avg_m) / abs(q_avg_m) * 100) if q_avg_m != 0 else 0:>6.1f}%")
    print("=" * 80)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate and compare agents')
    parser.add_argument('--q-agent', type=str, default='models/q_learning_agent.pkl', help='Q-learning agent path')
    parser.add_argument('--meta-agent', type=str, default='models/meta_q_learning_agent.pkl', help='Meta-Q-learning agent path')
    parser.add_argument('--episodes', type=int, default=20, help='Episodes per student type')
    parser.add_argument('--output', type=str, default='results', help='Output directory')
    
    args = parser.parse_args()
    
    compare_agents(
        q_agent_path=args.q_agent,
        meta_q_agent_path=args.meta_agent,
        n_episodes=args.episodes,
        output_dir=args.output
    )

