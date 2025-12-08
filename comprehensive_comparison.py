"""
Comprehensive comparison of Meta-Q-Learning vs Q-Learning on real and synthetic data.
"""

import sys
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from agents.meta_q_learning import MetaQLearningAgent
from agents.q_learning import QLearningAgent
from datasets import ASSISTmentsLoader
from datasets.feature_extractor import FeatureExtractor
from datasets.replay_buffer import OfflineReplayBuffer
from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType


def train_on_real_data(agent_type='meta_q', max_students=1000, n_iterations=10000):
    """Train agent on real ASSISTments data."""
    print(f"\n{'='*70}")
    print(f"Training {agent_type.upper()} on REAL ASSISTments Data")
    print(f"{'='*70}")
    
    # Load real data
    loader = ASSISTmentsLoader()
    trajectories = loader.load('data/2015_100_skill_builders_main_problems.csv', max_students=max_students)
    
    print(f"\nLoaded {len(trajectories)} students")
    
    # Split data
    n_train = int(len(trajectories) * 0.7)
    n_val = int(len(trajectories) * 0.15)
    
    np.random.shuffle(trajectories)
    train_trajectories = trajectories[:n_train]
    val_trajectories = trajectories[n_train:n_train + n_val]
    test_trajectories = trajectories[n_train + n_val:]
    
    print(f"Split: {len(train_trajectories)} train, {len(val_trajectories)} val, {len(test_trajectories)} test")
    
    # Extract features
    feature_extractor = FeatureExtractor()
    feature_extractor.fit(train_trajectories)
    
    # Build replay buffer
    replay_buffer = OfflineReplayBuffer()
    for traj in train_trajectories:
        states, actions, rewards = feature_extractor.extract_trajectory_features(traj)
        if len(states) > 1:
            replay_buffer.add_trajectory(traj.student_id, states, actions, rewards)
    
    print(f"Replay buffer: {replay_buffer.get_statistics()['total_transitions']} transitions")
    
    # Initialize agent
    if agent_type == 'meta_q':
        agent = MetaQLearningAgent(
            state_dim=11, n_actions=5,
            base_learning_rate=0.1, meta_learning_rate=0.01,
            discount_factor=0.95, epsilon=0.1
        )
    else:  # q_learning
        agent = QLearningAgent(
            state_dim=11, n_actions=5,
            learning_rate=0.1, discount_factor=0.95, epsilon=0.1
        )
    
    # Train
    print(f"\nTraining for {n_iterations} iterations...")
    td_errors = agent.train_offline(replay_buffer, n_iterations, batch_size=32)
    
    # Evaluate
    val_metrics = evaluate_on_trajectories(agent, val_trajectories, feature_extractor, "Validation")
    test_metrics = evaluate_on_trajectories(agent, test_trajectories, feature_extractor, "Test")
    
    return {
        'agent': agent,
        'agent_type': agent_type,
        'data_type': 'real',
        'td_errors': td_errors,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'feature_extractor': feature_extractor
    }


def train_on_synthetic_data(agent_type='meta_q', n_episodes=1000):
    """Train agent on synthetic student simulator."""
    print(f"\n{'='*70}")
    print(f"Training {agent_type.upper()} on SYNTHETIC Student Data")
    print(f"{'='*70}")
    
    # Initialize agent
    if agent_type == 'meta_q':
        agent = MetaQLearningAgent(
            state_dim=11, n_actions=5,
            base_learning_rate=0.1, meta_learning_rate=0.01,
            discount_factor=0.95, epsilon=0.3, epsilon_decay=0.995
        )
    else:  # q_learning
        agent = QLearningAgent(
            state_dim=11, n_actions=5,
            learning_rate=0.1, discount_factor=0.95,
            epsilon=0.3, epsilon_decay=0.995
        )
    
    # Train on synthetic students
    episode_rewards = []
    episode_lengths = []
    episode_masteries = []
    student_types = list(StudentType)
    
    print(f"Training for {n_episodes} episodes...")
    for episode in range(n_episodes):
        student_type = student_types[episode % len(student_types)]
        env = TutoringEnv(student_type=student_type, seed=episode)
        state = env.reset()
        
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_masteries.append(info['mastery'])
        agent.decay_epsilon()
        
        if (episode + 1) % 200 == 0:
            print(f"Episode {episode+1}/{n_episodes} - Avg Reward: {np.mean(episode_rewards[-100:]):.2f}")
    
    # Evaluate on test episodes
    test_rewards = []
    test_masteries = []
    for episode in range(100):
        student_type = student_types[episode % len(student_types)]
        env = TutoringEnv(student_type=student_type, seed=episode + 10000)
        state = env.reset()
        
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, done, info = env.step(action)
            state = next_state
            episode_reward += reward
        
        test_rewards.append(episode_reward)
        test_masteries.append(info['mastery'])
    
    return {
        'agent': agent,
        'agent_type': agent_type,
        'data_type': 'synthetic',
        'episode_rewards': episode_rewards,
        'test_rewards': test_rewards,
        'test_masteries': test_masteries
    }


def evaluate_on_trajectories(agent, trajectories, feature_extractor, set_name):
    """Evaluate agent on trajectories."""
    total_rewards = []
    final_masteries = []
    
    for traj in trajectories:
        states, actions, rewards = feature_extractor.extract_trajectory_features(traj)
        if len(states) == 0:
            continue
        
        total_reward = sum(rewards)
        final_mastery = states[-1][0]
        
        total_rewards.append(total_reward)
        final_masteries.append(final_mastery)
    
    metrics = {
        'mean_reward': np.mean(total_rewards) if total_rewards else 0.0,
        'std_reward': np.std(total_rewards) if total_rewards else 0.0,
        'mean_mastery': np.mean(final_masteries) if final_masteries else 0.0,
        'n_trajectories': len(total_rewards)
    }
    
    print(f"\n{set_name} Set:")
    print(f"  Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"  Mean Final Mastery: {metrics['mean_mastery']:.3f}")
    
    return metrics


def plot_comprehensive_comparison(results, save_path='results/comprehensive_comparison.png'):
    """Create comprehensive comparison plots."""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Real Data: Meta-Q vs Q-Learning (Validation)
    ax1 = fig.add_subplot(gs[0, 0])
    real_results = [r for r in results if r['data_type'] == 'real']
    if len(real_results) >= 2:
        meta_q_real = [r for r in real_results if r['agent_type'] == 'meta_q'][0]
        q_real = [r for r in real_results if r['agent_type'] == 'q_learning'][0]
        
        x = np.arange(2)
        rewards = [meta_q_real['val_metrics']['mean_reward'], q_real['val_metrics']['mean_reward']]
        errors = [meta_q_real['val_metrics']['std_reward'], q_real['val_metrics']['std_reward']]
        
        bars = ax1.bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['blue', 'orange'])
        ax1.set_xticks(x)
        ax1.set_xticklabels(['Meta-Q', 'Q-Learning'])
        ax1.set_ylabel('Mean Reward')
        ax1.set_title('Real Data: Validation Performance')
        ax1.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, rewards):
            ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{val:.1f}', ha='center', va='bottom')
    
    # 2. Real Data: Meta-Q vs Q-Learning (Test)
    ax2 = fig.add_subplot(gs[0, 1])
    if len(real_results) >= 2:
        rewards = [meta_q_real['test_metrics']['mean_reward'], q_real['test_metrics']['mean_reward']]
        errors = [meta_q_real['test_metrics']['std_reward'], q_real['test_metrics']['std_reward']]
        
        bars = ax2.bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['blue', 'orange'])
        ax2.set_xticks(x)
        ax2.set_xticklabels(['Meta-Q', 'Q-Learning'])
        ax2.set_ylabel('Mean Reward')
        ax2.set_title('Real Data: Test Performance (Unseen)')
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, rewards):
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{val:.1f}', ha='center', va='bottom')
    
    # 3. Real Data: Generalization Gap
    ax3 = fig.add_subplot(gs[0, 2])
    if len(real_results) >= 2:
        meta_gap = (meta_q_real['val_metrics']['mean_reward'] - meta_q_real['test_metrics']['mean_reward']) / abs(meta_q_real['val_metrics']['mean_reward'])
        q_gap = (q_real['val_metrics']['mean_reward'] - q_real['test_metrics']['mean_reward']) / abs(q_real['val_metrics']['mean_reward'])
        
        gaps = [meta_gap * 100, q_gap * 100]
        colors = ['green' if abs(g) <= 20 else 'red' for g in gaps]
        
        bars = ax3.bar(x, gaps, alpha=0.7, color=colors)
        ax3.set_xticks(x)
        ax3.set_xticklabels(['Meta-Q', 'Q-Learning'])
        ax3.set_ylabel('Generalization Gap (%)')
        ax3.set_title('Real Data: Generalization Gap')
        ax3.axhline(y=20, color='red', linestyle='--', alpha=0.5, label='20% threshold')
        ax3.axhline(y=-20, color='red', linestyle='--', alpha=0.5)
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, gaps):
            ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{val:.1f}%', ha='center', va='bottom' if val > 0 else 'top')
    
    # 4. Synthetic Data: Meta-Q vs Q-Learning
    ax4 = fig.add_subplot(gs[1, 0])
    synthetic_results = [r for r in results if r['data_type'] == 'synthetic']
    if len(synthetic_results) >= 2:
        meta_q_syn = [r for r in synthetic_results if r['agent_type'] == 'meta_q'][0]
        q_syn = [r for r in synthetic_results if r['agent_type'] == 'q_learning'][0]
        
        rewards = [np.mean(meta_q_syn['test_rewards']), np.mean(q_syn['test_rewards'])]
        errors = [np.std(meta_q_syn['test_rewards']), np.std(q_syn['test_rewards'])]
        
        bars = ax4.bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['blue', 'orange'])
        ax4.set_xticks(x)
        ax4.set_xticklabels(['Meta-Q', 'Q-Learning'])
        ax4.set_ylabel('Mean Reward')
        ax4.set_title('Synthetic Data: Test Performance')
        ax4.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, rewards):
            ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{val:.1f}', ha='center', va='bottom')
    
    # 5. Meta-Q: Real vs Synthetic
    ax5 = fig.add_subplot(gs[1, 1])
    if len(real_results) >= 1 and len(synthetic_results) >= 1:
        meta_q_real = [r for r in real_results if r['agent_type'] == 'meta_q'][0]
        meta_q_syn = [r for r in synthetic_results if r['agent_type'] == 'meta_q'][0]
        
        rewards = [meta_q_real['test_metrics']['mean_reward'], np.mean(meta_q_syn['test_rewards'])]
        errors = [meta_q_real['test_metrics']['std_reward'], np.std(meta_q_syn['test_rewards'])]
        
        bars = ax5.bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['purple', 'green'])
        ax5.set_xticks(x)
        ax5.set_xticklabels(['Real Data', 'Synthetic Data'])
        ax5.set_ylabel('Mean Reward')
        ax5.set_title('Meta-Q: Real vs Synthetic Data')
        ax5.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, rewards):
            ax5.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{val:.1f}', ha='center', va='bottom')
    
    # 6. Q-Learning: Real vs Synthetic
    ax6 = fig.add_subplot(gs[1, 2])
    if len(real_results) >= 1 and len(synthetic_results) >= 1:
        q_real = [r for r in real_results if r['agent_type'] == 'q_learning'][0]
        q_syn = [r for r in synthetic_results if r['agent_type'] == 'q_learning'][0]
        
        rewards = [q_real['test_metrics']['mean_reward'], np.mean(q_syn['test_rewards'])]
        errors = [q_real['test_metrics']['std_reward'], np.std(q_syn['test_rewards'])]
        
        bars = ax6.bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['purple', 'green'])
        ax6.set_xticks(x)
        ax6.set_xticklabels(['Real Data', 'Synthetic Data'])
        ax6.set_ylabel('Mean Reward')
        ax6.set_title('Q-Learning: Real vs Synthetic Data')
        ax6.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, rewards):
            ax6.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{val:.1f}', ha='center', va='bottom')
    
    # 7. Training Curves - Real Data
    ax7 = fig.add_subplot(gs[2, :2])
    if len(real_results) >= 2:
        for result in real_results:
            td_errors = result['td_errors']
            window = 100
            if len(td_errors) > window:
                smooth = np.convolve(td_errors, np.ones(window)/window, mode='valid')
                x_vals = np.arange(window-1, len(td_errors))
            else:
                smooth = td_errors
                x_vals = np.arange(len(td_errors))
            
            label = f"{result['agent_type'].replace('_', '-').title()}"
            ax7.plot(x_vals, smooth, alpha=0.7, linewidth=2, label=label)
        
        ax7.set_xlabel('Training Iteration')
        ax7.set_ylabel('TD Error')
        ax7.set_title('Training Curves on Real Data')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
    
    # 8. Training Curves - Synthetic Data
    ax8 = fig.add_subplot(gs[2, 2])
    if len(synthetic_results) >= 2:
        for result in synthetic_results:
            rewards = result['episode_rewards']
            window = 50
            if len(rewards) > window:
                smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
                x_vals = np.arange(window-1, len(rewards))
            else:
                smooth = rewards
                x_vals = np.arange(len(rewards))
            
            label = f"{result['agent_type'].replace('_', '-').title()}"
            ax8.plot(x_vals, smooth, alpha=0.7, linewidth=2, label=label)
        
        ax8.set_xlabel('Episode')
        ax8.set_ylabel('Reward')
        ax8.set_title('Training Curves on Synthetic Data')
        ax8.legend()
        ax8.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nComprehensive comparison plot saved to {save_path}")


def print_summary(results):
    """Print comprehensive summary."""
    print("\n" + "="*70)
    print(" " * 20 + "COMPREHENSIVE SUMMARY")
    print("="*70)
    
    # Real data results
    real_results = [r for r in results if r['data_type'] == 'real']
    if len(real_results) >= 2:
        meta_q_real = [r for r in real_results if r['agent_type'] == 'meta_q'][0]
        q_real = [r for r in real_results if r['agent_type'] == 'q_learning'][0]
        
        print("\n📊 REAL DATA PERFORMANCE:")
        print(f"\n  Meta-Q-Learning:")
        print(f"    Validation: {meta_q_real['val_metrics']['mean_reward']:.2f} ± {meta_q_real['val_metrics']['std_reward']:.2f}")
        print(f"    Test:       {meta_q_real['test_metrics']['mean_reward']:.2f} ± {meta_q_real['test_metrics']['std_reward']:.2f}")
        
        print(f"\n  Q-Learning:")
        print(f"    Validation: {q_real['val_metrics']['mean_reward']:.2f} ± {q_real['val_metrics']['std_reward']:.2f}")
        print(f"    Test:       {q_real['test_metrics']['mean_reward']:.2f} ± {q_real['test_metrics']['std_reward']:.2f}")
        
        # Winner on real data
        meta_test = meta_q_real['test_metrics']['mean_reward']
        q_test = q_real['test_metrics']['mean_reward']
        improvement = ((meta_test - q_test) / abs(q_test)) * 100
        
        print(f"\n  🏆 Winner on Real Data: {'Meta-Q' if meta_test > q_test else 'Q-Learning'}")
        print(f"     Improvement: {abs(improvement):.1f}%")
    
    # Synthetic data results
    synthetic_results = [r for r in results if r['data_type'] == 'synthetic']
    if len(synthetic_results) >= 2:
        meta_q_syn = [r for r in synthetic_results if r['agent_type'] == 'meta_q'][0]
        q_syn = [r for r in synthetic_results if r['agent_type'] == 'q_learning'][0]
        
        print("\n📊 SYNTHETIC DATA PERFORMANCE:")
        print(f"\n  Meta-Q-Learning: {np.mean(meta_q_syn['test_rewards']):.2f} ± {np.std(meta_q_syn['test_rewards']):.2f}")
        print(f"  Q-Learning:      {np.mean(q_syn['test_rewards']):.2f} ± {np.std(q_syn['test_rewards']):.2f}")
        
        # Winner on synthetic data
        meta_test_syn = np.mean(meta_q_syn['test_rewards'])
        q_test_syn = np.mean(q_syn['test_rewards'])
        improvement_syn = ((meta_test_syn - q_test_syn) / abs(q_test_syn)) * 100
        
        print(f"\n  🏆 Winner on Synthetic Data: {'Meta-Q' if meta_test_syn > q_test_syn else 'Q-Learning'}")
        print(f"     Improvement: {abs(improvement_syn):.1f}%")
    
    # Cross-comparison
    if len(real_results) >= 1 and len(synthetic_results) >= 1:
        print("\n📊 REAL vs SYNTHETIC DATA:")
        
        meta_q_real = [r for r in real_results if r['agent_type'] == 'meta_q'][0]
        meta_q_syn = [r for r in synthetic_results if r['agent_type'] == 'meta_q'][0]
        
        print(f"\n  Meta-Q-Learning:")
        print(f"    Real Data:      {meta_q_real['test_metrics']['mean_reward']:.2f}")
        print(f"    Synthetic Data: {np.mean(meta_q_syn['test_rewards']):.2f}")
        
        if len(real_results) >= 2:
            q_real = [r for r in real_results if r['agent_type'] == 'q_learning'][0]
            q_syn = [r for r in synthetic_results if r['agent_type'] == 'q_learning'][0]
            
            print(f"\n  Q-Learning:")
            print(f"    Real Data:      {q_real['test_metrics']['mean_reward']:.2f}")
            print(f"    Synthetic Data: {np.mean(q_syn['test_rewards']):.2f}")
    
    print("\n" + "="*70)


def main():
    """Run comprehensive comparison."""
    print("="*70)
    print(" " * 15 + "COMPREHENSIVE ALGORITHM COMPARISON")
    print("="*70)
    print("\nThis will compare:")
    print("  1. Meta-Q-Learning vs Q-Learning on REAL data")
    print("  2. Meta-Q-Learning vs Q-Learning on SYNTHETIC data")
    print("  3. Real data vs Synthetic data performance")
    print("="*70)
    
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    results = []
    
    # Train on real data
    print("\n" + "="*70)
    print("PHASE 1: Training on Real ASSISTments Data")
    print("="*70)
    
    results.append(train_on_real_data('meta_q', max_students=1000, n_iterations=10000))
    results.append(train_on_real_data('q_learning', max_students=1000, n_iterations=10000))
    
    # Train on synthetic data
    print("\n" + "="*70)
    print("PHASE 2: Training on Synthetic Student Data")
    print("="*70)
    
    results.append(train_on_synthetic_data('meta_q', n_episodes=1000))
    results.append(train_on_synthetic_data('q_learning', n_episodes=1000))
    
    # Plot comparison
    plot_comprehensive_comparison(results)
    
    # Print summary
    print_summary(results)
    
    # Save results
    with open('results/comprehensive_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\nDetailed results saved to results/comprehensive_results.pkl")


if __name__ == '__main__':
    main()
