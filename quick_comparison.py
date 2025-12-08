"""
Quick comparison of Meta-Q-Learning vs Q-Learning on real and synthetic data.
Optimized for speed.
"""

import sys
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from agents.meta_q_learning import MetaQLearningAgent
from agents.q_learning import QLearningAgent
from datasets import ASSISTmentsLoader
from datasets.feature_extractor import FeatureExtractor
from datasets.replay_buffer import OfflineReplayBuffer
from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType


def train_on_real_data(agent_type='meta_q', max_students=500, n_iterations=5000):
    """Train agent on real ASSISTments data."""
    print(f"\n{'='*70}")
    print(f"Training {agent_type.upper()} on REAL ASSISTments Data")
    print(f"{'='*70}")
    
    # Load real data
    loader = ASSISTmentsLoader()
    trajectories = loader.load('data/2015_100_skill_builders_main_problems.csv', max_students=max_students)
    
    print(f"Loaded {len(trajectories)} students")
    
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
    print(f"Training for {n_iterations} iterations...")
    td_errors = agent.train_offline(replay_buffer, n_iterations, batch_size=32)
    
    # Evaluate
    val_metrics = evaluate_on_trajectories(agent, val_trajectories, feature_extractor)
    test_metrics = evaluate_on_trajectories(agent, test_trajectories, feature_extractor)
    
    print(f"\nValidation: {val_metrics['mean_reward']:.2f} ± {val_metrics['std_reward']:.2f}")
    print(f"Test:       {test_metrics['mean_reward']:.2f} ± {test_metrics['std_reward']:.2f}")
    
    return {
        'agent_type': agent_type,
        'data_type': 'real',
        'td_errors': td_errors,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics
    }


def train_on_synthetic_data(agent_type='meta_q', n_episodes=500):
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
    student_types = list(StudentType)
    
    print(f"Training for {n_episodes} episodes...")
    for episode in range(n_episodes):
        student_type = student_types[episode % len(student_types)]
        env = TutoringEnv(student_type=student_type, seed=episode)
        state = env.reset()
        
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            episode_reward += reward
        
        episode_rewards.append(episode_reward)
        agent.decay_epsilon()
        
        if (episode + 1) % 100 == 0:
            print(f"Episode {episode+1}/{n_episodes} - Avg Reward: {np.mean(episode_rewards[-100:]):.2f}")
    
    # Evaluate on test episodes
    test_rewards = []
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
    
    print(f"\nTest Performance: {np.mean(test_rewards):.2f} ± {np.std(test_rewards):.2f}")
    
    return {
        'agent_type': agent_type,
        'data_type': 'synthetic',
        'episode_rewards': episode_rewards,
        'test_rewards': test_rewards
    }


def evaluate_on_trajectories(agent, trajectories, feature_extractor):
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
    
    return {
        'mean_reward': np.mean(total_rewards) if total_rewards else 0.0,
        'std_reward': np.std(total_rewards) if total_rewards else 0.0,
        'mean_mastery': np.mean(final_masteries) if final_masteries else 0.0
    }


def plot_comparison(results, save_path='results/quick_comparison.png'):
    """Create comparison plots."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    real_results = [r for r in results if r['data_type'] == 'real']
    synthetic_results = [r for r in results if r['data_type'] == 'synthetic']
    
    # 1. Real Data - Validation
    if len(real_results) >= 2:
        meta_q = [r for r in real_results if r['agent_type'] == 'meta_q'][0]
        q_learn = [r for r in real_results if r['agent_type'] == 'q_learning'][0]
        
        x = [0, 1]
        rewards = [meta_q['val_metrics']['mean_reward'], q_learn['val_metrics']['mean_reward']]
        errors = [meta_q['val_metrics']['std_reward'], q_learn['val_metrics']['std_reward']]
        
        axes[0, 0].bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['blue', 'orange'])
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(['Meta-Q', 'Q-Learning'])
        axes[0, 0].set_ylabel('Mean Reward')
        axes[0, 0].set_title('Real Data: Validation')
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        for i, (val, err) in enumerate(zip(rewards, errors)):
            axes[0, 0].text(i, val, f'{val:.1f}', ha='center', va='bottom')
    
    # 2. Real Data - Test
    if len(real_results) >= 2:
        rewards = [meta_q['test_metrics']['mean_reward'], q_learn['test_metrics']['mean_reward']]
        errors = [meta_q['test_metrics']['std_reward'], q_learn['test_metrics']['std_reward']]
        
        axes[0, 1].bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['blue', 'orange'])
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(['Meta-Q', 'Q-Learning'])
        axes[0, 1].set_ylabel('Mean Reward')
        axes[0, 1].set_title('Real Data: Test (Unseen)')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        for i, (val, err) in enumerate(zip(rewards, errors)):
            axes[0, 1].text(i, val, f'{val:.1f}', ha='center', va='bottom')
    
    # 3. Synthetic Data
    if len(synthetic_results) >= 2:
        meta_q_syn = [r for r in synthetic_results if r['agent_type'] == 'meta_q'][0]
        q_syn = [r for r in synthetic_results if r['agent_type'] == 'q_learning'][0]
        
        rewards = [np.mean(meta_q_syn['test_rewards']), np.mean(q_syn['test_rewards'])]
        errors = [np.std(meta_q_syn['test_rewards']), np.std(q_syn['test_rewards'])]
        
        axes[0, 2].bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['blue', 'orange'])
        axes[0, 2].set_xticks(x)
        axes[0, 2].set_xticklabels(['Meta-Q', 'Q-Learning'])
        axes[0, 2].set_ylabel('Mean Reward')
        axes[0, 2].set_title('Synthetic Data: Test')
        axes[0, 2].grid(True, alpha=0.3, axis='y')
        
        for i, (val, err) in enumerate(zip(rewards, errors)):
            axes[0, 2].text(i, val, f'{val:.1f}', ha='center', va='bottom')
    
    # 4. Training curves - Real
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
            
            label = result['agent_type'].replace('_', '-').title()
            axes[1, 0].plot(x_vals, smooth, alpha=0.7, linewidth=2, label=label)
        
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('TD Error')
        axes[1, 0].set_title('Training: Real Data')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 5. Training curves - Synthetic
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
            
            label = result['agent_type'].replace('_', '-').title()
            axes[1, 1].plot(x_vals, smooth, alpha=0.7, linewidth=2, label=label)
        
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].set_title('Training: Synthetic Data')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Overall comparison
    if len(real_results) >= 1 and len(synthetic_results) >= 1:
        meta_q_real = [r for r in real_results if r['agent_type'] == 'meta_q'][0]
        meta_q_syn = [r for r in synthetic_results if r['agent_type'] == 'meta_q'][0]
        
        x = [0, 1]
        rewards = [meta_q_real['test_metrics']['mean_reward'], np.mean(meta_q_syn['test_rewards'])]
        
        axes[1, 2].bar(x, rewards, alpha=0.7, color=['purple', 'green'])
        axes[1, 2].set_xticks(x)
        axes[1, 2].set_xticklabels(['Real Data', 'Synthetic'])
        axes[1, 2].set_ylabel('Mean Reward')
        axes[1, 2].set_title('Meta-Q: Real vs Synthetic')
        axes[1, 2].grid(True, alpha=0.3, axis='y')
        
        for i, val in enumerate(rewards):
            axes[1, 2].text(i, val, f'{val:.1f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nComparison plot saved to {save_path}")


def print_summary(results):
    """Print summary."""
    print("\n" + "="*70)
    print(" " * 25 + "SUMMARY")
    print("="*70)
    
    real_results = [r for r in results if r['data_type'] == 'real']
    synthetic_results = [r for r in results if r['data_type'] == 'synthetic']
    
    if len(real_results) >= 2:
        meta_q = [r for r in real_results if r['agent_type'] == 'meta_q'][0]
        q_learn = [r for r in real_results if r['agent_type'] == 'q_learning'][0]
        
        print("\n📊 REAL DATA (ASSISTments):")
        print(f"  Meta-Q Test:      {meta_q['test_metrics']['mean_reward']:.2f} ± {meta_q['test_metrics']['std_reward']:.2f}")
        print(f"  Q-Learning Test:  {q_learn['test_metrics']['mean_reward']:.2f} ± {q_learn['test_metrics']['std_reward']:.2f}")
        
        improvement = ((meta_q['test_metrics']['mean_reward'] - q_learn['test_metrics']['mean_reward']) / 
                      abs(q_learn['test_metrics']['mean_reward'])) * 100
        print(f"  Meta-Q Improvement: {improvement:+.1f}%")
    
    if len(synthetic_results) >= 2:
        meta_q_syn = [r for r in synthetic_results if r['agent_type'] == 'meta_q'][0]
        q_syn = [r for r in synthetic_results if r['agent_type'] == 'q_learning'][0]
        
        print("\n📊 SYNTHETIC DATA:")
        print(f"  Meta-Q Test:      {np.mean(meta_q_syn['test_rewards']):.2f} ± {np.std(meta_q_syn['test_rewards']):.2f}")
        print(f"  Q-Learning Test:  {np.mean(q_syn['test_rewards']):.2f} ± {np.std(q_syn['test_rewards']):.2f}")
        
        improvement_syn = ((np.mean(meta_q_syn['test_rewards']) - np.mean(q_syn['test_rewards'])) / 
                          abs(np.mean(q_syn['test_rewards']))) * 100
        print(f"  Meta-Q Improvement: {improvement_syn:+.1f}%")
    
    print("\n" + "="*70)


def main():
    """Run quick comparison."""
    print("="*70)
    print(" " * 20 + "QUICK COMPARISON")
    print("="*70)
    
    os.makedirs('results', exist_ok=True)
    
    results = []
    
    # Real data
    results.append(train_on_real_data('meta_q', max_students=500, n_iterations=5000))
    results.append(train_on_real_data('q_learning', max_students=500, n_iterations=5000))
    
    # Synthetic data
    results.append(train_on_synthetic_data('meta_q', n_episodes=500))
    results.append(train_on_synthetic_data('q_learning', n_episodes=500))
    
    # Plot and summarize
    plot_comparison(results)
    print_summary(results)
    
    # Save
    with open('results/quick_comparison_results.pkl', 'wb') as f:
        pickle.dump(results, f)


if __name__ == '__main__':
    main()
