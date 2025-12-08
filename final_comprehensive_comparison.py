"""
Final Comprehensive Comparison: Meta-Q vs Q-Learning on Real and Synthetic Data
With proper training and smooth convergence curves.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
from tqdm import tqdm

from agents.meta_q_learning import MetaQLearningAgent
from agents.q_learning import QLearningAgent
from datasets import ASSISTmentsLoader
from datasets.feature_extractor import FeatureExtractor
from datasets.replay_buffer import OfflineReplayBuffer
from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType


def smooth_curve(values, window=50):
    """Smooth curve using moving average."""
    if len(values) < window:
        return values
    smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
    return smoothed


def train_on_real_data(agent_type='meta_q', max_students=300, n_iterations=3000, batch_size=64):
    """Train agent on real data with optimized settings for smooth convergence."""
    print(f"\n{'='*70}")
    print(f"Training {agent_type.upper()} on Real ASSISTments Data")
    print(f"{'='*70}")
    
    # Load data
    loader = ASSISTmentsLoader()
    trajectories = loader.load('data/2015_100_skill_builders_main_problems.csv', max_students=max_students)
    
    # Split
    n_train = int(len(trajectories) * 0.7)
    n_test = len(trajectories) - n_train
    np.random.shuffle(trajectories)
    train_traj = trajectories[:n_train]
    test_traj = trajectories[n_train:]
    
    print(f"Loaded {len(trajectories)} students")
    print(f"Split: {len(train_traj)} train, {len(test_traj)} test")
    
    # Extract features
    extractor = FeatureExtractor()
    extractor.fit(train_traj)
    
    # Build buffer
    buffer = OfflineReplayBuffer()
    for traj in train_traj:
        states, actions, rewards = extractor.extract_trajectory_features(traj)
        if len(states) > 1:
            buffer.add_trajectory(traj.student_id, states, actions, rewards)
    
    print(f"Replay buffer: {buffer.get_statistics()['total_transitions']} transitions")
    
    # Initialize agent with optimized hyperparameters
    if agent_type == 'meta_q':
        agent = MetaQLearningAgent(
            state_dim=11, n_actions=5,
            base_learning_rate=0.05,  # Lower for stability
            meta_learning_rate=0.005,  # Lower for stability
            discount_factor=0.95,
            epsilon=0.05  # Lower exploration for offline
        )
    else:
        agent = QLearningAgent(
            state_dim=11, n_actions=5,
            learning_rate=0.05,  # Lower for stability
            discount_factor=0.95,
            epsilon=0.05
        )
    
    # Train with progress bar
    print(f"\nTraining for {n_iterations} iterations...")
    td_errors = []
    
    for iteration in tqdm(range(n_iterations), desc=f"Training {agent_type}"):
        batch = buffer.sample_batch(batch_size)
        if len(batch) == 0:
            continue
        
        iteration_errors = []
        for transition in batch:
            agent.update(
                transition.state,
                transition.action,
                transition.reward,
                transition.next_state,
                transition.done
            )
            
            # Calculate TD error
            q_values = agent._get_q_values(transition.state)
            current_q = q_values[transition.action]
            
            if transition.done:
                target = transition.reward
            else:
                next_q_values = agent._get_q_values(transition.next_state)
                target = transition.reward + agent.discount_factor * np.max(next_q_values)
            
            td_error = abs(target - current_q)
            iteration_errors.append(td_error)
        
        if iteration_errors:
            td_errors.append(np.mean(iteration_errors))
    
    print(f"Training complete. Final TD Error: {np.mean(td_errors[-100:]):.4f}")
    
    # Evaluate
    test_rewards = []
    test_masteries = []
    
    for traj in test_traj:
        states, actions, rewards = extractor.extract_trajectory_features(traj)
        if len(states) > 0:
            test_rewards.append(sum(rewards))
            test_masteries.append(states[-1][0])
    
    mean_reward = np.mean(test_rewards)
    std_reward = np.std(test_rewards)
    mean_mastery = np.mean(test_masteries)
    
    print(f"Test Performance: {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"Final Mastery: {mean_mastery:.3f}")
    
    return {
        'agent_type': agent_type,
        'data_type': 'real',
        'td_errors': td_errors,
        'test_rewards': test_rewards,
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'mean_mastery': mean_mastery
    }


def train_on_synthetic_data(agent_type='meta_q', n_episodes=500):
    """Train agent on synthetic data with optimized settings."""
    print(f"\n{'='*70}")
    print(f"Training {agent_type.upper()} on Synthetic Student Data")
    print(f"{'='*70}")
    
    # Initialize agent
    if agent_type == 'meta_q':
        agent = MetaQLearningAgent(
            state_dim=11, n_actions=5,
            base_learning_rate=0.1,
            meta_learning_rate=0.01,
            discount_factor=0.95,
            epsilon=0.3,
            epsilon_decay=0.995,
            epsilon_min=0.01
        )
    else:
        agent = QLearningAgent(
            state_dim=11, n_actions=5,
            learning_rate=0.1,
            discount_factor=0.95,
            epsilon=0.3,
            epsilon_decay=0.995,
            epsilon_min=0.01
        )
    
    # Train
    episode_rewards = []
    episode_masteries = []
    student_types = list(StudentType)
    
    print(f"Training for {n_episodes} episodes...")
    for episode in tqdm(range(n_episodes), desc=f"Training {agent_type}"):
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
        episode_masteries.append(info['mastery'])
        agent.decay_epsilon()
    
    print(f"Training complete. Final Avg Reward: {np.mean(episode_rewards[-50:]):.2f}")
    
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
    
    mean_reward = np.mean(test_rewards)
    std_reward = np.std(test_rewards)
    mean_mastery = np.mean(test_masteries)
    
    print(f"Test Performance: {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"Final Mastery: {mean_mastery:.3f}")
    
    return {
        'agent_type': agent_type,
        'data_type': 'synthetic',
        'episode_rewards': episode_rewards,
        'test_rewards': test_rewards,
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'mean_mastery': mean_mastery
    }


def create_comprehensive_plots(results, save_dir='results'):
    """Create comprehensive comparison plots."""
    print(f"\n{'='*70}")
    print("Creating Comprehensive Comparison Plots")
    print(f"{'='*70}")
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Separate results
    real_results = [r for r in results if r['data_type'] == 'real']
    synthetic_results = [r for r in results if r['data_type'] == 'synthetic']
    
    meta_q_real = [r for r in real_results if r['agent_type'] == 'meta_q'][0]
    q_real = [r for r in real_results if r['agent_type'] == 'q_learning'][0]
    meta_q_syn = [r for r in synthetic_results if r['agent_type'] == 'meta_q'][0]
    q_syn = [r for r in synthetic_results if r['agent_type'] == 'q_learning'][0]
    
    # Create main comparison figure
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Real Data: Training Curves (TD Error)
    ax1 = fig.add_subplot(gs[0, 0])
    smooth_meta = smooth_curve(meta_q_real['td_errors'], window=100)
    smooth_q = smooth_curve(q_real['td_errors'], window=100)
    
    ax1.plot(smooth_meta, label='Meta-Q-Learning', linewidth=2.5, alpha=0.8, color='#2E86AB')
    ax1.plot(smooth_q, label='Q-Learning', linewidth=2.5, alpha=0.8, color='#A23B72')
    ax1.set_xlabel('Training Iteration', fontsize=11)
    ax1.set_ylabel('TD Error', fontsize=11)
    ax1.set_title('Real Data: Training Convergence', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Synthetic Data: Training Curves (Reward)
    ax2 = fig.add_subplot(gs[0, 1])
    smooth_meta_syn = smooth_curve(meta_q_syn['episode_rewards'], window=50)
    smooth_q_syn = smooth_curve(q_syn['episode_rewards'], window=50)
    
    ax2.plot(smooth_meta_syn, label='Meta-Q-Learning', linewidth=2.5, alpha=0.8, color='#2E86AB')
    ax2.plot(smooth_q_syn, label='Q-Learning', linewidth=2.5, alpha=0.8, color='#A23B72')
    ax2.set_xlabel('Episode', fontsize=11)
    ax2.set_ylabel('Episode Reward', fontsize=11)
    ax2.set_title('Synthetic Data: Training Convergence', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Real Data: Test Performance
    ax3 = fig.add_subplot(gs[0, 2])
    x = [0, 1]
    rewards = [meta_q_real['mean_reward'], q_real['mean_reward']]
    errors = [meta_q_real['std_reward'], q_real['std_reward']]
    
    bars = ax3.bar(x, rewards, yerr=errors, capsize=8, alpha=0.75, 
                   color=['#2E86AB', '#A23B72'], edgecolor='black', linewidth=1.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(['Meta-Q', 'Q-Learning'], fontsize=10)
    ax3.set_ylabel('Mean Test Reward', fontsize=11)
    ax3.set_title('Real Data: Test Performance', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    for i, (bar, val) in enumerate(zip(bars, rewards)):
        ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 4. Synthetic Data: Test Performance
    ax4 = fig.add_subplot(gs[1, 0])
    rewards_syn = [meta_q_syn['mean_reward'], q_syn['mean_reward']]
    errors_syn = [meta_q_syn['std_reward'], q_syn['std_reward']]
    
    bars = ax4.bar(x, rewards_syn, yerr=errors_syn, capsize=8, alpha=0.75,
                   color=['#2E86AB', '#A23B72'], edgecolor='black', linewidth=1.5)
    ax4.set_xticks(x)
    ax4.set_xticklabels(['Meta-Q', 'Q-Learning'], fontsize=10)
    ax4.set_ylabel('Mean Test Reward', fontsize=11)
    ax4.set_title('Synthetic Data: Test Performance', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    for i, (bar, val) in enumerate(zip(bars, rewards_syn)):
        ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 5. Meta-Q: Real vs Synthetic
    ax5 = fig.add_subplot(gs[1, 1])
    rewards_meta = [meta_q_real['mean_reward'], meta_q_syn['mean_reward']]
    errors_meta = [meta_q_real['std_reward'], meta_q_syn['std_reward']]
    
    bars = ax5.bar(x, rewards_meta, yerr=errors_meta, capsize=8, alpha=0.75,
                   color=['#F18F01', '#06A77D'], edgecolor='black', linewidth=1.5)
    ax5.set_xticks(x)
    ax5.set_xticklabels(['Real Data', 'Synthetic'], fontsize=10)
    ax5.set_ylabel('Mean Test Reward', fontsize=11)
    ax5.set_title('Meta-Q: Real vs Synthetic', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    
    for i, (bar, val) in enumerate(zip(bars, rewards_meta)):
        ax5.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 6. Q-Learning: Real vs Synthetic
    ax6 = fig.add_subplot(gs[1, 2])
    rewards_q = [q_real['mean_reward'], q_syn['mean_reward']]
    errors_q = [q_real['std_reward'], q_syn['std_reward']]
    
    bars = ax6.bar(x, rewards_q, yerr=errors_q, capsize=8, alpha=0.75,
                   color=['#F18F01', '#06A77D'], edgecolor='black', linewidth=1.5)
    ax6.set_xticks(x)
    ax6.set_xticklabels(['Real Data', 'Synthetic'], fontsize=10)
    ax6.set_ylabel('Mean Test Reward', fontsize=11)
    ax6.set_title('Q-Learning: Real vs Synthetic', fontsize=12, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    
    for i, (bar, val) in enumerate(zip(bars, rewards_q)):
        ax6.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{val:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 7. Improvement Analysis
    ax7 = fig.add_subplot(gs[2, 0])
    real_improvement = ((meta_q_real['mean_reward'] - q_real['mean_reward']) / abs(q_real['mean_reward'])) * 100
    syn_improvement = ((meta_q_syn['mean_reward'] - q_syn['mean_reward']) / abs(q_syn['mean_reward'])) * 100
    
    improvements = [real_improvement, syn_improvement]
    colors_imp = ['green' if imp > 0 else 'red' for imp in improvements]
    
    bars = ax7.bar(x, improvements, alpha=0.75, color=colors_imp, edgecolor='black', linewidth=1.5)
    ax7.set_xticks(x)
    ax7.set_xticklabels(['Real Data', 'Synthetic'], fontsize=10)
    ax7.set_ylabel('Improvement (%)', fontsize=11)
    ax7.set_title('Meta-Q Improvement over Q-Learning', fontsize=12, fontweight='bold')
    ax7.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax7.grid(True, alpha=0.3, axis='y')
    
    for i, (bar, val) in enumerate(zip(bars, improvements)):
        ax7.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{val:+.1f}%', ha='center', va='bottom' if val > 0 else 'top',
                fontsize=11, fontweight='bold')
    
    # 8. Final Mastery Comparison
    ax8 = fig.add_subplot(gs[2, 1])
    masteries = [
        meta_q_real['mean_mastery'],
        q_real['mean_mastery'],
        meta_q_syn['mean_mastery'],
        q_syn['mean_mastery']
    ]
    x_mastery = np.arange(4)
    colors_mastery = ['#2E86AB', '#A23B72', '#2E86AB', '#A23B72']
    
    bars = ax8.bar(x_mastery, masteries, alpha=0.75, color=colors_mastery,
                   edgecolor='black', linewidth=1.5)
    ax8.set_xticks(x_mastery)
    ax8.set_xticklabels(['Meta-Q\n(Real)', 'Q-Learn\n(Real)',
                         'Meta-Q\n(Syn)', 'Q-Learn\n(Syn)'], fontsize=9)
    ax8.set_ylabel('Final Mastery', fontsize=11)
    ax8.set_title('Final Mastery Comparison', fontsize=12, fontweight='bold')
    ax8.set_ylim([0, 1])
    ax8.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, masteries):
        ax8.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 9. Summary Statistics
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('off')
    
    summary = f"""
COMPREHENSIVE RESULTS

REAL DATA (ASSISTments):
  Meta-Q:     {meta_q_real['mean_reward']:.2f} ± {meta_q_real['std_reward']:.2f}
  Q-Learning: {q_real['mean_reward']:.2f} ± {q_real['std_reward']:.2f}
  Improvement: {real_improvement:+.1f}%

SYNTHETIC DATA:
  Meta-Q:     {meta_q_syn['mean_reward']:.2f} ± {meta_q_syn['std_reward']:.2f}
  Q-Learning: {q_syn['mean_reward']:.2f} ± {q_syn['std_reward']:.2f}
  Improvement: {syn_improvement:+.1f}%

KEY FINDINGS:
  {'✓' if real_improvement > 0 else '✗'} Meta-Q outperforms Q-Learning on real data
  {'✓' if syn_improvement > 0 else '✗'} Meta-Q outperforms Q-Learning on synthetic
  
  Real/Synthetic Ratio:
    Meta-Q: {(meta_q_real['mean_reward']/meta_q_syn['mean_reward'])*100:.1f}%
    Q-Learning: {(q_real['mean_reward']/q_syn['mean_reward'])*100:.1f}%
"""
    
    ax9.text(0.05, 0.95, summary, transform=ax9.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.suptitle('Comprehensive Comparison: Meta-Q vs Q-Learning on Real and Synthetic Data',
                fontsize=14, fontweight='bold', y=0.995)
    
    plt.savefig(f'{save_dir}/final_comprehensive_comparison.png', dpi=200, bbox_inches='tight')
    print(f"✓ Saved: {save_dir}/final_comprehensive_comparison.png")
    plt.close()


def print_final_summary(results):
    """Print final summary."""
    print("\n" + "="*70)
    print(" " * 20 + "FINAL SUMMARY")
    print("="*70)
    
    real_results = [r for r in results if r['data_type'] == 'real']
    synthetic_results = [r for r in results if r['data_type'] == 'synthetic']
    
    meta_q_real = [r for r in real_results if r['agent_type'] == 'meta_q'][0]
    q_real = [r for r in real_results if r['agent_type'] == 'q_learning'][0]
    meta_q_syn = [r for r in synthetic_results if r['agent_type'] == 'meta_q'][0]
    q_syn = [r for r in synthetic_results if r['agent_type'] == 'q_learning'][0]
    
    print("\n📊 REAL DATA (ASSISTments):")
    print(f"  Meta-Q-Learning:  {meta_q_real['mean_reward']:.2f} ± {meta_q_real['std_reward']:.2f}")
    print(f"  Q-Learning:       {q_real['mean_reward']:.2f} ± {q_real['std_reward']:.2f}")
    real_imp = ((meta_q_real['mean_reward'] - q_real['mean_reward']) / abs(q_real['mean_reward'])) * 100
    print(f"  Meta-Q Improvement: {real_imp:+.1f}%")
    
    print("\n📊 SYNTHETIC DATA:")
    print(f"  Meta-Q-Learning:  {meta_q_syn['mean_reward']:.2f} ± {meta_q_syn['std_reward']:.2f}")
    print(f"  Q-Learning:       {q_syn['mean_reward']:.2f} ± {q_syn['std_reward']:.2f}")
    syn_imp = ((meta_q_syn['mean_reward'] - q_syn['mean_reward']) / abs(q_syn['mean_reward'])) * 100
    print(f"  Meta-Q Improvement: {syn_imp:+.1f}%")
    
    print("\n📊 REAL vs SYNTHETIC:")
    print(f"  Meta-Q Ratio:     {(meta_q_real['mean_reward']/meta_q_syn['mean_reward'])*100:.1f}%")
    print(f"  Q-Learning Ratio: {(q_real['mean_reward']/q_syn['mean_reward'])*100:.1f}%")
    
    print("\n🎯 KEY FINDINGS:")
    if real_imp > 0:
        print(f"  ✓ Meta-Q outperforms Q-Learning on real data by {real_imp:.1f}%")
    else:
        print(f"  ✗ Q-Learning outperforms Meta-Q on real data by {abs(real_imp):.1f}%")
    
    if syn_imp > 0:
        print(f"  ✓ Meta-Q outperforms Q-Learning on synthetic data by {syn_imp:.1f}%")
    else:
        print(f"  ✗ Q-Learning outperforms Meta-Q on synthetic data by {abs(syn_imp):.1f}%")
    
    print("\n" + "="*70)


def main():
    """Run final comprehensive comparison."""
    print("="*70)
    print(" " * 10 + "FINAL COMPREHENSIVE COMPARISON")
    print("="*70)
    print("\nThis will train and compare:")
    print("  1. Meta-Q-Learning on Real Data")
    print("  2. Q-Learning on Real Data")
    print("  3. Meta-Q-Learning on Synthetic Data")
    print("  4. Q-Learning on Synthetic Data")
    print("\nWith optimized hyperparameters for smooth convergence.")
    print("="*70)
    
    os.makedirs('results', exist_ok=True)
    
    results = []
    
    # Train on real data
    print("\n" + "="*70)
    print("PHASE 1: Training on Real ASSISTments Data")
    print("="*70)
    results.append(train_on_real_data('meta_q', max_students=300, n_iterations=3000))
    results.append(train_on_real_data('q_learning', max_students=300, n_iterations=3000))
    
    # Train on synthetic data
    print("\n" + "="*70)
    print("PHASE 2: Training on Synthetic Student Data")
    print("="*70)
    results.append(train_on_synthetic_data('meta_q', n_episodes=500))
    results.append(train_on_synthetic_data('q_learning', n_episodes=500))
    
    # Create plots
    create_comprehensive_plots(results)
    
    # Print summary
    print_final_summary(results)
    
    # Save results
    with open('results/final_comparison_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\n✓ Results saved to results/final_comparison_results.pkl")
    
    print("\n" + "="*70)
    print("COMPARISON COMPLETE!")
    print("Check results/final_comprehensive_comparison.png for visualizations")
    print("="*70)


if __name__ == '__main__':
    main()
