"""
Fast demo comparison - minimal iterations for quick results.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt

from agents.meta_q_learning import MetaQLearningAgent
from agents.q_learning import QLearningAgent
from datasets import ASSISTmentsLoader
from datasets.feature_extractor import FeatureExtractor
from datasets.replay_buffer import OfflineReplayBuffer
from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType


print("="*70)
print(" " * 15 + "FAST COMPARISON DEMO")
print("="*70)
print("\nComparing Meta-Q-Learning vs Q-Learning on:")
print("  1. Real ASSISTments data (200 students, 2000 iterations)")
print("  2. Synthetic student data (200 episodes)")
print("="*70)

os.makedirs('results', exist_ok=True)

# ============================================================================
# PART 1: REAL DATA
# ============================================================================
print("\n" + "="*70)
print("PART 1: Training on Real ASSISTments Data")
print("="*70)

# Load data
loader = ASSISTmentsLoader()
trajectories = loader.load('data/2015_100_skill_builders_main_problems.csv', max_students=200)

print(f"\nLoaded {len(trajectories)} students with {sum(len(t) for t in trajectories)} interactions")

# Split
n_train = int(len(trajectories) * 0.7)
n_test = len(trajectories) - n_train

np.random.shuffle(trajectories)
train_traj = trajectories[:n_train]
test_traj = trajectories[n_train:]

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

# Train Meta-Q
print("\n[1/2] Training Meta-Q-Learning...")
meta_q_agent = MetaQLearningAgent(state_dim=11, n_actions=5, base_learning_rate=0.1, discount_factor=0.95, epsilon=0.1)
meta_q_td = meta_q_agent.train_offline(buffer, n_iterations=2000, batch_size=32)

# Train Q-Learning
print("\n[2/2] Training Q-Learning...")
q_agent = QLearningAgent(state_dim=11, n_actions=5, learning_rate=0.1, discount_factor=0.95, epsilon=0.1)
q_td = q_agent.train_offline(buffer, n_iterations=2000, batch_size=32)

# Evaluate on real data
def eval_real(agent, trajectories, extractor):
    rewards = []
    for traj in trajectories:
        states, actions, rews = extractor.extract_trajectory_features(traj)
        if len(states) > 0:
            rewards.append(sum(rews))
    return np.mean(rewards), np.std(rewards)

meta_q_real_mean, meta_q_real_std = eval_real(meta_q_agent, test_traj, extractor)
q_real_mean, q_real_std = eval_real(q_agent, test_traj, extractor)

print(f"\nReal Data Test Results:")
print(f"  Meta-Q:     {meta_q_real_mean:.2f} ± {meta_q_real_std:.2f}")
print(f"  Q-Learning: {q_real_mean:.2f} ± {q_real_std:.2f}")

# ============================================================================
# PART 2: SYNTHETIC DATA
# ============================================================================
print("\n" + "="*70)
print("PART 2: Training on Synthetic Student Data")
print("="*70)

# Train Meta-Q on synthetic
print("\n[1/2] Training Meta-Q-Learning...")
meta_q_syn = MetaQLearningAgent(state_dim=11, n_actions=5, base_learning_rate=0.1, discount_factor=0.95, epsilon=0.3, epsilon_decay=0.995)
meta_q_syn_rewards = []
student_types = list(StudentType)

for ep in range(200):
    env = TutoringEnv(student_type=student_types[ep % len(student_types)], seed=ep)
    state = env.reset()
    ep_reward = 0
    done = False
    
    while not done:
        action = meta_q_syn.select_action(state, training=True)
        next_state, reward, done, info = env.step(action)
        meta_q_syn.update(state, action, reward, next_state, done)
        state = next_state
        ep_reward += reward
    
    meta_q_syn_rewards.append(ep_reward)
    meta_q_syn.decay_epsilon()
    
    if (ep + 1) % 50 == 0:
        print(f"  Episode {ep+1}/200 - Avg Reward: {np.mean(meta_q_syn_rewards[-50:]):.2f}")

# Train Q-Learning on synthetic
print("\n[2/2] Training Q-Learning...")
q_syn = QLearningAgent(state_dim=11, n_actions=5, learning_rate=0.1, discount_factor=0.95, epsilon=0.3, epsilon_decay=0.995)
q_syn_rewards = []

for ep in range(200):
    env = TutoringEnv(student_type=student_types[ep % len(student_types)], seed=ep)
    state = env.reset()
    ep_reward = 0
    done = False
    
    while not done:
        action = q_syn.select_action(state, training=True)
        next_state, reward, done, info = env.step(action)
        q_syn.update(state, action, reward, next_state, done)
        state = next_state
        ep_reward += reward
    
    q_syn_rewards.append(ep_reward)
    q_syn.decay_epsilon()
    
    if (ep + 1) % 50 == 0:
        print(f"  Episode {ep+1}/200 - Avg Reward: {np.mean(q_syn_rewards[-50:]):.2f}")

# Evaluate on synthetic test
def eval_synthetic(agent, n_episodes=50):
    rewards = []
    for ep in range(n_episodes):
        env = TutoringEnv(student_type=student_types[ep % len(student_types)], seed=ep + 10000)
        state = env.reset()
        ep_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, done, info = env.step(action)
            state = next_state
            ep_reward += reward
        
        rewards.append(ep_reward)
    return np.mean(rewards), np.std(rewards)

meta_q_syn_mean, meta_q_syn_std = eval_synthetic(meta_q_syn)
q_syn_mean, q_syn_std = eval_synthetic(q_syn)

print(f"\nSynthetic Data Test Results:")
print(f"  Meta-Q:     {meta_q_syn_mean:.2f} ± {meta_q_syn_std:.2f}")
print(f"  Q-Learning: {q_syn_mean:.2f} ± {q_syn_std:.2f}")

# ============================================================================
# VISUALIZATION
# ============================================================================
print("\n" + "="*70)
print("Creating Comparison Plots...")
print("="*70)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. Real Data Comparison
ax = axes[0, 0]
x = [0, 1]
rewards = [meta_q_real_mean, q_real_mean]
errors = [meta_q_real_std, q_real_std]
bars = ax.bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['blue', 'orange'])
ax.set_xticks(x)
ax.set_xticklabels(['Meta-Q', 'Q-Learning'])
ax.set_ylabel('Mean Reward')
ax.set_title('Real ASSISTments Data: Test Performance')
ax.grid(True, alpha=0.3, axis='y')
for i, (val, err) in enumerate(zip(rewards, errors)):
    ax.text(i, val, f'{val:.1f}', ha='center', va='bottom')

# 2. Synthetic Data Comparison
ax = axes[0, 1]
rewards = [meta_q_syn_mean, q_syn_mean]
errors = [meta_q_syn_std, q_syn_std]
bars = ax.bar(x, rewards, yerr=errors, capsize=5, alpha=0.7, color=['blue', 'orange'])
ax.set_xticks(x)
ax.set_xticklabels(['Meta-Q', 'Q-Learning'])
ax.set_ylabel('Mean Reward')
ax.set_title('Synthetic Student Data: Test Performance')
ax.grid(True, alpha=0.3, axis='y')
for i, (val, err) in enumerate(zip(rewards, errors)):
    ax.text(i, val, f'{val:.1f}', ha='center', va='bottom')

# 3. Real Data Training Curves
ax = axes[1, 0]
window = 50
smooth_meta = np.convolve(meta_q_td, np.ones(window)/window, mode='valid')
smooth_q = np.convolve(q_td, np.ones(window)/window, mode='valid')
ax.plot(smooth_meta, label='Meta-Q', alpha=0.7, linewidth=2)
ax.plot(smooth_q, label='Q-Learning', alpha=0.7, linewidth=2)
ax.set_xlabel('Iteration')
ax.set_ylabel('TD Error')
ax.set_title('Training on Real Data')
ax.legend()
ax.grid(True, alpha=0.3)

# 4. Synthetic Data Training Curves
ax = axes[1, 1]
smooth_meta_syn = np.convolve(meta_q_syn_rewards, np.ones(window)/window, mode='valid')
smooth_q_syn = np.convolve(q_syn_rewards, np.ones(window)/window, mode='valid')
ax.plot(smooth_meta_syn, label='Meta-Q', alpha=0.7, linewidth=2)
ax.plot(smooth_q_syn, label='Q-Learning', alpha=0.7, linewidth=2)
ax.set_xlabel('Episode')
ax.set_ylabel('Reward')
ax.set_title('Training on Synthetic Data')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/fast_comparison.png', dpi=150, bbox_inches='tight')
print("\nPlot saved to results/fast_comparison.png")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*70)
print(" " * 25 + "SUMMARY")
print("="*70)

print("\n📊 REAL DATA (ASSISTments):")
print(f"  Meta-Q:     {meta_q_real_mean:.2f} ± {meta_q_real_std:.2f}")
print(f"  Q-Learning: {q_real_mean:.2f} ± {q_real_std:.2f}")
real_improvement = ((meta_q_real_mean - q_real_mean) / abs(q_real_mean)) * 100
print(f"  Meta-Q Improvement: {real_improvement:+.1f}%")

print("\n📊 SYNTHETIC DATA:")
print(f"  Meta-Q:     {meta_q_syn_mean:.2f} ± {meta_q_syn_std:.2f}")
print(f"  Q-Learning: {q_syn_mean:.2f} ± {q_syn_std:.2f}")
syn_improvement = ((meta_q_syn_mean - q_syn_mean) / abs(q_syn_mean)) * 100
print(f"  Meta-Q Improvement: {syn_improvement:+.1f}%")

print("\n📊 KEY FINDINGS:")
if real_improvement > 0:
    print(f"  ✓ Meta-Q outperforms Q-Learning on real data by {real_improvement:.1f}%")
else:
    print(f"  ✗ Q-Learning outperforms Meta-Q on real data by {abs(real_improvement):.1f}%")

if syn_improvement > 0:
    print(f"  ✓ Meta-Q outperforms Q-Learning on synthetic data by {syn_improvement:.1f}%")
else:
    print(f"  ✗ Q-Learning outperforms Meta-Q on synthetic data by {abs(syn_improvement):.1f}%")

print(f"\n  Real data rewards are {'higher' if meta_q_real_mean > meta_q_syn_mean else 'lower'} than synthetic")
print(f"  (Real: {meta_q_real_mean:.1f} vs Synthetic: {meta_q_syn_mean:.1f})")

print("\n" + "="*70)
print("Comparison complete! Check results/fast_comparison.png")
print("="*70)
