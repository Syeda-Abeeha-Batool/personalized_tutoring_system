"""Quick test to verify basic functionality."""

import sys
import os
sys.path.append('.')

from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType
from agents.q_learning import QLearningAgent
from agents.meta_q_learning import MetaQLearningAgent

print("Testing basic functionality...")

# Test environment
print("\n1. Testing TutoringEnv...")
env = TutoringEnv(student_type=StudentType.FAST_LEARNER)
state = env.reset()
print(f"   ✓ Environment initialized. State shape: {state.shape}")

action = 1
next_state, reward, done, info = env.step(action)
print(f"   ✓ Step successful. Reward: {reward:.2f}, Mastery: {info['mastery']:.3f}")

# Test Q-learning agent
print("\n2. Testing QLearningAgent...")
q_agent = QLearningAgent(state_dim=11, n_actions=5)
action = q_agent.select_action(state, training=True)
print(f"   ✓ Agent created. Selected action: {action}")
q_agent.update(state, action, reward, next_state, done)
print(f"   ✓ Q-value updated successfully")

# Test Meta-Q-learning agent
print("\n3. Testing MetaQLearningAgent...")
meta_agent = MetaQLearningAgent(state_dim=11, n_actions=5)
action = meta_agent.select_action(state, training=True)
print(f"   ✓ Agent created. Selected action: {action}")
meta_agent.update(state, action, reward, next_state, done)
print(f"   ✓ Q-value and learning rate updated successfully")

print("\n" + "="*50)
print("All basic tests passed! ✓")
print("="*50)

