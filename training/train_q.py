"""
Training script for baseline Q-learning agent.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType
from agents.q_learning import QLearningAgent
import matplotlib.pyplot as plt
from tqdm import tqdm


def train_q_learning(
    n_episodes: int = 1000,
    n_students_per_type: int = 5,
    save_path: str = 'models/q_learning_agent.pkl',
    plot_path: str = 'results/q_learning_training.png'
):
    """
    Train Q-learning agent on multiple student types.
    
    Args:
        n_episodes: Number of training episodes
        n_students_per_type: Number of students per type to train on
        save_path: Path to save trained agent
        plot_path: Path to save training plot
    """
    print("=" * 60)
    print("Training Baseline Q-Learning Agent")
    print("=" * 60)
    
    # Initialize agent
    state_dim = 11  # From TutoringEnv
    n_actions = 5
    agent = QLearningAgent(
        state_dim=state_dim,
        n_actions=n_actions,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=0.3,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    
    # Training statistics
    episode_rewards = []
    episode_lengths = []
    episode_mastery = []
    
    # Create training students (cycle through types)
    student_types = list(StudentType)
    episode_student_types = []
    
    for episode in tqdm(range(n_episodes), desc="Training"):
        # Select student type for this episode
        student_type_idx = episode % (len(student_types) * n_students_per_type)
        student_type = student_types[student_type_idx // n_students_per_type]
        episode_student_types.append(student_type)
        
        # Create environment
        env = TutoringEnv(student_type=student_type, seed=episode)
        state = env.reset()
        
        episode_reward = 0
        episode_length = 0
        final_mastery = 0
        
        done = False
        while not done:
            # Select action
            action = agent.select_action(state, training=True)
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            # Update agent
            agent.update(state, action, reward, next_state, done)
            
            # Update statistics
            state = next_state
            episode_reward += reward
            episode_length += 1
            final_mastery = info['mastery']
        
        # Record episode statistics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_mastery.append(final_mastery)
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Print progress every 100 episodes
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_length = np.mean(episode_lengths[-100:])
            avg_mastery = np.mean(episode_mastery[-100:])
            print(f"\nEpisode {episode + 1}/{n_episodes}")
            print(f"  Avg Reward (last 100): {avg_reward:.2f}")
            print(f"  Avg Length: {avg_length:.1f}")
            print(f"  Avg Final Mastery: {avg_mastery:.3f}")
            print(f"  Epsilon: {agent.epsilon:.3f}")
    
    # Save agent
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    agent.training_stats = {
        'episodes': n_episodes,
        'total_rewards': episode_rewards,
        'episode_lengths': episode_lengths
    }
    agent.save(save_path)
    print(f"\nAgent saved to {save_path}")
    
    # Plot training curves
    os.makedirs(os.path.dirname(plot_path) if os.path.dirname(plot_path) else '.', exist_ok=True)
    plot_training_curves(episode_rewards, episode_lengths, episode_mastery, plot_path)
    print(f"Training plot saved to {plot_path}")
    
    return agent


def plot_training_curves(rewards, lengths, mastery, save_path):
    """Plot training curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Smooth curves using moving average
    window = 50
    if len(rewards) > window:
        smooth_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
        smooth_lengths = np.convolve(lengths, np.ones(window)/window, mode='valid')
        smooth_mastery = np.convolve(mastery, np.ones(window)/window, mode='valid')
        x = np.arange(window-1, len(rewards))
    else:
        smooth_rewards = rewards
        smooth_lengths = lengths
        smooth_mastery = mastery
        x = np.arange(len(rewards))
    
    # Reward curve
    axes[0].plot(x, smooth_rewards, alpha=0.7, color='blue')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].set_title('Q-Learning: Episode Rewards')
    axes[0].grid(True, alpha=0.3)
    
    # Episode length
    axes[1].plot(x, smooth_lengths, alpha=0.7, color='green')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Episode Length')
    axes[1].set_title('Q-Learning: Episode Lengths')
    axes[1].grid(True, alpha=0.3)
    
    # Final mastery
    axes[2].plot(x, smooth_mastery, alpha=0.7, color='red')
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Final Mastery')
    axes[2].set_title('Q-Learning: Final Mastery')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Q-learning agent')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes')
    parser.add_argument('--students', type=int, default=5, help='Students per type')
    parser.add_argument('--save', type=str, default='models/q_learning_agent.pkl', help='Save path')
    parser.add_argument('--plot', type=str, default='results/q_learning_training.png', help='Plot path')
    
    args = parser.parse_args()
    
    train_q_learning(
        n_episodes=args.episodes,
        n_students_per_type=args.students,
        save_path=args.save,
        plot_path=args.plot
    )

