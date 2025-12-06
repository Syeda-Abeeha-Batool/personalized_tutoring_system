"""
Training script for Meta-Q-learning agent.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType
from agents.meta_q_learning import MetaQLearningAgent
import matplotlib.pyplot as plt
from tqdm import tqdm


def train_meta_q_learning(
    n_episodes: int = 1000,
    n_students_per_type: int = 5,
    save_path: str = 'models/meta_q_learning_agent.pkl',
    plot_path: str = 'results/meta_q_learning_training.png'
):
    """
    Train Meta-Q-learning agent on multiple student types.
    
    Args:
        n_episodes: Number of training episodes
        n_students_per_type: Number of students per type to train on
        save_path: Path to save trained agent
        plot_path: Path to save training plot
    """
    print("=" * 60)
    print("Training Meta-Q-Learning Agent")
    print("=" * 60)
    
    # Initialize agent
    state_dim = 11  # From TutoringEnv
    n_actions = 5
    agent = MetaQLearningAgent(
        state_dim=state_dim,
        n_actions=n_actions,
        base_learning_rate=0.1,
        meta_learning_rate=0.01,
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
    
    for episode in tqdm(range(n_episodes), desc="Training"):
        # Select student type for this episode
        student_type_idx = episode % (len(student_types) * n_students_per_type)
        student_type = student_types[student_type_idx // n_students_per_type]
        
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
            avg_alpha = np.mean(agent.training_stats['alpha_history'][-100:]) if agent.training_stats['alpha_history'] else agent.base_learning_rate
            print(f"\nEpisode {episode + 1}/{n_episodes}")
            print(f"  Avg Reward (last 100): {avg_reward:.2f}")
            print(f"  Avg Length: {avg_length:.1f}")
            print(f"  Avg Final Mastery: {avg_mastery:.3f}")
            print(f"  Avg Learning Rate: {avg_alpha:.4f}")
            print(f"  Epsilon: {agent.epsilon:.3f}")
    
    # Save agent
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    agent.training_stats['episodes'] = n_episodes
    agent.training_stats['total_rewards'] = episode_rewards
    agent.training_stats['episode_lengths'] = episode_lengths
    agent.save(save_path)
    print(f"\nAgent saved to {save_path}")
    
    # Plot training curves
    os.makedirs(os.path.dirname(plot_path) if os.path.dirname(plot_path) else '.', exist_ok=True)
    plot_training_curves(episode_rewards, episode_lengths, episode_mastery, 
                        agent.training_stats['alpha_history'], plot_path)
    print(f"Training plot saved to {plot_path}")
    
    return agent


def plot_training_curves(rewards, lengths, mastery, alpha_history, save_path):
    """Plot training curves including adaptive learning rates."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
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
    axes[0, 0].plot(x, smooth_rewards, alpha=0.7, color='blue')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title('Meta-Q-Learning: Episode Rewards')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Episode length
    axes[0, 1].plot(x, smooth_lengths, alpha=0.7, color='green')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Episode Length')
    axes[0, 1].set_title('Meta-Q-Learning: Episode Lengths')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Final mastery
    axes[1, 0].plot(x, smooth_mastery, alpha=0.7, color='red')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Final Mastery')
    axes[1, 0].set_title('Meta-Q-Learning: Final Mastery')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim([0, 1])
    
    # Adaptive learning rates
    if alpha_history:
        if len(alpha_history) > window:
            smooth_alpha = np.convolve(alpha_history, np.ones(window)/window, mode='valid')
            x_alpha = np.arange(window-1, len(alpha_history))
        else:
            smooth_alpha = alpha_history
            x_alpha = np.arange(len(alpha_history))
        
        axes[1, 1].plot(x_alpha, smooth_alpha, alpha=0.7, color='purple')
        axes[1, 1].set_xlabel('Update Step')
        axes[1, 1].set_ylabel('Average Learning Rate α')
        axes[1, 1].set_title('Meta-Q-Learning: Adaptive Learning Rates')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Meta-Q-learning agent')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes')
    parser.add_argument('--students', type=int, default=5, help='Students per type')
    parser.add_argument('--save', type=str, default='models/meta_q_learning_agent.pkl', help='Save path')
    parser.add_argument('--plot', type=str, default='results/meta_q_learning_training.png', help='Plot path')
    
    args = parser.parse_args()
    
    train_meta_q_learning(
        n_episodes=args.episodes,
        n_students_per_type=args.students,
        save_path=args.save,
        plot_path=args.plot
    )

