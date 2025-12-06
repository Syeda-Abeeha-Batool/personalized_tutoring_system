"""
Quick demo script to train and evaluate both agents.
"""

import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from training.train_q import train_q_learning
from training.train_meta_q import train_meta_q_learning
from training.evaluate import compare_agents


def main():
    """Run complete demo: train both agents and compare."""
    print("\n" + "=" * 60)
    print("META-Q-LEARNING FOR PERSONALIZED TUTORING SYSTEM - DEMO")
    print("=" * 60)
    
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Step 1: Train Q-learning agent
    print("\n[Step 1/3] Training Q-Learning Agent...")
    print("-" * 60)
    train_q_learning(
        n_episodes=500,  # Reduced for faster demo
        n_students_per_type=3,
        save_path='models/q_learning_agent.pkl',
        plot_path='results/q_learning_training.png'
    )
    
    # Step 2: Train Meta-Q-learning agent
    print("\n[Step 2/3] Training Meta-Q-Learning Agent...")
    print("-" * 60)
    train_meta_q_learning(
        n_episodes=500,  # Reduced for faster demo
        n_students_per_type=3,
        save_path='models/meta_q_learning_agent.pkl',
        plot_path='results/meta_q_learning_training.png'
    )
    
    # Step 3: Evaluate and compare
    print("\n[Step 3/3] Evaluating and Comparing Agents...")
    print("-" * 60)
    compare_agents(
        q_agent_path='models/q_learning_agent.pkl',
        meta_q_agent_path='models/meta_q_learning_agent.pkl',
        n_episodes=20,
        output_dir='results'
    )
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE!")
    print("=" * 60)
    print("\nResults saved in 'results/' directory:")
    print("  - comparison.png: Side-by-side comparison plots")
    print("  - comparison.json: Detailed metrics")
    print("  - learning_curves.png: Learning curves per student type")
    print("  - q_learning_training.png: Q-learning training curves")
    print("  - meta_q_learning_training.png: Meta-Q-learning training curves")
    print("\nTrained models saved in 'models/' directory")
    print("=" * 60)


if __name__ == '__main__':
    main()

