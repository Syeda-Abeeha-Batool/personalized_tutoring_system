"""
Test script for real data integration components.
"""

import numpy as np
from datetime import datetime
import sys

# Test imports
try:
    from datasets import ASSISTmentsLoader, StudentTrajectory, Interaction, ActionType
    from datasets.feature_extractor import FeatureExtractor
    from datasets.replay_buffer import OfflineReplayBuffer
    from agents.meta_q_learning import MetaQLearningAgent
    print("✓ All imports successful")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)


def test_data_structures():
    """Test basic data structures."""
    print("\n[Test 1] Data Structures")
    
    # Create interaction
    interaction = Interaction(
        timestamp=datetime.now(),
        problem_id="P1",
        skill_id="S1",
        action_type=ActionType.PRACTICE_PROBLEM,
        correctness=True,
        response_time_ms=5000.0,
        hint_count=0,
        attempt_count=1,
        metadata={}
    )
    
    # Create trajectory
    trajectory = StudentTrajectory(
        student_id="student_1",
        interactions=[interaction],
        metadata={}
    )
    
    assert len(trajectory) == 1
    assert trajectory.student_id == "student_1"
    print("  ✓ Data structures work correctly")


def test_feature_extractor():
    """Test feature extraction."""
    print("\n[Test 2] Feature Extractor")
    
    # Create mock trajectory
    interactions = []
    for i in range(10):
        interactions.append(Interaction(
            timestamp=datetime.now(),
            problem_id=f"P{i}",
            skill_id="S1",
            action_type=ActionType.PRACTICE_PROBLEM,
            correctness=(i % 2 == 0),  # Alternate correct/incorrect
            response_time_ms=5000.0 + i * 1000,
            hint_count=0,
            attempt_count=1,
            metadata={}
        ))
    
    trajectory = StudentTrajectory(
        student_id="test_student",
        interactions=interactions,
        metadata={}
    )
    
    # Extract features
    extractor = FeatureExtractor()
    extractor.fit([trajectory])
    
    states, actions, rewards = extractor.extract_trajectory_features(trajectory)
    
    assert len(states) == 10, f"Expected 10 states, got {len(states)}"
    assert len(actions) == 10, f"Expected 10 actions, got {len(actions)}"
    assert len(rewards) == 10, f"Expected 10 rewards, got {len(rewards)}"
    assert states[0].shape == (11,), f"Expected state shape (11,), got {states[0].shape}"
    
    print(f"  ✓ Extracted {len(states)} states with shape {states[0].shape}")
    print(f"  ✓ Sample state: mastery={states[0][0]:.3f}, engagement={states[0][1]:.3f}")
    print(f"  ✓ Sample reward: {rewards[0]:.2f}")


def test_replay_buffer():
    """Test replay buffer."""
    print("\n[Test 3] Replay Buffer")
    
    buffer = OfflineReplayBuffer(capacity=1000)
    
    # Add mock trajectory
    states = [np.random.rand(11) for _ in range(20)]
    actions = [np.random.randint(0, 5) for _ in range(20)]
    rewards = [np.random.randn() for _ in range(20)]
    
    buffer.add_trajectory("student_1", states, actions, rewards)
    
    stats = buffer.get_statistics()
    assert stats['n_students'] == 1
    assert stats['total_transitions'] > 0
    
    # Sample batch
    batch = buffer.sample_batch(10)
    assert len(batch) <= 10
    assert all(t.state.shape == (11,) for t in batch)
    
    print(f"  ✓ Buffer contains {stats['total_transitions']} transitions")
    print(f"  ✓ Sampled batch of {len(batch)} transitions")


def test_offline_training():
    """Test offline training."""
    print("\n[Test 4] Offline Training")
    
    # Create agent
    agent = MetaQLearningAgent(
        state_dim=11,
        n_actions=5,
        base_learning_rate=0.1,
        meta_learning_rate=0.01,
        discount_factor=0.95
    )
    
    # Create mock buffer
    buffer = OfflineReplayBuffer()
    for i in range(5):
        states = [np.random.rand(11) for _ in range(20)]
        actions = [np.random.randint(0, 5) for _ in range(20)]
        rewards = [np.random.randn() for _ in range(20)]
        buffer.add_trajectory(f"student_{i}", states, actions, rewards)
    
    # Train for a few iterations
    td_errors = agent.train_offline(buffer, n_iterations=100, batch_size=16)
    
    assert len(td_errors) > 0
    print(f"  ✓ Trained for 100 iterations")
    print(f"  ✓ Initial TD error: {td_errors[0]:.4f}")
    print(f"  ✓ Final TD error: {td_errors[-1]:.4f}")


def test_train_val_test_split():
    """Test data splitting."""
    print("\n[Test 5] Train/Val/Test Split")
    
    buffer = OfflineReplayBuffer()
    
    # Add 100 mock students
    for i in range(100):
        states = [np.random.rand(11) for _ in range(10)]
        actions = [np.random.randint(0, 5) for _ in range(10)]
        rewards = [np.random.randn() for _ in range(10)]
        buffer.add_trajectory(f"student_{i}", states, actions, rewards)
    
    # Split
    train_ids, val_ids, test_ids = buffer.split_students(train_ratio=0.7, val_ratio=0.15)
    
    assert len(train_ids) == 70
    assert len(val_ids) == 15
    assert len(test_ids) == 15
    
    # Check no overlap
    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0
    
    print(f"  ✓ Split into {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")
    print(f"  ✓ No overlap between splits")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Testing Real Data Integration Components")
    print("=" * 60)
    
    try:
        test_data_structures()
        test_feature_extractor()
        test_replay_buffer()
        test_offline_training()
        test_train_val_test_split()
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED")
        print("=" * 60)
        print("\nReal data integration is ready to use!")
        print("Next step: Run with actual ASSISTments data:")
        print("  python run_real_data_experiment.py --data data/assistments.csv")
        
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    run_all_tests()
