"""
Ultra-fast comparison with minimal data for quick results.
Stable training with smooth convergence.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from agents.meta_q_learning import MetaQLearningAgent
from agents.q_learning import QLearningAgent
from datasets import ASSISTmentsLoader
from datasets.feature_extractor import FeatureExtractor
from datasets.replay_buffer import OfflineReplayBuffer
from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType


print("="*70)
print(" " * 15 + "ULTRA-FAST COMPARISON")
print("="*70)
print("\nOptimized for speed:")
print("  • 100 students (real data)")
print("  • 1000 iterations (real data)")
print("  • 150 episodes (synthetic data)")
print("  • Stable training parameters")
print("="*70)

os.makedirs('results', exist_ok=True)

# ============================================================================
# PART 1: REAL DATA
# ============================================================================
print("\n" + "="*70)
print("PART 1: Real ASSISTments Data")
print("="*70)

# Load data
loader = ASSISTme