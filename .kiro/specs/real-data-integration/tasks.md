# Implementation Plan: Real Data Integration (Fast MVP - 20-40 min runtime)

## Overview

This plan implements MINIMAL real data integration for Meta-Q-Learning. Focus is on getting something working quickly with ASSISTments dataset only. Advanced features (multiple datasets, complex feature extraction) are marked optional.

- [ ] 1. Download and prepare ASSISTments sample dataset

  - Download small subset of ASSISTments data (skill builder, ~1000 students max)
  - Create `data/` directory structure
  - Write simple data validation script
  - _Requirements: 1.1, 1.2_

- [ ] 2. Implement basic dataset loader
- [ ] 2.1 Create ASSISTments CSV loader

  - Parse CSV with pandas (student_id, problem_id, correct, hint_count, ms_first_response)
  - Group by student_id into trajectories
  - Handle missing values (drop rows with NaN in critical fields)
  - _Requirements: 1.1, 1.2, 1.4_

- [ ] 2.2 Create standardized data structures

  - Define `Interaction` and `StudentTrajectory` dataclasses
  - Implement trajectory sorting by timestamp
  - _Requirements: 1.3_

- [ ]\* 2.3 Write property test for temporal ordering

  - **Property 1: Temporal ordering preservation**
  - **Validates: Requirements 1.3**

- [ ] 3. Implement minimal feature extraction
- [ ] 3.1 Create simple mastery estimator

  - Use exponential moving average (EMA) instead of full BKT for speed
  - Formula: `mastery_t = 0.9 * mastery_{t-1} + 0.1 * correctness`
  - Initialize mastery = 0.5
  - _Requirements: 2.1, 2.2_

- [ ] 3.2 Create engagement estimator

  - Normalize response time to [0, 1] using percentiles
  - Compute hint rate: `hints_used / total_problems`
  - Simple formula: `engagement = 0.7 * (1 - norm_time) + 0.3 * (1 - hint_rate)`
  - _Requirements: 2.3_

- [ ] 3.3 Implement action mapping

  - Map ASSISTments interactions to 5 MQL actions
  - Rule: first attempt → TEACH (0), repeat → PRACTICE (1), hint → HINT (2)
  - Default to PRACTICE for ambiguous cases
  - _Requirements: 1.5_

- [ ] 3.4 Create state vector builder

  - Combine mastery, engagement, uniform profile [0.25, 0.25, 0.25, 0.25], last action one-hot
  - Return 11-dim numpy array
  - _Requirements: 2.4_

- [ ]\* 3.5 Write property test for state dimensionality

  - **Property 2: State dimensionality consistency**
  - **Validates: Requirements 2.4**

- [ ] 4. Create offline replay buffer
- [ ] 4.1 Implement simple replay buffer

  - Store list of (state, action, reward, next_state, done, student_id) tuples
  - Implement `add_trajectory()` and `sample_batch()` methods
  - No fancy prioritization, just random sampling
  - _Requirements: 3.1_

- [ ] 4.2 Add trajectory processing

  - Convert StudentTrajectory → list of transitions
  - Compute rewards using simplified formula: `1.0 if correct else -0.5 + 2.0 * mastery_gain`
  - _Requirements: 2.5_

- [ ] 5. Modify Meta-Q agent for offline training
- [ ] 5.1 Add offline training mode to MetaQLearningAgent

  - New method: `train_offline(replay_buffer, n_iterations, batch_size)`
  - Sample batches from buffer instead of env.step()
  - Keep existing TD error computation
  - _Requirements: 3.1, 3.2_

- [ ] 5.2 Implement context processing for batches

  - Process sampled transitions through GRU to get contexts
  - Handle variable-length sequences with padding
  - _Requirements: 3.4, 3.5_

- [ ]\* 5.3 Write property test for context temporal consistency

  - **Property 5: Context temporal consistency**
  - **Validates: Requirements 3.4**

- [ ] 6. Implement adaptation with propensity scores
- [ ] 6.1 Create propensity estimator

  - Fit sklearn LogisticRegression on context features
  - Implement `compute_importance_ratio(context)` using exp(-w^T x)
  - Implement `compute_ess(contexts)` using formula from paper
  - _Requirements: 4.2, 4.3_

- [ ]\* 6.2 Write property test for propensity score positivity

  - **Property 6: Propensity score positivity**
  - **Validates: Requirements 4.3**

- [ ]\* 6.3 Write property test for ESS bounds

  - **Property 7: ESS bounds**
  - **Validates: Requirements 4.5**

- [ ] 6.4 Add adaptation methods to agent

  - Implement `adapt_vanilla(new_data, lambda)` for equation 18
  - Implement `adapt_weighted(new_data, meta_buffer, beta, lambda)` for equation 19
  - Set lambda = 1 - ESS automatically
  - Clip beta to max 10.0
  - _Requirements: 4.1, 4.4, 4.5, 4.6_

- [ ] 7. Create training script for real data
- [ ] 7.1 Write `train_real_data.py` script

  - Load ASSISTments data
  - Extract features and build replay buffer
  - Train Meta-Q agent offline for limited iterations (10k max for speed)
  - Save trained agent
  - _Requirements: 3.1_

- [ ] 7.2 Add progress logging

  - Log TD error every 1000 iterations
  - Log buffer statistics (size, student count)
  - Save training curves
  - _Requirements: 6.4_

- [ ] 8. Create evaluation script for real data
- [ ] 8.1 Implement train/test split with validation

  - Split students 70% train, 15% validation, 15% test (completely unseen)
  - Ensure no student appears in multiple splits
  - Log split statistics (students per split, interactions per split)
  - _Requirements: 6.1_

- [ ] 8.2 Write `evaluate_real_data.py` script

  - Load trained agent
  - Evaluate on validation set (seen during training)
  - Evaluate on test set (completely unseen students)
  - Compare TD3, TD3-context, MQL on both sets
  - _Requirements: 6.1, 6.2_

- [ ] 8.3 Implement adaptation evaluation

  - For each test student, use first 200 timesteps for adaptation
  - Measure reward on remaining timesteps
  - Report mean/std across test students
  - Verify performance on unseen data is within 20% of validation performance
  - _Requirements: 6.2_

- [ ] 8.4 Generate comparison plots

  - Bar plot: TD3 vs TD3-context vs MQL on validation vs test students
  - Line plot: Reward vs. adaptation timesteps
  - Show generalization gap (validation - test performance)
  - Save to results/real_data_comparison.png
  - _Requirements: 6.3_

- [ ]\* 8.5 Write property test for adaptation improvement

  - **Property 9: Adaptation improves over meta-trained policy**
  - **Validates: Requirements 4.1, 4.4**

- [ ]\* 8.6 Write property test for cross-dataset consistency

  - **Property 10: Cross-dataset state representation consistency**
  - **Validates: Requirements 2.4, 5.3**

- [ ] 9. Create simple demo notebook
- [ ] 9.1 Write Jupyter notebook `demo_real_data.ipynb`

  - Load sample student trajectory
  - Visualize state features over time
  - Show agent recommendations vs. actual actions
  - Display Q-values and propensity scores
  - _Requirements: 7.1, 7.2, 7.3_

- [ ] 10. Documentation and README
- [ ] 10.1 Update main README.md

  - Add section on real data integration
  - Document data format requirements
  - Provide example commands
  - _Requirements: 8.1, 8.2, 8.3_

- [ ] 10.2 Create data preparation guide

  - Document how to download ASSISTments
  - Explain expected CSV format
  - Provide troubleshooting tips
  - _Requirements: 5.1, 5.2, 5.3, 5.4_

- [ ] 11. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

**Speed Optimizations for 20-40 min runtime**:

- Use small dataset subset (~1000 students, ~50k interactions)
- Limit training to 10k iterations instead of 100k
- Use EMA for mastery instead of full BKT
- Skip complex feature engineering
- No hyperparameter tuning
- Minimal visualization

**Optional Tasks (marked with \*)**:

- Property-based tests (important but can be added later)
- Advanced feature extraction
- Multiple dataset support
- Extensive evaluation metrics

**Critical Path** (must complete):
1 → 2.1 → 2.2 → 3.1 → 3.2 → 3.3 → 3.4 → 4.1 → 4.2 → 5.1 → 5.2 → 6.1 → 6.4 → 7.1 → 8.1 → 8.2 → 8.3

**Estimated Time**:

- Data prep: 5 min
- Loaders + features: 10 min
- Offline training: 5 min
- Adaptation: 5 min
- Training script: 5 min
- Evaluation: 5 min
- Demo: 5 min
- **Total: ~40 min implementation + 20 min runtime = 60 min**

If time is tight, skip tasks 9 and 10 (demo and docs).
