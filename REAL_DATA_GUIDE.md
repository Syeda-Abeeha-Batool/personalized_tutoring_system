# Real Data Integration Guide

This guide explains how to train and evaluate the Meta-Q-Learning tutoring system on real student interaction data.

## Quick Start

### 1. Prepare Your Data

Download the ASSISTments dataset:

- Visit: https://sites.google.com/site/assistmentsdata/
- Download the "skill builder" dataset
- Place the CSV file in the `data/` directory

Expected CSV format:

```
user_id, problem_id, correct, skill_id, hint_count, attempt_count, ms_first_response
```

Alternative column names are also supported (e.g., "Anon Student Id", "Correct First Attempt").

### 2. Run the Complete Experiment

```bash
python run_real_data_experiment.py --data data/assistments.csv --students 1000 --iterations 10000
```

This will:

1. Load up to 1000 students from the dataset
2. Split into 70% train, 15% validation, 15% test
3. Extract features (mastery, engagement, etc.)
4. Train Meta-Q-Learning agent for 10,000 iterations
5. Evaluate on validation and test sets
6. Generate comparison plots

### 3. View Results

Results are saved to the `results/` directory:

- `training_curve.png` - TD error over training
- `val_vs_test_comparison.png` - Performance on seen vs unseen students
- `evaluation_data.pkl` - Detailed metrics

The trained agent is saved to `models/meta_q_real_data.pkl`.

## Command-Line Options

```bash
python run_real_data_experiment.py \
  --data PATH_TO_CSV \           # Required: path to ASSISTments CSV
  --students 1000 \               # Max students to load (default: 1000)
  --iterations 10000 \            # Training iterations (default: 10000)
  --batch 32 \                    # Batch size (default: 32)
  --output results                # Output directory (default: results)
```

## Understanding the Output

### Training Metrics

- **TD Error**: Temporal difference error during training. Should decrease over time.
- **Iterations**: Number of training updates performed.

### Evaluation Metrics

- **Mean Reward**: Average total reward per student trajectory
- **Mean Final Mastery**: Average mastery level at end of trajectory
- **Generalization Gap**: Difference between validation and test performance

**Success Criteria**: Generalization gap should be within 20% (i.e., test performance within 80-120% of validation performance).

### Example Output

```
=== EVALUATION RESULTS ===

Meta-Q (Val) Evaluation:
  Mean Reward: 15.32 ± 4.21
  Mean Final Mastery: 0.687
  Mean Trajectory Length: 42.3
  N Trajectories: 150

Meta-Q (Test) Evaluation:
  Mean Reward: 14.18 ± 4.56
  Mean Final Mastery: 0.651
  Mean Trajectory Length: 41.8
  N Trajectories: 150

Generalization Gap: 7.4%
✓ Generalization gap within 20% threshold
```

## Architecture

### Data Pipeline

1. **Dataset Loader** (`datasets/assistments_loader.py`)

   - Parses CSV files
   - Groups interactions by student
   - Handles missing data

2. **Feature Extractor** (`datasets/feature_extractor.py`)

   - Computes mastery using exponential moving average (EMA)
   - Infers engagement from response times and hint usage
   - Builds 11-dimensional state vectors

3. **Replay Buffer** (`datasets/replay_buffer.py`)
   - Stores transitions for offline training
   - Supports train/val/test splits
   - Enables batch sampling

### State Representation (11 dimensions)

- **Mastery** (1): Estimated knowledge level [0, 1]
- **Engagement** (1): Inferred from behavior [0, 1]
- **Profile Estimate** (4): Soft classification into student types
- **Last Action** (5): One-hot encoding of previous action

### Action Space (5 actions)

0. **Teach Concept**: Instructional content
1. **Practice Problem**: Exercise for reinforcement
2. **Give Hint**: Provide assistance
3. **Advanced Question**: Challenge problem
4. **Skip/Reinforce**: Review or move on

### Reward Function

```python
reward = base_reward + improvement_bonus + engagement_bonus

where:
  base_reward = +1.0 if correct, -0.5 if incorrect
  improvement_bonus = +2.0 * (mastery_t - mastery_{t-1})
  engagement_bonus = +0.1 * engagement
```

## Advanced Usage

### Training Only

```bash
python training/train_real_data.py \
  --data data/assistments.csv \
  --students 1000 \
  --iterations 10000 \
  --save models/my_agent.pkl \
  --plot results/my_training.png
```

### Evaluation Only

```bash
python training/evaluate_real_data.py \
  --agent models/meta_q_real_data.pkl \
  --data results/evaluation_data.pkl \
  --plot results/my_comparison.png
```

### Custom Dataset

To use a different dataset format:

1. Create a new loader class in `datasets/` (see `assistments_loader.py` as template)
2. Implement the `load()` method to return `List[StudentTrajectory]`
3. Update `run_real_data_experiment.py` to use your loader

## Performance Tips

### For Faster Training (< 20 minutes)

- Use `--students 500` (fewer students)
- Use `--iterations 5000` (fewer iterations)
- Increase `--batch 64` (larger batches)

### For Better Performance

- Use `--students 2000` (more data)
- Use `--iterations 20000` (more training)
- Tune hyperparameters in `MetaQLearningAgent` initialization

## Troubleshooting

### "No trajectories loaded"

- Check that the CSV file exists at the specified path
- Verify the CSV has required columns (user_id, problem_id, correct)
- Try with a smaller `--students` value

### "Empty batch, skipping iteration"

- Dataset may be too small
- Increase `--students` to load more data

### High generalization gap (> 20%)

- Model may be overfitting
- Try reducing `--iterations`
- Increase training data size
- Adjust learning rates in agent initialization

### Low rewards

- Check that reward function matches your goals
- Verify feature extraction is working correctly
- Try longer training (`--iterations 20000`)

## Files Created

- `datasets/data_structures.py` - Data classes
- `datasets/assistments_loader.py` - ASSISTments parser
- `datasets/feature_extractor.py` - State feature extraction
- `datasets/replay_buffer.py` - Offline replay buffer
- `training/train_real_data.py` - Training script
- `training/evaluate_real_data.py` - Evaluation script
- `run_real_data_experiment.py` - Complete pipeline

## Next Steps

1. **Try different datasets**: Implement loaders for KDD Cup, Cognitive Tutor
2. **Improve features**: Add skill-specific mastery tracking
3. **Tune hyperparameters**: Experiment with learning rates, discount factors
4. **Add baselines**: Compare against random policy, fixed policy
5. **Visualize trajectories**: Create interactive demos of agent decisions

## References

- ASSISTments Dataset: https://sites.google.com/site/assistmentsdata/
- Meta-Q-Learning Paper: arXiv:1910.00125
- Project README: See main README.md for simulator-based training
