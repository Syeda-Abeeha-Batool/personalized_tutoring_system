# Requirements Document

## Introduction

This document specifies requirements for integrating real-world tutoring datasets into the existing Meta-Q-Learning personalized tutoring system. Currently, the system uses synthetic student simulators with predefined learning profiles. The goal is to enable training and evaluation on actual student interaction data from educational platforms, allowing for more realistic validation of the meta-learning approach and potentially discovering better training strategies for real-world deployment.

## Glossary

- **System**: The Meta-Q-Learning Personalized Tutoring System
- **Real Dataset**: Historical student interaction logs from actual tutoring platforms (e.g., ASSISTments, KDD Cup, Cognitive Tutor)
- **Offline RL**: Reinforcement learning trained on fixed datasets without environment interaction
- **State Representation**: Feature vector encoding student mastery, engagement, learning profile estimate, and last action (11 dimensions)
- **Action Space**: Set of pedagogical interventions (0: teach concept, 1: practice problem, 2: hint, 3: advanced question, 4: skip/reinforce)
- **Trajectory**: Sequence of (state, action, reward, next_state) tuples from a student session
- **Context Variable**: GRU hidden state encoding trajectory history (states, actions, rewards) up to current timestep
- **Q-Function**: Action-value function Q(s,a,z) conditioned on state, action, and context
- **Meta-Training Replay Buffer**: Collection of transitions from all meta-training tasks used for propensity-weighted updates
- **Propensity Score**: Importance ratio β(τ; D_new, D_meta) measuring odds of transition belonging to new task vs meta-training tasks
- **Effective Sample Size (ESS)**: Measure of similarity between new task and meta-training tasks, used to adapt proximal penalty
- **TD Error**: Temporal difference error used in Q-learning updates
- **Dataset Adapter**: Component that transforms raw dataset format into the System's expected format
- **Knowledge Tracing**: Algorithm for estimating student mastery from historical correctness patterns

## Requirements

### Requirement 1

**User Story:** As a researcher, I want to load real tutoring datasets into the system, so that I can train and evaluate agents on actual student behavior rather than simulations.

#### Acceptance Criteria

1. WHEN a user specifies a dataset path and format, THE System SHALL load the dataset and parse student interaction logs into trajectories
2. WHEN loading a dataset, THE System SHALL validate that required fields (student ID, problem ID, correctness, timestamp) are present
3. WHEN a dataset contains multiple students, THE System SHALL organize trajectories by student session
4. WHEN parsing interactions, THE System SHALL handle missing or malformed data gracefully and log warnings
5. WHERE a dataset uses different action encodings, THE System SHALL map them to the standard action space (teach, practice, hint, advanced, skip)

### Requirement 2

**User Story:** As a researcher, I want the system to automatically extract state features from real interaction logs, so that I can use existing datasets without manual feature engineering.

#### Acceptance Criteria

1. WHEN processing a student trajectory, THE System SHALL compute mastery estimates from historical correctness patterns
2. WHEN computing mastery, THE System SHALL use a knowledge tracing algorithm (e.g., Bayesian Knowledge Tracing or exponential moving average)
3. WHEN engagement data is unavailable, THE System SHALL infer engagement from response times and attempt patterns
4. WHEN extracting features, THE System SHALL maintain the same state dimensionality (11 dimensions) as the simulated environment
5. WHEN a student has insufficient history, THE System SHALL initialize state features with reasonable defaults

### Requirement 3

**User Story:** As a researcher, I want to train agents using the Meta-Q-Learning algorithm on real data, so that I can learn optimal tutoring policies from historical student interactions.

#### Acceptance Criteria

1. WHEN meta-training on real data, THE System SHALL optimize the multi-task objective by minimizing average TD error across all student trajectories
2. WHEN computing Q-values, THE System SHALL condition on context variable z_t (GRU hidden state) in addition to state and action
3. WHEN updating Q-function parameters, THE System SHALL use double Q-learning with two value networks to reduce overestimation bias
4. WHEN processing trajectories, THE System SHALL feed (state, action, reward) tuples through GRU to update context variable
5. WHERE trajectories have variable length, THE System SHALL handle sequence padding and masking in GRU updates

### Requirement 4

**User Story:** As a researcher, I want to adapt meta-trained policies to new students using propensity score estimation, so that I can leverage historical data for few-shot learning on new students.

#### Acceptance Criteria

1. WHEN adapting to a new student, THE System SHALL first perform vanilla off-policy updates using only new student data with proximal penalty λ||θ - θ_meta||²
2. WHEN estimating propensity scores, THE System SHALL fit logistic classifier on context features from new student and meta-training replay buffer
3. WHEN computing importance ratios β(τ), THE System SHALL use exponential of logistic classifier weights as specified in equation (9) of the paper
4. WHEN performing importance-weighted updates, THE System SHALL sample transitions from meta-training buffer and reweight by β(τ)
5. WHEN setting proximal penalty coefficient, THE System SHALL use λ = 1 - ESS where ESS is normalized effective sample size
6. WHERE importance ratios are very high, THE System SHALL clip β values to prevent high-variance gradient updates

### Requirement 5

**User Story:** As a researcher, I want the system to support common tutoring datasets out-of-the-box, so that I can quickly experiment without writing custom parsers.

#### Acceptance Criteria

1. WHEN a user selects ASSISTments dataset format, THE System SHALL parse skill builder logs with problem IDs, correctness, and hints
2. WHEN a user selects KDD Cup format, THE System SHALL parse algebra tutoring logs with step-level interactions
3. WHEN a user selects a custom CSV format, THE System SHALL accept a configuration file specifying column mappings
4. WHEN loading any supported dataset, THE System SHALL automatically detect and handle different timestamp formats
5. WHERE a dataset includes skill/concept tags, THE System SHALL use them to enhance state representation

### Requirement 6

**User Story:** As a researcher, I want to compare Meta-Q-Learning against baseline approaches on real data, so that I can validate whether the algorithm provides benefits over simpler methods.

#### Acceptance Criteria

1. WHEN comparing algorithms, THE System SHALL evaluate TD3 (no context), TD3-context (context but no adaptation), and full MQL (context + adaptation)
2. WHEN measuring adaptation speed, THE System SHALL report performance after 200 timesteps of new student data (matching paper evaluation protocol)
3. WHEN computing metrics, THE System SHALL report undiscounted returns, final mastery levels, and sample efficiency
4. WHEN meta-learning is enabled, THE System SHALL log context variable statistics and propensity score distributions
5. WHERE multiple student types exist in data, THE System SHALL report per-type performance breakdowns

### Requirement 7

**User Story:** As a researcher, I want to visualize how agents perform on real student trajectories, so that I can understand their decision-making and identify failure modes.

#### Acceptance Criteria

1. WHEN evaluating on test data, THE System SHALL generate trajectory visualizations showing state evolution and action selection
2. WHEN displaying trajectories, THE System SHALL highlight predicted vs actual student responses
3. WHEN analyzing performance, THE System SHALL identify and report common failure patterns (e.g., over-challenging struggling students)
4. WHEN comparing agents, THE System SHALL show side-by-side action distributions for the same student sequences
5. WHERE the frontend is used, THE System SHALL support replaying real student sessions with agent recommendations

### Requirement 8

**User Story:** As a researcher, I want to export trained models and evaluation results in standard formats, so that I can share findings and integrate with other tools.

#### Acceptance Criteria

1. WHEN training completes, THE System SHALL save models in both pickle format (for Python) and ONNX format (for interoperability)
2. WHEN evaluation finishes, THE System SHALL export results as JSON with metadata (dataset name, hyperparameters, metrics)
3. WHEN generating plots, THE System SHALL save them as both PNG (for papers) and SVG (for editing)
4. WHEN exporting trajectories, THE System SHALL use a documented JSON schema for reproducibility
5. WHERE multiple experiments are run, THE System SHALL organize outputs in a structured directory hierarchy
