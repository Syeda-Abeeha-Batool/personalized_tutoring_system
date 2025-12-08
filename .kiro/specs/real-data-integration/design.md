# Design Document: Real Data Integration for Meta-Q-Learning Tutoring System

## Overview

This document outlines the design for integrating real-world tutoring datasets into the existing Meta-Q-Learning (MQL) personalized tutoring system. The current system uses synthetic student simulators with predefined learning profiles (slow learner, fast learner, forgetful, resistant). The enhancement will enable training and evaluation on actual student interaction data from educational platforms like ASSISTments, KDD Cup, and Cognitive Tutor datasets.

The key challenge is adapting the MQL algorithm—which was designed for online RL with simulated environments—to work with offline, static datasets of historical student interactions. This requires:

1. **Dataset adapters** to parse various tutoring log formats into MQL's expected trajectory format
2. **State feature extraction** from raw interaction logs (mastery estimation, engagement inference)
3. **Offline training** modifications to handle fixed datasets without environment interaction
4. **Propensity score estimation** on real data for adaptation phase

## Architecture

### High-Level Components

```
┌─────────────────────────────────────────────────────────────────┐
│                     Real Data Integration Layer                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐  │
│  │   Dataset    │      │   Feature    │      │   Offline    │  │
│  │   Loaders    │─────▶│  Extractors  │─────▶│   Replay     │  │
│  │              │      │              │      │   Buffer     │  │
│  └──────────────┘      └──────────────┘      └──────────────┘  │
│         │                      │                      │          │
│         │                      │                      │          │
│         ▼                      ▼                      ▼          │
├─────────────────────────────────────────────────────────────────┤
│                  Existing MQL Components                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐  │
│  │  Meta-Q      │      │   Context    │      │  Propensity  │  │
│  │  Learning    │◀────▶│   Network    │◀────▶│  Estimator   │  │
│  │  Agent       │      │   (GRU)      │      │  (Logistic)  │  │
│  └──────────────┘      └──────────────┘      └──────────────┘  │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

### Component Interactions

1. **Dataset Loaders** read raw tutoring logs and parse them into structured format
2. **Feature Extractors** compute state representations (mastery, engagement, profile estimates)
3. **Offline Replay Buffer** stores all trajectories for batch sampling during training
4. **Meta-Q Agent** performs offline Q-learning updates using context-conditioned Q-function
5. **Context Network (GRU)** encodes trajectory history into context variable z_t
6. **Propensity Estimator** fits logistic classifier for importance-weighted adaptation

## Components and Interfaces

### 1. Dataset Loaders

**Purpose**: Parse various tutoring dataset formats into standardized trajectory format

**Interface**:

```python
class DatasetLoader(ABC):
    @abstractmethod
    def load(self, filepath: str) -> List[StudentTrajectory]:
        """Load dataset and return list of student trajectories"""
        pass

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """Return dataset metadata (num students, skills, etc.)"""
        pass

class StudentTrajectory:
    student_id: str
    interactions: List[Interaction]
    metadata: Dict[str, Any]  # student demographics, etc.

class Interaction:
    timestamp: datetime
    problem_id: str
    skill_id: str
    action_type: str  # 'problem', 'hint', 'video', etc.
    correctness: bool
    response_time: float
    hint_count: int
    attempt_count: int
```

**Concrete Implementations**:

- `ASSISTmentsLoader`: Parses ASSISTments skill builder logs
- `KDDCupLoader`: Parses KDD Cup algebra tutoring logs
- `CognitiveTutorLoader`: Parses Cognitive Tutor step-level logs
- `CSVLoader`: Generic CSV parser with configurable column mappings

### 2. Feature Extractors

**Purpose**: Transform raw interactions into MQL state representation (11-dimensional vector)

**Interface**:

```python
class FeatureExtractor:
    def extract_state(
        self,
        trajectory: StudentTrajectory,
        timestep: int
    ) -> np.ndarray:
        """
        Extract 11-dim state vector at given timestep:
        [mastery, engagement, profile_est (4-dim), last_action (5-dim)]
        """
        pass

    def extract_reward(
        self,
        interaction: Interaction,
        prev_mastery: float,
        curr_mastery: float
    ) -> float:
        """Compute reward signal from interaction"""
        pass
```

**State Components**:

1. **Mastery (1-dim)**: Estimated using Bayesian Knowledge Tracing (BKT)

   - Maintains probability distribution over knowledge state
   - Updates based on correctness patterns
   - Formula: `P(L_t | evidence) = P(L_{t-1} | evidence) * (1 - slip) + (1 - P(L_{t-1})) * guess`

2. **Engagement (1-dim)**: Inferred from behavioral signals

   - Response time (normalized)
   - Hint usage frequency
   - Attempt patterns
   - Formula: `engagement = sigmoid(w_time * norm_time + w_hints * hint_rate + w_attempts * attempt_rate)`

3. **Profile Estimate (4-dim)**: Soft classification into student types

   - Slow learner, fast learner, forgetful, resistant
   - Computed using clustering on trajectory features
   - Initialized uniformly [0.25, 0.25, 0.25, 0.25]

4. **Last Action (5-dim)**: One-hot encoding of previous pedagogical action
   - Mapped from interaction type to MQL action space
   - [teach, practice, hint, advanced, skip]

### 3. Offline Replay Buffer

**Purpose**: Store and sample trajectories for offline training

**Interface**:

```python
class OfflineReplayBuffer:
    def __init__(self, capacity: int = 1000000):
        self.transitions: List[Transition] = []
        self.trajectories: Dict[str, List[Transition]] = {}
        self.capacity = capacity

    def add_trajectory(self, trajectory: List[Transition]):
        """Add complete trajectory to buffer"""
        pass

    def sample_batch(
        self,
        batch_size: int,
        student_ids: Optional[List[str]] = None
    ) -> List[Transition]:
        """Sample random batch, optionally filtered by students"""
        pass

    def get_student_data(self, student_id: str) -> List[Transition]:
        """Get all transitions for specific student"""
        pass

    def get_statistics(self) -> Dict[str, Any]:
        """Return buffer statistics (size, coverage, etc.)"""
        pass

class Transition:
    state: np.ndarray  # 11-dim
    action: int  # 0-4
    reward: float
    next_state: np.ndarray  # 11-dim
    done: bool
    context: np.ndarray  # GRU hidden state
    student_id: str
    timestep: int
```

### 4. Offline Training Module

**Purpose**: Adapt MQL training for offline setting

**Key Modifications**:

1. **No environment interaction**: Sample from fixed replay buffer instead of env.step()
2. **Trajectory-based sampling**: Sample complete trajectories to maintain temporal coherence for GRU
3. **Conservative Q-learning**: Add penalty for out-of-distribution actions to prevent overestimation

**Training Loop**:

```python
def train_offline_mql(
    replay_buffer: OfflineReplayBuffer,
    agent: MetaQLearningAgent,
    n_iterations: int,
    batch_size: int
):
    for iteration in range(n_iterations):
        # Sample batch of trajectories
        trajectories = replay_buffer.sample_trajectories(batch_size)

        # Process each trajectory through GRU to get contexts
        for traj in trajectories:
            contexts = agent.process_trajectory(traj)

            # Compute TD errors with context
            for t, transition in enumerate(traj):
                state, action, reward, next_state, done = transition
                context = contexts[t]

                # Q-learning update with context
                q_current = agent.q_network(state, action, context)
                q_next = agent.q_network(next_state, agent.select_action(next_state, context), contexts[t+1])

                td_error = reward + gamma * q_next * (1 - done) - q_current
                loss = td_error ** 2

                # Conservative penalty for unseen state-action pairs
                if is_out_of_distribution(state, action, replay_buffer):
                    loss += alpha * q_current ** 2

                # Backprop and update
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
```

### 5. Propensity Score Estimation for Real Data

**Purpose**: Estimate importance ratios for adaptation phase

**Key Differences from Simulation**:

- Context features may be less discriminative on real data
- Need more robust regularization to prevent overfitting
- May need to augment context with hand-crafted features

**Implementation**:

```python
class PropensityEstimator:
    def __init__(self, context_dim: int, regularization: float = 0.1):
        self.classifier = LogisticRegression(C=1/regularization)
        self.context_dim = context_dim

    def fit(
        self,
        new_student_data: List[Transition],
        meta_training_buffer: OfflineReplayBuffer,
        n_samples: int = 400
    ):
        """
        Fit logistic classifier on context features
        Label: 1 for new student, -1 for meta-training
        """
        # Extract contexts
        new_contexts = [t.context for t in new_student_data]
        old_contexts = meta_training_buffer.sample_contexts(n_samples)

        # Create labels
        X = np.vstack([new_contexts, old_contexts])
        y = np.array([1] * len(new_contexts) + [-1] * len(old_contexts))

        # Fit classifier
        self.classifier.fit(X, y)

    def compute_importance_ratio(self, context: np.ndarray) -> float:
        """
        Compute β(τ) = P(new | context) / P(old | context)
        = exp(-w^T * context) from logistic regression
        """
        w = self.classifier.coef_[0]
        beta = np.exp(-np.dot(w, context))
        return beta

    def compute_ess(self, contexts: List[np.ndarray]) -> float:
        """
        Compute normalized Effective Sample Size
        ESS = (Σ β_i)^2 / Σ β_i^2
        """
        betas = [self.compute_importance_ratio(c) for c in contexts]
        ess = (sum(betas) ** 2) / sum(b ** 2 for b in betas)
        return ess / len(betas)  # Normalized
```

## Data Models

### Dataset Schema

**ASSISTments Format**:

```
student_id, problem_id, skill_id, correct, hint_count, attempt_count,
ms_first_response, timestamp
```

**KDD Cup Format**:

```
Row, Anon Student Id, Problem Hierarchy, Problem Name, Problem View,
Step Name, Step Start Time, First Transaction Time, Correct Transaction Time,
Step End Time, Step Duration (sec), Correct Step Duration (sec),
Error Step Duration (sec), Correct First Attempt, Incorrects, Hints,
Corrects, KC(SubSkills), Opportunity(SubSkills)
```

**Standardized Internal Format**:

```python
@dataclass
class StandardizedInteraction:
    student_id: str
    timestamp: datetime
    problem_id: str
    skill_ids: List[str]
    action_type: ActionType  # PROBLEM, HINT, VIDEO, SKIP
    correctness: Optional[bool]
    response_time_ms: float
    hint_count: int
    attempt_count: int
    metadata: Dict[str, Any]

class ActionType(Enum):
    TEACH_CONCEPT = 0  # Instructional content
    PRACTICE_PROBLEM = 1  # Practice exercise
    GIVE_HINT = 2  # Hint request
    ADVANCED_QUESTION = 3  # Challenge problem
    SKIP_REINFORCE = 4  # Review/skip
```

### Mapping Rules

**Raw Action → MQL Action**:

- Problem with no prior attempts → TEACH_CONCEPT (0)
- Problem with prior attempts → PRACTICE_PROBLEM (1)
- Hint request → GIVE_HINT (2)
- Problem marked as "challenge" → ADVANCED_QUESTION (3)
- Skip/review action → SKIP_REINFORCE (4)

**Reward Computation**:

```python
def compute_reward(
    correctness: bool,
    mastery_gain: float,
    engagement: float
) -> float:
    """
    Reward formula matching simulator:
    - Base reward for correctness: +1.0 if correct, -0.5 if incorrect
    - Bonus for mastery improvement: +2.0 * mastery_gain
    - Small shaping reward for engagement: +0.1 * engagement
    """
    base_reward = 1.0 if correctness else -0.5
    improvement_bonus = 2.0 * mastery_gain
    engagement_bonus = 0.1 * engagement

    return base_reward + improvement_bonus + engagement_bonus
```

## Correctness Properties

_A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees._

### Property 1: Dataset loading preserves temporal ordering

_For any_ student trajectory loaded from a dataset, the interactions should be ordered by timestamp in ascending order
**Validates: Requirements 1.3**

### Property 2: State dimensionality consistency

_For any_ extracted state vector, the dimensionality should be exactly 11 (mastery + engagement + 4-dim profile + 5-dim action)
**Validates: Requirements 2.4**

### Property 3: Action space mapping completeness

_For any_ interaction type in the dataset, there should exist a valid mapping to one of the 5 MQL actions
**Validates: Requirements 1.5**

### Property 4: Mastery monotonicity with correct responses

_For any_ sequence of correct responses, the estimated mastery should be non-decreasing
**Validates: Requirements 2.1, 2.2**

### Property 5: Context variable temporal consistency

_For any_ trajectory processed through GRU, the context at timestep t should depend only on interactions up to timestep t
**Validates: Requirements 3.4**

### Property 6: Propensity score positivity

_For any_ transition, the computed importance ratio β(τ) should be strictly positive
**Validates: Requirements 4.3**

### Property 7: ESS bounds

_For any_ pair of distributions, the normalized Effective Sample Size should be in the range [0, 1]
**Validates: Requirements 4.5**

### Property 8: Offline training convergence

_For any_ fixed replay buffer, repeated training iterations should cause the average TD error to decrease or stabilize
**Validates: Requirements 3.1**

### Property 9: Adaptation improves over meta-trained policy

_For any_ new student with sufficient data (>200 timesteps), the adapted policy should achieve equal or higher reward than the meta-trained policy
**Validates: Requirements 4.1, 4.4**

### Property 10: Cross-dataset state representation consistency

_For any_ two datasets with the same student performing the same actions, the extracted state vectors should be similar (within epsilon)
**Validates: Requirements 2.4, 5.3**

## Error Handling

### Dataset Loading Errors

1. **Missing Required Fields**

   - Error: `DatasetValidationError`
   - Handling: Log warning, skip malformed rows, continue with valid data
   - Validation: Check for required columns before processing

2. **Invalid Timestamps**

   - Error: `TimestampParseError`
   - Handling: Attempt multiple datetime formats, use row order as fallback
   - Validation: Ensure all timestamps are parseable

3. **Duplicate Student IDs**
   - Error: `DuplicateStudentError`
   - Handling: Merge trajectories by timestamp, log warning
   - Validation: Check for ID collisions during loading

### Feature Extraction Errors

1. **Insufficient History for Mastery Estimation**

   - Error: `InsufficientDataError`
   - Handling: Initialize mastery to prior (0.5), log warning
   - Validation: Require minimum 3 interactions for BKT

2. **Out-of-Range Feature Values**

   - Error: `FeatureRangeError`
   - Handling: Clip to valid range [0, 1], log warning
   - Validation: Assert all state components in [0, 1]

3. **Unknown Action Type**
   - Error: `UnknownActionError`
   - Handling: Map to closest action using heuristics, log warning
   - Validation: Maintain mapping coverage statistics

### Training Errors

1. **Empty Replay Buffer**

   - Error: `EmptyBufferError`
   - Handling: Raise exception, cannot train without data
   - Validation: Check buffer size before training

2. **NaN in Q-values**

   - Error: `NumericalInstabilityError`
   - Handling: Reset Q-network, reduce learning rate, log error
   - Validation: Check for NaN after each update

3. **Context Dimension Mismatch**
   - Error: `DimensionMismatchError`
   - Handling: Raise exception, indicates bug in GRU processing
   - Validation: Assert context shape matches expected

### Adaptation Errors

1. **Propensity Score Overflow**

   - Error: `PropensityOverflowError`
   - Handling: Clip β to maximum value (e.g., 10.0), log warning
   - Validation: Check β range before importance weighting

2. **Low ESS Warning**

   - Error: `LowESSWarning`
   - Handling: Increase proximal penalty λ, reduce reliance on old data
   - Validation: Log ESS value, warn if < 0.1

3. **Insufficient New Student Data**
   - Error: `InsufficientAdaptationDataError`
   - Handling: Skip adaptation, use meta-trained policy directly
   - Validation: Require minimum 50 timesteps for adaptation

## Testing Strategy

### Unit Tests

1. **Dataset Loaders**

   - Test parsing of sample files for each format
   - Test handling of malformed data
   - Test metadata extraction

2. **Feature Extractors**

   - Test mastery estimation with known sequences
   - Test engagement computation with edge cases
   - Test state vector dimensionality

3. **Replay Buffer**

   - Test add/sample operations
   - Test trajectory filtering
   - Test capacity limits

4. **Propensity Estimator**
   - Test logistic regression fitting
   - Test β computation
   - Test ESS calculation

### Property-Based Tests

Each correctness property will be implemented as a property-based test using a PBT library (e.g., Hypothesis for Python). The tests will generate random inputs and verify the properties hold.

**Example for Property 1 (Temporal Ordering)**:

```python
@given(st.lists(st.datetimes(), min_size=1))
def test_temporal_ordering(timestamps):
    """Property: Loaded trajectories preserve temporal order"""
    # Create mock dataset with random timestamps
    interactions = create_mock_interactions(timestamps)
    loader = ASSISTmentsLoader()
    trajectory = loader.load_from_interactions(interactions)

    # Check ordering
    for i in range(len(trajectory.interactions) - 1):
        assert trajectory.interactions[i].timestamp <= trajectory.interactions[i+1].timestamp
```

### Integration Tests

1. **End-to-End Pipeline**

   - Load sample dataset → Extract features → Train offline → Evaluate
   - Verify final metrics are reasonable

2. **Cross-Dataset Consistency**

   - Load same student from two datasets
   - Verify state representations are similar

3. **Adaptation Pipeline**
   - Meta-train on dataset A
   - Adapt to new students from dataset B
   - Verify adaptation improves performance

### Evaluation Metrics

1. **Offline Evaluation**

   - Average reward on held-out students
   - Final mastery levels
   - Sample efficiency (reward vs. data used)

2. **Adaptation Evaluation**

   - Few-shot performance (reward after 200 timesteps)
   - Adaptation speed (timesteps to reach threshold)
   - Robustness (performance variance across students)

3. **Comparison Metrics**
   - TD3 (no context) vs. TD3-context vs. MQL
   - Per-student-type breakdown
   - Statistical significance tests (t-test, effect size)

## Implementation Notes

### Dependencies

- `numpy`: Numerical computations
- `pandas`: Dataset loading and manipulation
- `scikit-learn`: Logistic regression for propensity scores
- `torch`: Neural networks for Q-function and GRU (if using deep networks)
- `hypothesis`: Property-based testing

### Performance Considerations

1. **Memory**: Replay buffer can be large (1M transitions ≈ 500MB)

   - Solution: Use memory-mapped files for large datasets
   - Solution: Implement buffer pruning strategies

2. **Computation**: GRU forward pass for every transition

   - Solution: Batch process trajectories
   - Solution: Cache context vectors

3. **I/O**: Loading large datasets
   - Solution: Use chunked reading with pandas
   - Solution: Implement dataset streaming

### Configuration

All hyperparameters should be configurable via YAML:

```yaml
dataset:
  format: "assistments" # assistments, kdd_cup, cognitive_tutor, csv
  train_path: "data/assistments_train.csv"
  test_path: "data/assistments_test.csv"
  validation_split: 0.2

feature_extraction:
  mastery_method: "bkt" # bkt, ema, irt
  engagement_weights:
    response_time: 0.4
    hint_usage: 0.3
    attempt_pattern: 0.3

training:
  n_iterations: 100000
  batch_size: 256
  learning_rate: 0.0003
  discount_factor: 0.95
  conservative_penalty: 0.1

adaptation:
  min_timesteps: 50
  max_timesteps: 200
  propensity_regularization: 0.1
  propensity_clip: 10.0
  n_adaptation_steps_vanilla: 10
  n_adaptation_steps_weighted: 200

evaluation:
  n_test_students: 30
  metrics: ["reward", "mastery", "sample_efficiency"]
```

## Future Enhancements

1. **Multi-skill modeling**: Extend state to track mastery per skill
2. **Temporal features**: Add time-of-day, day-of-week features
3. **Student demographics**: Incorporate age, grade level into profile
4. **Active learning**: Select which students to collect more data from
5. **Online fine-tuning**: Continuously update policy as new data arrives
