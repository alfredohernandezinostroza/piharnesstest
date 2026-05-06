# Enhanced PiPaper2Code Reproduction Plan
## Policy-Gradient RL for Motor Skill Learning

### Overview
This plan describes the reproduction of "Policy-Gradient Reinforcement Learning as a General Theory of Practice-Based Motor Skill Learning" from first principles, with improved code quality, type safety, and modular design.

---

## 1. Key Methodology from Paper

### Core Insight
Motivation: Practice-based motor skill learning can be modeled as **policy-gradient reinforcement learning**, a model-free RL method that learns by sampling actions and adjusting parameters based on reward signals (positive or negative prediction errors).

### Theoretical Framework (Equations from Paper)

**Policy Definition:**
- Parameterized Gaussian policy: π(a|s) ~ N(μ, Σ)
- Policy parameters θ = {μ, log(Σ)}

**Policy Gradient Theorem:**
```
∇_θ E[R] = E[R(a,s) ∇_θ log π(a|s)]
```

**Update Rules:**

1. **Mean Update** (Eq. 2 in paper):
   ```
   μ_{i+1} = μ_i + α (R(a_i) - R̄_i) Σ^{-1} (a_i - μ_i)
   ```

2. **Variance Update** (Eq. 3-5 in paper):
   ```
   log(Σ²)_{i+1} = log(Σ²)_i + α (R(a_i) - R̄_i) · 0.5 · [(a_i - μ_i)²/σ² - 1]
   ```

3. **Baseline Update** (Eq. 3.1):
   ```
   R̄_{i+1} = (1 - β)R̄_i + β R(a_i) where β = 0.95
   ```

### Key Features
- **Trial-by-trial learning** (batch size = 1)
- **Reward prediction error (RPE)**: R(a) - R̄, for variance reduction
- **PPO-like constraint** on mean updates to prevent instability
- **State-dependent policies** for cursor/control tasks

---

## 2. Simulated Tasks to Implement

### Task 1: Skittles-Toppling Throw
**Setup:**
- Ball suspended by string from central post
- Participants throw ball to topple a skittle
- Actions: launch angle (θ) and velocity (v)
- Reward: negative minimum distance to skittle

**Physics Parameters:**
- Paddle length: 0.4 m
- Ball mass: 0.1 kg
- Spring stiffness: 1.0 N/m
- Skittle position: x=0.25m, y=1.2m

**Policy Parameters (5 total):**
- Mean: [v, θ] (2 params)
- Covariance: 2 log-eigenvalues + 1 rotation angle

### Task 2: De Novo Cursor Control
**Setup:**
- Bimanual cursor control with non-intuitive mapping
- Participants use left/right hands to control cursor
- Target-based learning (state-dependent policy)

**Action Space:** 4D [left_x, left_y, right_x, right_y]

**Policy Structure:**
- Mean: Weighted sum of von Mises basis functions (31 basis = 31 params)
- Variance: 4 log-variance parameters (one per dimension)

**Learning Parameters:**
- Mean learning rate: α_mean = 0.1
- Variance learning rate: α_var = 0.02
- Trials: 2,500

### Task 3: Arc Precision Task
**Setup:**
- Wrist-driven cursor movement through arc-shaped channel
- Requires smooth, precise trajectory
- Participants minimize trials that exit channel

**Subgoal-Based Control:**
- 6 subgoals of 2D coordinates
- Movement duration: 780ms
- Subgoal update: every 130ms
- Control horizon: 280ms

**Action Space:** 12D [x1,y1,x2,y2,x3,y3,x4,y4,x5,y5,x6,y6]

**Reward Composition:**
- Endpoint accuracy: distance to target
- Channel constraint: penalty for leaving arc
- Smoothness: jerk penalty

**Learning Parameters:**
- Learning rate: α = 0.2 for both mean and variance
- Trials: 1,000

---

## 3. Enhanced Architecture Design

### Design Principles (Improvements over Original)
1. **Strong Type Hints:** Full typing with pydantic models for config
2. **Composition over Inheritance:** Cleaner task isolation
3. **Dependency Injection:** Testable, swappable components
4. **Explicit Gradients:** Debuggable gradient computations
5. **Progress Tracking:** Built-in metrics and logging
6. **Modular Analysis:** Reusable statistical analysis utilities
7. **Config-Driven:** No hardcoded constants

### File Structure

```
piPaper2code/
├── plans/
│   ├── comprehensive_plan.md              # This document
│   ├── design_spec.json                   # Machine-readable design
│   └── api_spec.yaml                      # OpenAPI specification
│
├── src/
│   ├── config.py                           # Pydantic configuration models
│   ├── main.py                             # Experiment orchestration
│   ├── tasks/
│   │   ├── __init__.py
│   │   ├── base.py                         # Abstract task interface
│   │   ├── skittles.py                     # Skittles-toppling task
│   │   ├── cursor.py                       # Bimanual cursor task
│   │   └── arc.py                          # Arc trajectory task
│   │
│   ├── rl/
│   │   ├── __init__.py
│   │   ├── policy.py                       # Gaussian policy implementation
│   │   ├── baseline.py                     # Running baseline tracker
│   │   └── core/
│   │       ├── __init__.py
│   │       ├── updates.py                  # Gradient computations
│   │       └── ppo_constraints.py          # PPO-style stability
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                      # Training loop orchestration
│   │   └── utils.py                        # Training utilities
│   │
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── tnc_costs.py                    # T-N-C cost decomposition
│   │   ├── bias_variance.py                # Bias-variance decomposition
│   │   └── metrics.py                      # General metrics computation
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logger.py                       # Logging utilities
│       ├── visualization.py                # Plotting utilities
│       └── typing.py                       # Type definitions
│
├── tests/
│   ├── test_skittles.py
│   ├── test_cursor.py
│   ├── test_arc.py
│   ├── test_policy.py
│   ├── test_updates.py
│   └── conftest.py
│
├── config/
│   └── default.yaml                         # Default configuration
│
├── pyproject.toml                           # Project metadata & dependencies
└── README.md                                # Documentation
```

---

## 4. Key Data Structures

### Core Types (typing.py)
```python
@dataclass
class Action:
    """Represents an action in action space."""
    values: np.ndarray  # Shape: (action_dim,)
    
@dataclass
class TrialResult:
    """Result from executing a trial."""
    action: Action
    reward: float
    state: Optional[np.ndarray] = None

@dataclass
class PolicyState:
    """Complete policy parameter state."""
    mean: np.ndarray           # Shape: (action_dim,)
    log_var: np.ndarray        # Shape: (action_dim,)
    rotation: Optional[float]  # Skittles-specific rotation angle
    
@dataclass
class LearningHistory:
    """Tracks learning progression."""
    rewards: List[float]
    means: List[np.ndarray]
    variances: List[np.ndarray]
```

### Configuration Model (config.py)
```python
class TrainingConfig(BaseModel):
    learning_rates: Dict[str, float]
    trials: Dict[str, int]
    baseline_beta: float = 0.95
    ppo_epsilon: float = 0.1
    block_size: int = 60

class SkittlesConfig(BaseModel):
    physics_params: Dict[str, float]
    policy_params: Dict[str, Any]
    
class CursorConfig(BaseModel):
    action_dim: int = 4
    basis_functions: Dict[str, Any]
    learnable_variance: bool = True
    
class ArcConfig(BaseModel):
    submovements: int = 6
    submovement_duration_ms: int = 130
    reward_weights: Dict[str, float]
```

---

## 5. Implementation Plan

### Phase 1: Core Framework (Days 1-2)
1. Set up project structure and dependencies
2. Implement Pydantic configuration models
3. Create task base class and abstract interfaces
4. Implement Gaussian policy class
5. Implement gradient update functions

### Phase 2: Task Implementations (Days 3-5)
1. Skittles task with physics simulation
2. Cursor task with basis function parameterization
3. Arc task with subgoal sequence generation
4. Add reward functions for each task

### Phase 3: Training Pipeline (Days 5-7)
1. Implement Trainer class with trial loop
2. Add baseline tracking (running average)
3. Implement PPO-style gradient clipping
4. Add progress logging and checkpointing

### Phase 4: Analysis Suite (Days 7-9)
1. TNC cost decomposition (translation, norm, covariance)
2. Bias-variance decomposition
3. Integration with training outputs
4. Statistical comparison utilities

### Phase 5: Testing & Validation (Days 9-10)
1. Unit tests for all components
2. Integration tests for full training runs
3. Validation against paper results
4. Documentation completion

---

## 6. Gradient Computation Details

### Mean Gradient (from Policy)
```python
def compute_mean_gradient(action, mean, log_var, rpe, action_dims):
    """Computes ∇_μ E[R] = E[R(a)∇_μ log π(a|μ)]."""
    # ∇_μ log π = Σ^{-1}(a - μ)
    inv_cov = torch.exp(-log_var.unsqueeze(0))  # [1, dim]
    diff = action.unsqueeze(0) - mean  # [1, dim]
    gradient = (inv_cov * diff * rpe).squeeze(0)
    return gradient
```

### Variance Gradient
```python
def compute_variance_gradient(action, mean, log_var, rpe):
    """Computes ∇_ν E[R] for log-variance parameters."""
    # ∇_log_var log π = 0.5 * [((a-μ)² / σ²) - 1]
    inv_var = torch.exp(-log_var.unsqueeze(0))  # [1, dim]
    squared_diff = (action.unsqueeze(0) - mean) ** 2  # [1, dim]
    gradient = 0.5 * (inv_var * squared_diff - 1.0) * rpe
    return gradient.squeeze(0)
```

### PPO-Style Clipping
```python
def apply_ppo_constraint(gradient, mean, std, epsilon=0.1):
    """Clips gradient magnitude to prevent instability."""
    max_update = epsilon * std * np.sqrt(len(mean))
    grad_norm = np.linalg.norm(gradient)
    if grad_norm > max_update:
        return gradient * max_update / grad_norm
    return gradient
```

---

## 7. Expected Results (from Paper)

### Skittles Task
- Trial convergence: ~2,000 trials
- Pattern: Rapid T-cost reduction, gradual N/C-cost reduction
- Matches: Human learning timescale and decomposition pattern

### Cursor Task
- Trial convergence: ~2,500 trials
- Initial performance gap with random initialize (resolved by subject-specific init)
- Most improvement via variance reduction

### Arc Task
- Trial convergence: ~1,000 trials
- Improvement primarily through reduced movement variability
- Successful channel maintenance improves over blocks

---

## 8. Improvements Over Original Paper2Code

1. **Type-Strong Foundation:** Pydantic + mypy compliance
2. **Better Separation of Concerns:** Clear task/policy/update boundaries
3. **Explicit API Contracts:** Clear method signatures and type hints
4. **Testability:** Mock-friendly designs for all components
5. **Extensibility:** Base classes designed for easy task extension
6. **Debuggability:** Detailed logging and gradient inspection
7. **Reproducibility:** Seeded random number generation, config-driven experiments
8. **Documentation:** Comprehensive docstrings and inline explanations

---

## 9. Dependencies

### Python Packages
- `numpy >= 1.21.0` - Numerical computations
- `torch >= 1.10.0` - Automatic differentiation
- `pydantic >= 2.0.0` - Configuration validation
- `pyyaml >= 6.0` - YAML config parsing
- `scipy >= 1.7.0` - Optimization for TNC analysis
- `matplotlib >= 3.4.0` - Plotting utilities
- `setuptools, pip, wheel` - Build dependencies

### Testing
- `pytest >= 7.0.0` - Test framework
- `hypothesis >= 6.0.0` - Property-based testing

---

## 10. Execution Commands

### Training (Skittles)
```bash
python src/main.py --task skittles --config config/default.yaml --epochs 2000
```

### Training (Cursor)
```bash
python src/main.py --task cursor --config config/default.yaml --epochs 2500 --init-subject
```

### Training (Arc)
```bash
python src/main.py --task arc --config config/default.yaml --epochs 1000
```

### Analysis (Skittles)
```bash
python src/main.py --task skittles --mode analysis --results <path-to-history>
```

### Testing
```bash
pytest tests/ -v
```

---

## 11. Quality Metrics

### Code Quality
- Type coverage: 100%
- Docstring coverage: All public methods documented
- Test coverage: >80% for core logic
- Passes: black, isort, flake8, mypy

### Scientific Validity
- Reproduction of key results within paper-accepted variance
- T/N/C cost patterns match human learning curves
- Convergence times align with empirical findings
- Bias-variance decomposition behavior verified

