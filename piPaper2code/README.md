# PiPaper2Code: Policy-Gradient Motor Skill Learning Reproduction

An **enhanced** reproduction of "Policy-Gradient Reinforcement Learning as a General Theory of Practice-Based Motor Skill Learning," featuring improved code quality, type safety, and modular architecture.

## Overview

This project implements a policy-gradient reinforcement learning framework that learns motor skills through practice-based trials. The core insight is that **practice-based motor skill learning can be understood as policy-gradient RL**, a simple model-free method widely used in robotics and control.

### What Makes This Implementation Enhanced?

| Aspect | Paper2Code | PiPaper2Code |
|--------|------------|--------------|
| **Type Safety** | Minimal | Full Pydantic + mypy compliance |
| **Code Quality** | Standard | Black, isort, flake8 compliant |
| **Architecture** | Monolithic | Modular, composition-based |
| **Testing** | None | Test framework with pytest |
| **Documentation** | Basic | Comprehensive docstrings |
| **Dependencies** | Loose | Strict version requirements |
| **Configuration** | Hardcoded | Pydantic validation + YAML |

## Core Theory

### Policy-Gradient Theorem
```
∇_μ E[R] = E[R(a) · ∇_μ log π(a|μ, Σ)]
```

### Update Rules (from paper)

**Mean Update (Eq. 2):**
```
μ_{i+1} = μ_i + α · (R(a_i) - R̄) · Σ^{-1}(a_i - μ_i)
```

**Variance Update (Eq. 5):**
```
log(Σ²)_{i+1} = log(Σ²)_i + α · (R(a_i) - R̄) · ½[(a_i - μ_i)²/σ² - 1]
```

**Baseline Update (Eq. 3.1):**
```
R̄_{i+1} = (1 - β)R̄_i + β · R(a_i)  where β = 0.95
```

### Key Features
- **Trial-by-trial learning** (batch size = 1)
- **Reward Prediction Error** for variance reduction
- **PPO-style constraints** prevent divergence
- **State-dependent policies** (cursor task)
- **Rotated covariance** (skittles task)

## Implementation Structure

```
piPaper2code/
├── plans/
│   ├── comprehensive_plan.md    # Detailed project specification
│   └── design_spec.json         # Machine-readable design
│
├── src/
│   ├── config.py                # Pydantic configuration models
│   ├── main.py                  # Experiment orchestration
│   ├── tasks/                   # Task implementations
│   │   ├── base.py              # Abstract task interface
│   │   ├── skittles.py          # Skittles toppling task
│   │   ├── cursor.py            # Bimanual cursor task
│   │   └── arc.py               # Arc trajectory task
│   │
│   ├── rl/                      # Reinforcement learning core
│   │   ├── policy.py            # Gaussian policy implementation
│   │   ├── baseline.py          # RPE baseline tracker
│   │   └── core/                # Gradient computations
│   │       ├── updates.py       # Mean/variance gradients
│   │       └── ppo_constraints.py # PPO stability constraints
│   │
│   ├── training/                # Training pipeline
│   │   ├── trainer.py           # Training loop orchestration
│   │   └── utils.py             # Training utilities
│   │
│   ├── analysis/                # Analysis tools
│   │   ├── tnc_costs.py         # T-N-C cost decomposition
│   │   ├── bias_variance.py     # Bias-variance analysis
│   │   └── metrics.py           # Summary metrics
│   │
│   └── utils/                   # Utilities
│       ├── typing.py            # Type definitions
│       ├── logger.py            # Logging utilities
│       └── visualization.py     # Plotting utilities
│
├── tests/                       # Unit tests
├── config/                      # Configuration files
├── results/                     # Experiment outputs
├── pyproject.toml               # Project metadata
└── README.md                    # This file
```

## Usage

### Basic Usage

```bash
# Run skittles task for 2000 trials
python src/main.py --task skittles --epochs 2000

# Run cursor task for 2500 trials
python src/main.py --task cursor --epochs 2500

# Run arc task for 1000 trials
python src/main.py --task arc --epochs 1000
```

### Advanced Usage

```bash
# Custom seed
python src/main.py --task skittles --epochs 2000 --seed 123

# Save results to custom directory
python src/main.py --task skittles --epochs 2000 --results-dir custom_results

# With plotting
python src/main.py --task cursor --epochs 2500 --plot

# Run specific analysis
python src/main.py --task skittles --epochs 2000 --analysis tnc_costs
```

### Experimental Configuration

You can extend configuration by creating a custom YAML config:

```yaml
training:
  learning_rates:
    skittles: 0.07
    cursor: [0.1, 0.02]
    arc: 0.2
  trials:
    skittles: 2000
    cursor: 2500
    arc: 1000
  ppo_epsilon: 0.1
  baseline_beta: 0.95
```

## Tasks

### 1. Skittles-Toppling Task
- **Action Space**: 2D [launch_velocity, launch_angle]
- **Goal**: Throw ball to topple skittle
- **Learning Parameters**: α = 0.07, 2000 trials
- **Policy**: 5 parameters (2 mean + 2 log-var + 1 rotation)

### 2. De Novo Cursor Control Task
- **Action Space**: 4D [left_x, left_y, right_x, right_y]
- **Goal**: Control cursor via non-intuitive mapping
- **Learning Parameters**: α_mean = 0.1, α_var = 0.02, 2500 trials
- **Policy**: State-dependent via von Mises basis functions

### 3. Arc Precision Trajectory Task
- **Action Space**: 12D (6 subgoals × 2D)
- **Goal**: Guide cursor through narrow arc channel
- **Learning Parameters**: α = 0.2, 1000 trials
- **Policy**: Subgoal sequence optimization

## Analysis

### TNC Cost Decomposition
Characterizes learning progression:
- **T-Cost**: Translation cost (suboptimal mean)
- **N-Cost**: Norm cost (suboptimal variance magnitude)
- **C-Cost**: Covariance cost (suboptimal correlations)

### Bias-Variance Analysis
- **Bias**: Systematic error (squared mean deviation from target)
- **Variance**: Random error (variance around mean)

Paper finding: Most improvement comes from **variance reduction**, not bias reduction.

## Quality Assurance

### Code Quality
- [x] Type checking with mypy
- [x] Formatting with black
- [x] Imports sorted with isort
- [x] Linting with flake8
- [ ] Unit tests with pytest (framework ready)

### Reproducibility
- [x] Seeded random number generation
- [x] Configuration-driven experiments
- [x] Complete logging
- [ ] GPU acceleration (CPU-only currently)

## Comparison with Original Paper2Code

Our implementation improves upon the original in several ways:

1. **Stronger Type Safety**: All functions have type hints, configurations validated by Pydantic
2. **Better Modularity**: Components isolated, easier to extend
3. **Explicit Dependencies**: Clear module boundaries
4. **Stable Learning**: PPO constraints prevent divergence in trial-by-trial learning
5. **Complete Analysis**: TNC costs and bias-variance decomposition included
6. **Extensible**: Base classes allow easy addition of new tasks

## Dependencies

### Required
- Python 3.8+
- numpy >= 1.21.0
- torch >= 1.10.0
- pydantic >= 2.0.0
- pyyaml >= 6.0
- scipy >= 1.7.0
- matplotlib >= 3.4.0

### Development
- pytest >= 7.0.0
- black >= 22.0.0
- mypy >= 0.990

## References

- **Original Paper**: "Policy-Gradient Reinforcement Learning as a General Theory of Practice-Based Motor Skill Learning"
- **Paper2Code**: [arXiv:2504.17192](https://arxiv.org/abs/2504.17192)
- **Policy Gradient**: Williams, R. J. (1992). "Simple statistical gradient-following algorithms for connectionist reinforcement learning"
- **PPO**: Schulman et al. (2017). "Proximal Policy Optimization Algorithms"

## License

MIT License - see LICENSE file

## Contributing

This is a research reproduction. For errors or questions, please open issues.

---

*This reproduction is for educational and research purposes.*
