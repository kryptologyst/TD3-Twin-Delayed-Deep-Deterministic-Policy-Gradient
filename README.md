# TD3 Twin Delayed Deep Deterministic Policy Gradient

A well-structured implementation of the TD3 algorithm with comprehensive features for reinforcement learning research and applications.

## Features

- **Modern Architecture**: Built with PyTorch, gymnasium, and current best practices
- **Type Safety**: Full type hints and comprehensive docstrings
- **Multiple Environments**: Support for continuous control tasks (Pendulum, MountainCar, LunarLander, BipedalWalker)
- **Comprehensive Logging**: Built-in logging with TensorBoard and Weights & Biases support
- **Visualization**: Rich training progress plots and interactive dashboards
- **CLI Interface**: Easy-to-use command-line interface for training and evaluation
- **Configuration Management**: YAML-based configuration system
- **Model Checkpointing**: Automatic saving and loading of trained models
- **Extensible Design**: Clean, modular codebase for easy extension

## Requirements

- Python 3.10+
- PyTorch 2.0+
- gymnasium 0.29+
- matplotlib, seaborn, plotly
- pyyaml, tqdm, rich

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/TD3-Twin-Delayed-Deep-Deterministic-Policy-Gradient.git
cd TD3-Twin-Delayed-Deep-Deterministic-Policy-Gradient
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python cli.py list
```

## Quick Start

### Training

Train a TD3 agent on the Pendulum environment:

```bash
python cli.py train --env Pendulum-v1 --episodes 1000
```

Train with custom configuration:

```bash
python cli.py train --env MountainCarContinuous-v0 --config config/custom.yaml --episodes 2000
```

### Evaluation

Evaluate a trained model:

```bash
python cli.py evaluate --model-path outputs/models/best_model.pth --env Pendulum-v1 --episodes 20
```

### Visualization

Create training progress plots:

```bash
python cli.py visualize --results-path outputs/logs/training_results.json
```

Create comprehensive dashboard:

```bash
python cli.py visualize --results-path outputs/logs/training_results.json --dashboard
```

### Comparison

Compare multiple training runs:

```bash
python cli.py compare --results-paths run1.json run2.json --names "Default" "Custom"
```

## Project Structure

```
0249_Twin_delayed_DDPG/
├── src/
│   ├── agents/
│   │   └── td3.py              # TD3 agent implementation
│   ├── utils/
│   │   ├── logger.py           # Logging utilities
│   │   └── visualization.py   # Plotting and visualization
│   └── train.py                # Training script
├── config/
│   └── default.yaml            # Default configuration
├── notebooks/                  # Jupyter notebooks for analysis
├── tests/                      # Unit tests
├── outputs/                    # Training outputs
│   ├── models/                 # Saved models
│   ├── plots/                  # Generated plots
│   └── logs/                   # Training logs
├── cli.py                      # Command-line interface
├── requirements.txt            # Dependencies
├── .gitignore                  # Git ignore rules
└── README.md                   # This file
```

## Configuration

The training process can be configured using YAML files. See `config/default.yaml` for all available options:

```yaml
# Environment settings
environment: "Pendulum-v1"
max_episodes: 1000

# TD3 hyperparameters
td3:
  hidden_size: 256
  learning_rate_actor: 1e-4
  learning_rate_critic: 1e-3
  batch_size: 100
  gamma: 0.99
  tau: 0.005
  policy_noise: 0.2
  noise_clip: 0.5
  policy_delay: 2
  exploration_noise: 0.1
```

## Supported Environments

### Continuous Control (TD3 Compatible)
- **Pendulum-v1**: Inverted pendulum swing-up task
- **MountainCarContinuous-v0**: Continuous mountain car task
- **LunarLanderContinuous-v2**: Continuous lunar lander task
- **BipedalWalker-v3**: Bipedal walker task

### Discrete Control (For Comparison)
- **CartPole-v1**: Cart pole balancing task
- **MountainCar-v0**: Mountain car task
- **LunarLander-v2**: Lunar lander task

## Training Progress

The training process provides comprehensive monitoring:

- **Episode Rewards**: Track learning progress over time
- **Episode Lengths**: Monitor exploration efficiency
- **Loss Curves**: Visualize actor and critic losses
- **Performance Statistics**: Mean, std, min, max rewards
- **Configuration Display**: Current hyperparameters

## 🔧 Advanced Usage

### Custom Environments

To add support for new environments, modify the `EnvironmentManager` class in `src/train.py`:

```python
ENVIRONMENTS = {
    'YourEnv-v0': {
        'type': 'continuous',
        'max_action': 1.0,
        'max_steps': 1000,
        'description': 'Your custom environment'
    }
}
```

### Custom Agent Configuration

Create custom TD3 configurations:

```python
from agents.td3 import TD3Config

custom_config = TD3Config(
    hidden_size=512,
    learning_rate_actor=5e-5,
    learning_rate_critic=1e-4,
    batch_size=256,
    policy_delay=4
)
```

### Programmatic Training

```python
from src.train import Trainer

trainer = Trainer(
    environment='Pendulum-v1',
    max_episodes=1000,
    output_dir='my_experiment'
)
trainer.train()
```

## Testing

Run unit tests:

```bash
python -m pytest tests/
```

Run with coverage:

```bash
python -m pytest tests/ --cov=src/
```

## Performance Tips

1. **GPU Acceleration**: The code automatically detects and uses CUDA if available
2. **Batch Size**: Larger batch sizes generally improve stability but require more memory
3. **Learning Rates**: Lower learning rates for actor networks improve stability
4. **Policy Delay**: Higher delays reduce policy update frequency, improving critic convergence
5. **Exploration Noise**: Adjust based on environment action space scale

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed with `pip install -r requirements.txt`
2. **CUDA Issues**: Set `device="cpu"` in agent initialization if GPU problems occur
3. **Memory Issues**: Reduce `batch_size` or `buffer_size` in configuration
4. **Environment Errors**: Verify environment name with `python cli.py list`

### Debug Mode

Enable debug logging:

```bash
python cli.py train --env Pendulum-v1 --log-level DEBUG
```

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make changes and add tests
4. Run tests: `python -m pytest tests/`
5. Commit changes: `git commit -m "Add feature"`
6. Push to branch: `git push origin feature-name`
7. Submit a pull request

## References

- [TD3 Paper](https://arxiv.org/abs/1802.09477): "Addressing Function Approximation Error in Actor-Critic Methods"
- [DDPG Paper](https://arxiv.org/abs/1509.02971): "Continuous Control with Deep Reinforcement Learning"
- [OpenAI Gym](https://gymnasium.farama.org/): The gymnasium library for RL environments

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI for the original DDPG algorithm
- Fujimoto et al. for the TD3 improvements
- The gymnasium team for the excellent RL environment library
- PyTorch team for the deep learning framework

 
# TD3-Twin-Delayed-Deep-Deterministic-Policy-Gradient
