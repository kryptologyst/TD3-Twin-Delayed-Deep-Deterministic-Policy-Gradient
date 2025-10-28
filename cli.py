#!/usr/bin/env python3
"""
Command-line interface for TD3 training and evaluation.

This script provides a user-friendly CLI for:
- Training TD3 agents on various environments
- Evaluating trained models
- Comparing different configurations
- Visualizing results
"""

import argparse
import sys
import os
from pathlib import Path
import yaml
import json

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from train import Trainer
from agents.td3 import TD3Agent, TD3Config
from utils.visualization import plot_training_progress, create_training_dashboard, plot_comparison


def list_environments():
    """List all available environments."""
    from train import EnvironmentManager
    
    print("Available Environments:")
    print("=" * 50)
    
    for env_name, info in EnvironmentManager.ENVIRONMENTS.items():
        print(f"Name: {env_name}")
        print(f"Type: {info['type']}")
        print(f"Description: {info['description']}")
        print(f"Max Steps: {info['max_steps']}")
        if info['type'] == 'continuous':
            print(f"Max Action: {info['max_action']}")
        print("-" * 30)


def train_command(args):
    """Execute training command."""
    print(f"Starting TD3 training on {args.env}")
    print(f"Episodes: {args.episodes}")
    print(f"Output directory: {args.output_dir}")
    
    # Create trainer
    trainer = Trainer(
        config_path=args.config,
        environment=args.env,
        max_episodes=args.episodes,
        output_dir=args.output_dir,
        log_level=args.log_level
    )
    
    # Train
    trainer.train()
    
    print("Training completed!")


def evaluate_command(args):
    """Execute evaluation command."""
    if not args.model_path:
        print("Error: Model path is required for evaluation")
        return
    
    print(f"Evaluating model: {args.model_path}")
    
    # Load configuration
    config_path = args.config or 'config/default.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create environment
    from train import EnvironmentManager
    env = EnvironmentManager.create_env(args.env)
    env_info = EnvironmentManager.get_env_info(args.env)
    
    # Initialize agent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = env_info['max_action']
    
    agent = TD3Agent(state_dim, action_dim, max_action)
    agent.load(args.model_path)
    
    # Evaluate
    total_rewards = []
    num_episodes = args.episodes or 10
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        for step in range(env_info['max_steps']):
            action = agent.select_action(state, add_noise=False)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        total_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}")
    
    avg_reward = sum(total_rewards) / len(total_rewards)
    std_reward = (sum((r - avg_reward) ** 2 for r in total_rewards) / len(total_rewards)) ** 0.5
    
    print(f"\nEvaluation Results:")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Min Reward: {min(total_rewards):.2f}")
    print(f"Max Reward: {max(total_rewards):.2f}")


def visualize_command(args):
    """Execute visualization command."""
    if not args.results_path:
        print("Error: Results path is required for visualization")
        return
    
    # Load results
    with open(args.results_path, 'r') as f:
        results = json.load(f)
    
    rewards = results.get('episode_rewards', [])
    lengths = results.get('episode_lengths', [])
    losses = results.get('losses', {})
    config = results.get('config', {})
    
    if args.dashboard:
        create_training_dashboard(rewards, lengths, losses, config)
    else:
        plot_training_progress(rewards, lengths, losses, args.save_path)


def compare_command(args):
    """Execute comparison command."""
    if not args.results_paths:
        print("Error: At least one results path is required for comparison")
        return
    
    # Load all results
    results_dict = {}
    for i, path in enumerate(args.results_paths):
        with open(path, 'r') as f:
            results = json.load(f)
            run_name = args.names[i] if i < len(args.names) else f"Run_{i+1}"
            results_dict[run_name] = {
                'rewards': results.get('episode_rewards', []),
                'lengths': results.get('episode_lengths', []),
                'losses': results.get('losses', {})
            }
    
    plot_comparison(results_dict, args.save_path)


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description='TD3 Training and Evaluation CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train on Pendulum environment
  python cli.py train --env Pendulum-v1 --episodes 1000
  
  # Train with custom config
  python cli.py train --env MountainCarContinuous-v0 --config config/custom.yaml
  
  # Evaluate trained model
  python cli.py evaluate --model-path outputs/models/best_model.pth --env Pendulum-v1
  
  # Visualize training results
  python cli.py visualize --results-path outputs/logs/training_results.json
  
  # Compare multiple training runs
  python cli.py compare --results-paths run1.json run2.json --names "Run 1" "Run 2"
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # List environments command
    list_parser = subparsers.add_parser('list', help='List available environments')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train TD3 agent')
    train_parser.add_argument('--env', type=str, default='Pendulum-v1',
                             help='Environment name')
    train_parser.add_argument('--episodes', type=int, default=1000,
                             help='Number of training episodes')
    train_parser.add_argument('--config', type=str, default=None,
                             help='Path to configuration file')
    train_parser.add_argument('--output-dir', type=str, default='outputs',
                             help='Output directory')
    train_parser.add_argument('--log-level', type=str, default='INFO',
                             choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                             help='Logging level')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate trained model')
    eval_parser.add_argument('--model-path', type=str, required=True,
                            help='Path to trained model')
    eval_parser.add_argument('--env', type=str, default='Pendulum-v1',
                            help='Environment name')
    eval_parser.add_argument('--episodes', type=int, default=10,
                            help='Number of evaluation episodes')
    eval_parser.add_argument('--config', type=str, default=None,
                            help='Path to configuration file')
    
    # Visualize command
    viz_parser = subparsers.add_parser('visualize', help='Visualize training results')
    viz_parser.add_argument('--results-path', type=str, required=True,
                           help='Path to training results JSON file')
    viz_parser.add_argument('--dashboard', action='store_true',
                           help='Create comprehensive dashboard')
    viz_parser.add_argument('--save-path', type=str, default=None,
                           help='Path to save visualization')
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare multiple training runs')
    compare_parser.add_argument('--results-paths', type=str, nargs='+', required=True,
                               help='Paths to training results JSON files')
    compare_parser.add_argument('--names', type=str, nargs='*',
                               help='Names for each run')
    compare_parser.add_argument('--save-path', type=str, default=None,
                               help='Path to save comparison plot')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    try:
        if args.command == 'list':
            list_environments()
        elif args.command == 'train':
            train_command(args)
        elif args.command == 'evaluate':
            evaluate_command(args)
        elif args.command == 'visualize':
            visualize_command(args)
        elif args.command == 'compare':
            compare_command(args)
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
