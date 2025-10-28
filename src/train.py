"""
Training script for TD3 agent with gymnasium environments.

This script provides a comprehensive training pipeline with:
- Multiple environment support (continuous and discrete)
- Progress tracking and visualization
- Model checkpointing
- Configuration management
"""

import argparse
import os
import sys
import yaml
import logging
from typing import Dict, Any, Optional, List
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

import gymnasium as gym
from gymnasium.wrappers import RecordEpisodeStatistics
import torch

from agents.td3 import TD3Agent, TD3Config
from utils.logger import setup_logger
from utils.visualization import plot_training_progress, create_training_dashboard


class EnvironmentManager:
    """Manages different gymnasium environments and their configurations."""
    
    ENVIRONMENTS = {
        # Continuous control environments
        'Pendulum-v1': {
            'type': 'continuous',
            'max_action': 2.0,
            'max_steps': 200,
            'description': 'Inverted pendulum swing-up task'
        },
        'MountainCarContinuous-v0': {
            'type': 'continuous', 
            'max_action': 1.0,
            'max_steps': 1000,
            'description': 'Continuous mountain car task'
        },
        'LunarLanderContinuous-v2': {
            'type': 'continuous',
            'max_action': 1.0,
            'max_steps': 1000,
            'description': 'Continuous lunar lander task'
        },
        'BipedalWalker-v3': {
            'type': 'continuous',
            'max_action': 1.0,
            'max_steps': 1600,
            'description': 'Bipedal walker task'
        },
        # Discrete environments (for comparison)
        'CartPole-v1': {
            'type': 'discrete',
            'max_action': None,
            'max_steps': 500,
            'description': 'Cart pole balancing task'
        },
        'MountainCar-v0': {
            'type': 'discrete',
            'max_action': None,
            'max_steps': 200,
            'description': 'Mountain car task'
        },
        'LunarLander-v2': {
            'type': 'discrete',
            'max_action': None,
            'max_steps': 1000,
            'description': 'Lunar lander task'
        }
    }
    
    @classmethod
    def get_env_info(cls, env_name: str) -> Dict[str, Any]:
        """Get environment information."""
        if env_name not in cls.ENVIRONMENTS:
            raise ValueError(f"Environment {env_name} not supported. Available: {list(cls.ENVIRONMENTS.keys())}")
        return cls.ENVIRONMENTS[env_name]
    
    @classmethod
    def create_env(cls, env_name: str, render_mode: Optional[str] = None) -> gym.Env:
        """Create and configure environment."""
        env_info = cls.get_env_info(env_name)
        
        env = gym.make(env_name, render_mode=render_mode)
        env = RecordEpisodeStatistics(env)
        
        return env


class Trainer:
    """Main training class for TD3 agent."""
    
    def __init__(self, config_path: Optional[str] = None, **kwargs):
        """
        Initialize trainer.
        
        Args:
            config_path: Path to YAML configuration file
            **kwargs: Override configuration parameters
        """
        self.config = self._load_config(config_path, **kwargs)
        self.logger = setup_logger(self.config.get('log_level', 'INFO'))
        
        # Create output directories
        self.output_dir = Path(self.config.get('output_dir', 'outputs'))
        self.output_dir.mkdir(exist_ok=True)
        (self.output_dir / 'models').mkdir(exist_ok=True)
        (self.output_dir / 'plots').mkdir(exist_ok=True)
        (self.output_dir / 'logs').mkdir(exist_ok=True)
        
        # Initialize environment and agent
        self.env_name = self.config['environment']
        self.env = EnvironmentManager.create_env(self.env_name)
        self.env_info = EnvironmentManager.get_env_info(self.env_name)
        
        if self.env_info['type'] != 'continuous':
            raise ValueError(f"TD3 requires continuous action space. {self.env_name} has discrete actions.")
        
        # Get environment dimensions
        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.shape[0]
        max_action = self.env_info['max_action']
        
        # Initialize TD3 agent
        td3_config = TD3Config(**self.config.get('td3', {}))
        self.agent = TD3Agent(state_dim, action_dim, max_action, td3_config)
        
        # Training statistics
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.losses: Dict[str, List[float]] = {'actor_loss': [], 'critic_loss': []}
        
        self.logger.info(f"Initialized trainer for {self.env_name}")
        self.logger.info(f"State dim: {state_dim}, Action dim: {action_dim}, Max action: {max_action}")
    
    def _load_config(self, config_path: Optional[str], **kwargs) -> Dict[str, Any]:
        """Load configuration from file and override with kwargs."""
        config = {
            'environment': 'Pendulum-v1',
            'max_episodes': 1000,
            'eval_frequency': 100,
            'save_frequency': 500,
            'log_frequency': 10,
            'output_dir': 'outputs',
            'log_level': 'INFO',
            'td3': {}
        }
        
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                file_config = yaml.safe_load(f)
                config.update(file_config)
        
        # Override with kwargs
        config.update(kwargs)
        return config
    
    def train(self) -> None:
        """Main training loop."""
        self.logger.info("Starting training...")
        
        max_episodes = self.config['max_episodes']
        eval_frequency = self.config['eval_frequency']
        save_frequency = self.config['save_frequency']
        log_frequency = self.config['log_frequency']
        
        best_reward = float('-inf')
        
        for episode in range(max_episodes):
            episode_reward, episode_length = self._train_episode()
            
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            
            # Logging
            if episode % log_frequency == 0:
                avg_reward = np.mean(self.episode_rewards[-log_frequency:])
                avg_length = np.mean(self.episode_lengths[-log_frequency:])
                self.logger.info(
                    f"Episode {episode:4d} | "
                    f"Reward: {episode_reward:8.2f} | "
                    f"Avg Reward: {avg_reward:8.2f} | "
                    f"Length: {episode_length:4d} | "
                    f"Avg Length: {avg_length:6.1f} | "
                    f"Steps: {self.agent.total_steps:6d}"
                )
            
            # Evaluation
            if episode % eval_frequency == 0 and episode > 0:
                eval_reward = self._evaluate()
                self.logger.info(f"Evaluation reward: {eval_reward:.2f}")
                
                if eval_reward > best_reward:
                    best_reward = eval_reward
                    self._save_model(f"best_model_episode_{episode}.pth")
            
            # Save checkpoint
            if episode % save_frequency == 0 and episode > 0:
                self._save_model(f"checkpoint_episode_{episode}.pth")
                self._plot_training_progress()
        
        self.logger.info("Training completed!")
        self._save_final_results()
    
    def _train_episode(self) -> tuple[float, int]:
        """Train for one episode."""
        state, _ = self.env.reset()
        episode_reward = 0
        episode_length = 0
        
        max_steps = self.env_info['max_steps']
        
        for step in range(max_steps):
            # Select action
            action = self.agent.select_action(state, add_noise=True)
            
            # Take step
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # Store transition
            self.agent.replay_buffer.add(state, action, reward, next_state, done)
            
            # Update agent
            losses = self.agent.update()
            if losses:
                for key, value in losses.items():
                    if key in self.losses:
                        self.losses[key].append(value)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            self.agent.total_steps += 1
            
            if done:
                break
        
        return episode_reward, episode_length
    
    def _evaluate(self, num_episodes: int = 5) -> float:
        """Evaluate the agent."""
        eval_env = EnvironmentManager.create_env(self.env_name)
        total_rewards = []
        
        for _ in range(num_episodes):
            state, _ = eval_env.reset()
            episode_reward = 0
            
            for _ in range(self.env_info['max_steps']):
                action = self.agent.select_action(state, add_noise=False)
                state, reward, terminated, truncated, _ = eval_env.step(action)
                episode_reward += reward
                
                if terminated or truncated:
                    break
            
            total_rewards.append(episode_reward)
        
        eval_env.close()
        return np.mean(total_rewards)
    
    def _save_model(self, filename: str) -> None:
        """Save the agent model."""
        filepath = self.output_dir / 'models' / filename
        self.agent.save(str(filepath))
    
    def _plot_training_progress(self) -> None:
        """Plot and save training progress."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Episode rewards
        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True)
        
        # Moving average rewards
        if len(self.episode_rewards) > 10:
            window = min(100, len(self.episode_rewards) // 10)
            moving_avg = np.convolve(self.episode_rewards, np.ones(window)/window, mode='valid')
            axes[0, 1].plot(moving_avg)
            axes[0, 1].set_title(f'Moving Average Rewards (window={window})')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Average Reward')
            axes[0, 1].grid(True)
        
        # Episode lengths
        axes[1, 0].plot(self.episode_lengths)
        axes[1, 0].set_title('Episode Lengths')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Steps')
        axes[1, 0].grid(True)
        
        # Losses
        if self.losses['actor_loss']:
            axes[1, 1].plot(self.losses['actor_loss'], label='Actor Loss', alpha=0.7)
        if self.losses['critic_loss']:
            axes[1, 1].plot(self.losses['critic_loss'], label='Critic Loss', alpha=0.7)
        axes[1, 1].set_title('Training Losses')
        axes[1, 1].set_xlabel('Update Step')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'plots' / 'training_progress.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _save_final_results(self) -> None:
        """Save final training results."""
        # Save training data
        results = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'losses': self.losses,
            'config': self.config,
            'total_steps': self.agent.total_steps
        }
        
        import json
        with open(self.output_dir / 'logs' / 'training_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        # Final plots
        self._plot_training_progress()
        
        # Save final model
        self._save_model('final_model.pth')
        
        self.logger.info(f"Results saved to {self.output_dir}")


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description='Train TD3 agent')
    parser.add_argument('--env', type=str, default='Pendulum-v1', 
                       help='Environment name')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    parser.add_argument('--output-dir', type=str, default='outputs',
                       help='Output directory')
    parser.add_argument('--render', action='store_true',
                       help='Render environment during training')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = Trainer(
        config_path=args.config,
        environment=args.env,
        max_episodes=args.episodes,
        output_dir=args.output_dir
    )
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()
