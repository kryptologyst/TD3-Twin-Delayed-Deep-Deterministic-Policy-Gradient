"""
Twin Delayed Deep Deterministic Policy Gradient (TD3) Agent

This module implements the TD3 algorithm with modern best practices including:
- Type hints and comprehensive docstrings
- Gymnasium compatibility
- Configurable hyperparameters
- Proper error handling
- Logging and monitoring capabilities
"""

from typing import Tuple, Optional, Dict, Any, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import deque
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TD3Config:
    """Configuration class for TD3 hyperparameters."""
    
    # Network architecture
    hidden_size: int = 256
    learning_rate_actor: float = 1e-4
    learning_rate_critic: float = 1e-3
    
    # Training parameters
    batch_size: int = 100
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    
    # TD3 specific parameters
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    exploration_noise: float = 0.1
    
    # Training schedule
    max_episodes: int = 1000
    max_steps_per_episode: int = 200
    warmup_steps: int = 1000
    
    # Logging and evaluation
    eval_frequency: int = 100
    save_frequency: int = 500
    log_frequency: int = 10


class Actor(nn.Module):
    """
    Actor network for TD3 algorithm.
    
    Maps states to actions using a deterministic policy.
    """
    
    def __init__(self, state_dim: int, action_dim: int, max_action: float, hidden_size: int = 256):
        """
        Initialize the Actor network.
        
        Args:
            state_dim: Dimension of the state space
            action_dim: Dimension of the action space
            max_action: Maximum action value for clipping
            hidden_size: Size of hidden layers
        """
        super().__init__()
        self.max_action = max_action
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim),
            nn.Tanh()
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self) -> None:
        """Initialize network weights using Xavier initialization."""
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the actor network.
        
        Args:
            state: Input state tensor
            
        Returns:
            Action tensor scaled by max_action
        """
        return self.network(state) * self.max_action


class Critic(nn.Module):
    """
    Twin Critic networks for TD3 algorithm.
    
    Implements two Q-networks to reduce overestimation bias.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_size: int = 256):
        """
        Initialize the Critic network.
        
        Args:
            state_dim: Dimension of the state space
            action_dim: Dimension of the action space
            hidden_size: Size of hidden layers
        """
        super().__init__()
        
        # Q1 network
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
        
        # Q2 network
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self) -> None:
        """Initialize network weights using Xavier initialization."""
        for network in [self.q1, self.q2]:
            for layer in network:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.constant_(layer.bias, 0)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through both critic networks.
        
        Args:
            state: Input state tensor
            action: Input action tensor
            
        Returns:
            Tuple of Q1 and Q2 values
        """
        sa = torch.cat([state, action], dim=1)
        return self.q1(sa), self.q2(sa)
    
    def q1_forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Q1 network only.
        
        Args:
            state: Input state tensor
            action: Input action tensor
            
        Returns:
            Q1 value
        """
        sa = torch.cat([state, action], dim=1)
        return self.q1(sa)


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling transitions.
    """
    
    def __init__(self, capacity: int = 1_000_000):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def add(self, state: np.ndarray, action: np.ndarray, reward: float, 
            next_state: np.ndarray, done: bool) -> None:
        """
        Add a transition to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of batched tensors (states, actions, rewards, next_states, dones)
        """
        if len(self.buffer) < batch_size:
            raise ValueError(f"Not enough samples in buffer. Have {len(self.buffer)}, need {batch_size}")
        
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            torch.FloatTensor(states),
            torch.FloatTensor(actions),
            torch.FloatTensor(rewards).unsqueeze(1),
            torch.FloatTensor(next_states),
            torch.FloatTensor(dones).unsqueeze(1)
        )
    
    def __len__(self) -> int:
        """Return the current size of the buffer."""
        return len(self.buffer)


class TD3Agent:
    """
    Twin Delayed Deep Deterministic Policy Gradient (TD3) Agent.
    
    Implements the TD3 algorithm with twin critics, delayed policy updates,
    and target policy smoothing for stable continuous control.
    """
    
    def __init__(self, state_dim: int, action_dim: int, max_action: float, 
                 config: Optional[TD3Config] = None, device: str = "auto"):
        """
        Initialize the TD3 agent.
        
        Args:
            state_dim: Dimension of the state space
            action_dim: Dimension of the action space
            max_action: Maximum action value
            config: TD3 configuration parameters
            device: Device to run on ("cpu", "cuda", or "auto")
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.config = config or TD3Config()
        
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Initialize networks
        self.actor = Actor(state_dim, action_dim, max_action, self.config.hidden_size).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action, self.config.hidden_size).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        self.critic = Critic(state_dim, action_dim, self.config.hidden_size).to(self.device)
        self.critic_target = Critic(state_dim, action_dim, self.config.hidden_size).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Initialize optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.config.learning_rate_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.config.learning_rate_critic)
        
        # Initialize replay buffer
        self.replay_buffer = ReplayBuffer(self.config.buffer_size)
        
        # Training statistics
        self.total_steps = 0
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        
    def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Select an action using the current policy.
        
        Args:
            state: Current state
            add_noise: Whether to add exploration noise
            
        Returns:
            Selected action
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action = self.actor(state_tensor).cpu().numpy()[0]
            
            if add_noise:
                noise = np.random.normal(0, self.config.exploration_noise, size=self.action_dim)
                action = np.clip(action + noise, -self.max_action, self.max_action)
            
            return action
    
    def update(self) -> Dict[str, float]:
        """
        Update the agent's networks using a batch from the replay buffer.
        
        Returns:
            Dictionary of loss values for logging
        """
        if len(self.replay_buffer) < self.config.batch_size:
            return {}
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.config.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        losses = {}
        
        # Update critic networks
        with torch.no_grad():
            # Target policy smoothing
            noise = (torch.randn_like(actions) * self.config.policy_noise).clamp(
                -self.config.noise_clip, self.config.noise_clip
            )
            next_actions = (self.actor_target(next_states) + noise).clamp(
                -self.max_action, self.max_action
            )
            
            # Compute target Q-values
            target_q1, target_q2 = self.critic_target(next_states, next_actions)
            target_q = rewards + self.config.gamma * (1 - dones) * torch.min(target_q1, target_q2)
        
        # Current Q estimates
        current_q1, current_q2 = self.critic(states, actions)
        
        # Critic loss
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        # Update critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        losses['critic_loss'] = critic_loss.item()
        
        # Delayed policy update
        if self.total_steps % self.config.policy_delay == 0:
            # Actor loss
            actor_loss = -self.critic.q1_forward(states, self.actor(states)).mean()
            
            # Update actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            losses['actor_loss'] = actor_loss.item()
            
            # Update target networks
            self._soft_update_target_networks()
        
        return losses
    
    def _soft_update_target_networks(self) -> None:
        """Soft update target networks using polyak averaging."""
        for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(
                self.config.tau * param.data + (1 - self.config.tau) * target_param.data
            )
        
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(
                self.config.tau * param.data + (1 - self.config.tau) * target_param.data
            )
    
    def save(self, filepath: str) -> None:
        """
        Save the agent's state to a file.
        
        Args:
            filepath: Path to save the model
        """
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_target_state_dict': self.actor_target.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'config': self.config,
            'total_steps': self.total_steps,
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths
        }, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """
        Load the agent's state from a file.
        
        Args:
            filepath: Path to load the model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        
        self.total_steps = checkpoint.get('total_steps', 0)
        self.episode_rewards = checkpoint.get('episode_rewards', [])
        self.episode_lengths = checkpoint.get('episode_lengths', [])
        
        logger.info(f"Model loaded from {filepath}")
