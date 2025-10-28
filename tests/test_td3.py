"""
Unit tests for TD3 agent and training components.

This module provides comprehensive tests for:
- TD3 agent initialization and functionality
- Replay buffer operations
- Network forward passes
- Training loop components
"""

import pytest
import torch
import numpy as np
import tempfile
import os
from pathlib import Path

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from agents.td3 import TD3Agent, TD3Config, Actor, Critic, ReplayBuffer


class TestActor:
    """Test cases for Actor network."""
    
    def test_actor_initialization(self):
        """Test actor network initialization."""
        state_dim = 3
        action_dim = 1
        max_action = 2.0
        
        actor = Actor(state_dim, action_dim, max_action)
        
        assert actor.max_action == max_action
        assert len(list(actor.parameters())) > 0
    
    def test_actor_forward(self):
        """Test actor forward pass."""
        state_dim = 3
        action_dim = 1
        max_action = 2.0
        
        actor = Actor(state_dim, action_dim, max_action)
        
        # Test with batch input
        batch_size = 5
        state = torch.randn(batch_size, state_dim)
        action = actor(state)
        
        assert action.shape == (batch_size, action_dim)
        assert torch.all(action >= -max_action)
        assert torch.all(action <= max_action)
    
    def test_actor_single_input(self):
        """Test actor with single input."""
        state_dim = 3
        action_dim = 1
        max_action = 2.0
        
        actor = Actor(state_dim, action_dim, max_action)
        
        state = torch.randn(1, state_dim)
        action = actor(state)
        
        assert action.shape == (1, action_dim)


class TestCritic:
    """Test cases for Critic network."""
    
    def test_critic_initialization(self):
        """Test critic network initialization."""
        state_dim = 3
        action_dim = 1
        
        critic = Critic(state_dim, action_dim)
        
        assert len(list(critic.parameters())) > 0
    
    def test_critic_forward(self):
        """Test critic forward pass."""
        state_dim = 3
        action_dim = 1
        
        critic = Critic(state_dim, action_dim)
        
        batch_size = 5
        state = torch.randn(batch_size, state_dim)
        action = torch.randn(batch_size, action_dim)
        
        q1, q2 = critic(state, action)
        
        assert q1.shape == (batch_size, 1)
        assert q2.shape == (batch_size, 1)
    
    def test_critic_q1_only(self):
        """Test critic Q1 only forward pass."""
        state_dim = 3
        action_dim = 1
        
        critic = Critic(state_dim, action_dim)
        
        batch_size = 5
        state = torch.randn(batch_size, state_dim)
        action = torch.randn(batch_size, action_dim)
        
        q1 = critic.q1_forward(state, action)
        
        assert q1.shape == (batch_size, 1)


class TestReplayBuffer:
    """Test cases for ReplayBuffer."""
    
    def test_buffer_initialization(self):
        """Test replay buffer initialization."""
        capacity = 1000
        buffer = ReplayBuffer(capacity)
        
        assert buffer.capacity == capacity
        assert len(buffer) == 0
    
    def test_buffer_add(self):
        """Test adding transitions to buffer."""
        buffer = ReplayBuffer(100)
        
        state = np.array([1, 2, 3])
        action = np.array([0.5])
        reward = 1.0
        next_state = np.array([2, 3, 4])
        done = False
        
        buffer.add(state, action, reward, next_state, done)
        
        assert len(buffer) == 1
    
    def test_buffer_sample(self):
        """Test sampling from buffer."""
        buffer = ReplayBuffer(100)
        
        # Add some transitions
        for i in range(50):
            state = np.random.randn(3)
            action = np.random.randn(1)
            reward = np.random.randn()
            next_state = np.random.randn(3)
            done = i % 10 == 0
            
            buffer.add(state, action, reward, next_state, done)
        
        # Sample batch
        batch_size = 10
        states, actions, rewards, next_states, dones = buffer.sample(batch_size)
        
        assert states.shape == (batch_size, 3)
        assert actions.shape == (batch_size, 1)
        assert rewards.shape == (batch_size, 1)
        assert next_states.shape == (batch_size, 3)
        assert dones.shape == (batch_size, 1)
    
    def test_buffer_sample_insufficient_data(self):
        """Test sampling with insufficient data."""
        buffer = ReplayBuffer(100)
        
        # Add only 5 transitions
        for i in range(5):
            state = np.random.randn(3)
            action = np.random.randn(1)
            reward = np.random.randn()
            next_state = np.random.randn(3)
            done = False
            
            buffer.add(state, action, reward, next_state, done)
        
        # Try to sample more than available
        with pytest.raises(ValueError):
            buffer.sample(10)


class TestTD3Agent:
    """Test cases for TD3Agent."""
    
    def test_agent_initialization(self):
        """Test TD3 agent initialization."""
        state_dim = 3
        action_dim = 1
        max_action = 2.0
        
        agent = TD3Agent(state_dim, action_dim, max_action)
        
        assert agent.state_dim == state_dim
        assert agent.action_dim == action_dim
        assert agent.max_action == max_action
        assert agent.total_steps == 0
    
    def test_agent_initialization_with_config(self):
        """Test TD3 agent initialization with custom config."""
        state_dim = 3
        action_dim = 1
        max_action = 2.0
        
        config = TD3Config(
            hidden_size=128,
            learning_rate_actor=5e-5,
            batch_size=64
        )
        
        agent = TD3Agent(state_dim, action_dim, max_action, config)
        
        assert agent.config.hidden_size == 128
        assert agent.config.learning_rate_actor == 5e-5
        assert agent.config.batch_size == 64
    
    def test_agent_select_action(self):
        """Test action selection."""
        state_dim = 3
        action_dim = 1
        max_action = 2.0
        
        agent = TD3Agent(state_dim, action_dim, max_action)
        
        state = np.random.randn(state_dim)
        action = agent.select_action(state, add_noise=True)
        
        assert action.shape == (action_dim,)
        assert np.all(action >= -max_action)
        assert np.all(action <= max_action)
    
    def test_agent_select_action_no_noise(self):
        """Test action selection without noise."""
        state_dim = 3
        action_dim = 1
        max_action = 2.0
        
        agent = TD3Agent(state_dim, action_dim, max_action)
        
        state = np.random.randn(state_dim)
        action = agent.select_action(state, add_noise=False)
        
        assert action.shape == (action_dim,)
        assert np.all(action >= -max_action)
        assert np.all(action <= max_action)
    
    def test_agent_update_insufficient_data(self):
        """Test update with insufficient replay buffer data."""
        state_dim = 3
        action_dim = 1
        max_action = 2.0
        
        agent = TD3Agent(state_dim, action_dim, max_action)
        
        # Add some data but not enough for batch
        for i in range(5):
            state = np.random.randn(state_dim)
            action = np.random.randn(action_dim)
            reward = np.random.randn()
            next_state = np.random.randn(state_dim)
            done = False
            
            agent.replay_buffer.add(state, action, reward, next_state, done)
        
        # Update should return empty dict
        losses = agent.update()
        assert losses == {}
    
    def test_agent_save_load(self):
        """Test model saving and loading."""
        state_dim = 3
        action_dim = 1
        max_action = 2.0
        
        agent = TD3Agent(state_dim, action_dim, max_action)
        
        # Add some training data
        agent.total_steps = 100
        agent.episode_rewards = [1.0, 2.0, 3.0]
        agent.episode_lengths = [10, 20, 30]
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as tmp:
            agent.save(tmp.name)
            
            # Create new agent and load
            new_agent = TD3Agent(state_dim, action_dim, max_action)
            new_agent.load(tmp.name)
            
            # Check if data was loaded correctly
            assert new_agent.total_steps == 100
            assert new_agent.episode_rewards == [1.0, 2.0, 3.0]
            assert new_agent.episode_lengths == [10, 20, 30]
            
            # Clean up
            os.unlink(tmp.name)


class TestTD3Config:
    """Test cases for TD3Config."""
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = TD3Config()
        
        assert config.hidden_size == 256
        assert config.learning_rate_actor == 1e-4
        assert config.learning_rate_critic == 1e-3
        assert config.batch_size == 100
        assert config.gamma == 0.99
        assert config.tau == 0.005
    
    def test_config_custom_values(self):
        """Test custom configuration values."""
        config = TD3Config(
            hidden_size=512,
            learning_rate_actor=5e-5,
            batch_size=256
        )
        
        assert config.hidden_size == 512
        assert config.learning_rate_actor == 5e-5
        assert config.batch_size == 256
        # Other values should remain default
        assert config.gamma == 0.99
        assert config.tau == 0.005


if __name__ == '__main__':
    pytest.main([__file__])
