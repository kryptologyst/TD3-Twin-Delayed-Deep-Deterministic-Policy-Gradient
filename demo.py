#!/usr/bin/env python3
"""
Demo script for TD3 implementation.

This script demonstrates the basic functionality of the modernized TD3 implementation
with a quick training run on the Pendulum environment.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from agents.td3 import TD3Agent, TD3Config
from utils.logger import setup_logger

def demo_td3():
    """Run a quick demo of TD3 training."""
    print("🚀 TD3 Demo - Quick Training Run")
    print("=" * 50)
    
    # Setup logging
    logger = setup_logger('td3_demo', 'INFO')
    
    # Create environment
    env_name = "Pendulum-v1"
    env = gym.make(env_name)
    logger.info(f"Created environment: {env_name}")
    
    # Get environment dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])
    
    logger.info(f"State dim: {state_dim}, Action dim: {action_dim}, Max action: {max_action}")
    
    # Create TD3 agent with demo configuration
    config = TD3Config(
        hidden_size=128,  # Smaller network for demo
        learning_rate_actor=1e-4,
        learning_rate_critic=1e-3,
        batch_size=64,
        max_episodes=50,  # Short training for demo
        warmup_steps=100
    )
    
    agent = TD3Agent(state_dim, action_dim, max_action, config)
    logger.info("TD3 agent initialized")
    
    # Training loop
    episode_rewards = []
    episode_lengths = []
    
    logger.info("Starting training...")
    
    for episode in range(config.max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        for step in range(200):  # Max steps per episode
            # Select action
            action = agent.select_action(state, add_noise=True)
            
            # Take step
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.replay_buffer.add(state, action, reward, next_state, done)
            
            # Update agent (if enough samples)
            if len(agent.replay_buffer) > config.batch_size:
                losses = agent.update()
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            agent.total_steps += 1
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # Log progress
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            logger.info(f"Episode {episode:3d} | Reward: {episode_reward:8.2f} | Avg: {avg_reward:8.2f} | Length: {episode_length:3d}")
    
    logger.info("Training completed!")
    
    # Plot results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Episode rewards
    ax1.plot(episode_rewards)
    ax1.set_title('Episode Rewards')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.grid(True, alpha=0.3)
    
    # Episode lengths
    ax2.plot(episode_lengths)
    ax2.set_title('Episode Lengths')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print final statistics
    print("\n📊 Demo Results:")
    print(f"Final average reward (last 10 episodes): {np.mean(episode_rewards[-10:]):.2f}")
    print(f"Best episode reward: {np.max(episode_rewards):.2f}")
    print(f"Total training steps: {agent.total_steps}")
    print(f"Plot saved as 'demo_results.png'")
    
    # Test evaluation
    print("\n🎯 Evaluation Test:")
    eval_rewards = []
    for _ in range(5):
        state, _ = env.reset()
        episode_reward = 0
        
        for _ in range(200):
            action = agent.select_action(state, add_noise=False)  # No noise for evaluation
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        eval_rewards.append(episode_reward)
    
    print(f"Evaluation average reward: {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
    
    env.close()
    
    return episode_rewards, episode_lengths


def test_imports():
    """Test that all imports work correctly."""
    print("🔍 Testing imports...")
    
    try:
        import gymnasium as gym
        print("✅ gymnasium imported successfully")
    except ImportError as e:
        print(f"❌ gymnasium import failed: {e}")
        return False
    
    try:
        import torch
        print("✅ torch imported successfully")
    except ImportError as e:
        print(f"❌ torch import failed: {e}")
        return False
    
    try:
        from agents.td3 import TD3Agent, TD3Config
        print("✅ TD3 agent imported successfully")
    except ImportError as e:
        print(f"❌ TD3 agent import failed: {e}")
        return False
    
    try:
        from utils.logger import setup_logger
        print("✅ Logger utilities imported successfully")
    except ImportError as e:
        print(f"❌ Logger utilities import failed: {e}")
        return False
    
    return True


def main():
    """Main demo function."""
    print("🎉 TD3 Modern Implementation Demo")
    print("=" * 50)
    
    # Test imports first
    if not test_imports():
        print("\n❌ Import test failed. Please install required dependencies:")
        print("pip install -r requirements.txt")
        return
    
    print("\n✅ All imports successful!")
    
    # Check if we can create environment
    try:
        env = gym.make("Pendulum-v1")
        env.close()
        print("✅ Environment creation successful!")
    except Exception as e:
        print(f"❌ Environment creation failed: {e}")
        print("Please ensure gymnasium is properly installed.")
        return
    
    # Run demo
    try:
        episode_rewards, episode_lengths = demo_td3()
        print("\n🎉 Demo completed successfully!")
        print("\nNext steps:")
        print("1. Run 'python cli.py train --env Pendulum-v1 --episodes 1000' for full training")
        print("2. Use 'python cli.py list' to see available environments")
        print("3. Check the README.md for more detailed usage instructions")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        print("Please check the error message and ensure all dependencies are installed.")


if __name__ == '__main__':
    main()
