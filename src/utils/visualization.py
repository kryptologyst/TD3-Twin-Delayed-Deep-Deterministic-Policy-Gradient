"""
Visualization utilities for training progress and results.

This module provides:
- Training progress plotting
- Performance comparison tools
- Interactive dashboards
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def plot_training_progress(rewards: List[float], lengths: List[int], 
                          losses: Dict[str, List[float]], 
                          save_path: Optional[str] = None) -> None:
    """
    Plot comprehensive training progress.
    
    Args:
        rewards: List of episode rewards
        lengths: List of episode lengths
        losses: Dictionary of loss values
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Episode rewards
    axes[0, 0].plot(rewards, alpha=0.7, linewidth=1)
    if len(rewards) > 10:
        window = min(100, len(rewards) // 10)
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window-1, len(rewards)), moving_avg, 
                       linewidth=2, color='red', label=f'Moving Avg (window={window})')
        axes[0, 0].legend()
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Episode lengths
    axes[0, 1].plot(lengths, alpha=0.7, linewidth=1)
    if len(lengths) > 10:
        window = min(100, len(lengths) // 10)
        moving_avg = np.convolve(lengths, np.ones(window)/window, mode='valid')
        axes[0, 1].plot(range(window-1, len(lengths)), moving_avg, 
                       linewidth=2, color='red', label=f'Moving Avg (window={window})')
        axes[0, 1].legend()
    axes[0, 1].set_title('Episode Lengths')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Losses
    for loss_name, loss_values in losses.items():
        if loss_values:
            axes[1, 0].plot(loss_values, label=loss_name, alpha=0.7)
    axes[1, 0].set_title('Training Losses')
    axes[1, 0].set_xlabel('Update Step')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')
    
    # Reward distribution
    if len(rewards) > 50:
        axes[1, 1].hist(rewards, bins=50, alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(np.mean(rewards), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(rewards):.2f}')
        axes[1, 1].axvline(np.median(rewards), color='green', linestyle='--', 
                          label=f'Median: {np.median(rewards):.2f}')
        axes[1, 1].legend()
    axes[1, 1].set_title('Reward Distribution')
    axes[1, 1].set_xlabel('Reward')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def create_training_dashboard(rewards: List[float], lengths: List[int], 
                           losses: Dict[str, List[float]], 
                           config: Dict[str, Any]) -> None:
    """
    Create a comprehensive training dashboard.
    
    Args:
        rewards: List of episode rewards
        lengths: List of episode lengths
        losses: Dictionary of loss values
        config: Training configuration
    """
    # Set style
    plt.style.use('seaborn-v0_8')
    
    fig = plt.figure(figsize=(20, 12))
    
    # Create grid layout
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # 1. Episode rewards with trend
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(rewards, alpha=0.6, linewidth=1, color='blue')
    
    if len(rewards) > 10:
        # Add trend line
        x = np.arange(len(rewards))
        z = np.polyfit(x, rewards, 1)
        p = np.poly1d(z)
        ax1.plot(x, p(x), "r--", alpha=0.8, linewidth=2, label=f'Trend (slope: {z[0]:.4f})')
        
        # Add moving average
        window = min(50, len(rewards) // 10)
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax1.plot(range(window-1, len(rewards)), moving_avg, 
                linewidth=2, color='green', alpha=0.8, label=f'Moving Avg (window={window})')
        ax1.legend()
    
    ax1.set_title('Episode Rewards Over Time', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.grid(True, alpha=0.3)
    
    # 2. Episode lengths
    ax2 = fig.add_subplot(gs[0, 2:])
    ax2.plot(lengths, alpha=0.6, linewidth=1, color='purple')
    ax2.set_title('Episode Lengths Over Time', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.grid(True, alpha=0.3)
    
    # 3. Loss curves
    ax3 = fig.add_subplot(gs[1, :2])
    for loss_name, loss_values in losses.items():
        if loss_values:
            ax3.plot(loss_values, label=loss_name, alpha=0.7)
    ax3.set_title('Training Losses', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Update Step')
    ax3.set_ylabel('Loss')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    
    # 4. Reward statistics
    ax4 = fig.add_subplot(gs[1, 2:])
    if len(rewards) > 0:
        stats_text = f"""
        Total Episodes: {len(rewards)}
        Mean Reward: {np.mean(rewards):.2f}
        Std Reward: {np.std(rewards):.2f}
        Min Reward: {np.min(rewards):.2f}
        Max Reward: {np.max(rewards):.2f}
        Median Reward: {np.median(rewards):.2f}
        
        Recent Performance (last 100):
        Mean: {np.mean(rewards[-100:]):.2f}
        Std: {np.std(rewards[-100:]):.2f}
        """
        ax4.text(0.1, 0.5, stats_text, transform=ax4.transAxes, 
                fontsize=12, verticalalignment='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.5))
    ax4.set_title('Training Statistics', fontsize=14, fontweight='bold')
    ax4.axis('off')
    
    # 5. Reward distribution
    ax5 = fig.add_subplot(gs[2, :2])
    if len(rewards) > 20:
        ax5.hist(rewards, bins=min(50, len(rewards)//5), alpha=0.7, 
                edgecolor='black', color='skyblue')
        ax5.axvline(np.mean(rewards), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(rewards):.2f}')
        ax5.axvline(np.median(rewards), color='green', linestyle='--', linewidth=2,
                   label=f'Median: {np.median(rewards):.2f}')
        ax5.legend()
    ax5.set_title('Reward Distribution', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Reward')
    ax5.set_ylabel('Frequency')
    ax5.grid(True, alpha=0.3)
    
    # 6. Configuration info
    ax6 = fig.add_subplot(gs[2, 2:])
    config_text = f"""
    Environment: {config.get('environment', 'Unknown')}
    Max Episodes: {config.get('max_episodes', 'Unknown')}
    Batch Size: {config.get('td3', {}).get('batch_size', 'Unknown')}
    Learning Rate (Actor): {config.get('td3', {}).get('learning_rate_actor', 'Unknown')}
    Learning Rate (Critic): {config.get('td3', {}).get('learning_rate_critic', 'Unknown')}
    Gamma: {config.get('td3', {}).get('gamma', 'Unknown')}
    Tau: {config.get('td3', {}).get('tau', 'Unknown')}
    Policy Delay: {config.get('td3', {}).get('policy_delay', 'Unknown')}
    """
    ax6.text(0.1, 0.5, config_text, transform=ax6.transAxes, 
            fontsize=10, verticalalignment='center',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.5))
    ax6.set_title('Configuration', fontsize=14, fontweight='bold')
    ax6.axis('off')
    
    plt.suptitle(f'TD3 Training Dashboard - {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', 
                fontsize=16, fontweight='bold')
    
    plt.show()


def create_interactive_dashboard(rewards: List[float], lengths: List[int], 
                               losses: Dict[str, List[float]], 
                               config: Dict[str, Any]) -> None:
    """
    Create an interactive Plotly dashboard.
    
    Args:
        rewards: List of episode rewards
        lengths: List of episode lengths
        losses: Dictionary of loss values
        config: Training configuration
    """
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Episode Rewards', 'Episode Lengths', 'Training Losses', 'Reward Distribution'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Episode rewards
    fig.add_trace(
        go.Scatter(x=list(range(len(rewards))), y=rewards, 
                  mode='lines', name='Rewards', line=dict(color='blue', width=1)),
        row=1, col=1
    )
    
    # Add moving average if enough data
    if len(rewards) > 10:
        window = min(50, len(rewards) // 10)
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        fig.add_trace(
            go.Scatter(x=list(range(window-1, len(rewards))), y=moving_avg,
                      mode='lines', name=f'Moving Avg (window={window})', 
                      line=dict(color='red', width=2)),
            row=1, col=1
        )
    
    # Episode lengths
    fig.add_trace(
        go.Scatter(x=list(range(len(lengths))), y=lengths,
                  mode='lines', name='Lengths', line=dict(color='purple', width=1)),
        row=1, col=2
    )
    
    # Losses
    for loss_name, loss_values in losses.items():
        if loss_values:
            fig.add_trace(
                go.Scatter(x=list(range(len(loss_values))), y=loss_values,
                          mode='lines', name=loss_name, line=dict(width=1)),
                row=2, col=1
            )
    
    # Reward distribution
    if len(rewards) > 20:
        fig.add_trace(
            go.Histogram(x=rewards, nbinsx=min(50, len(rewards)//5), 
                        name='Reward Distribution', opacity=0.7),
            row=2, col=2
        )
    
    # Update layout
    fig.update_layout(
        title=f'TD3 Training Dashboard - {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        showlegend=True,
        height=800,
        width=1200
    )
    
    # Update axes
    fig.update_xaxes(title_text="Episode", row=1, col=1)
    fig.update_yaxes(title_text="Reward", row=1, col=1)
    fig.update_xaxes(title_text="Episode", row=1, col=2)
    fig.update_yaxes(title_text="Steps", row=1, col=2)
    fig.update_xaxes(title_text="Update Step", row=2, col=1)
    fig.update_yaxes(title_text="Loss", type="log", row=2, col=1)
    fig.update_xaxes(title_text="Reward", row=2, col=2)
    fig.update_yaxes(title_text="Frequency", row=2, col=2)
    
    fig.show()


def plot_comparison(results_dict: Dict[str, Dict[str, List[float]]], 
                   save_path: Optional[str] = None) -> None:
    """
    Plot comparison of multiple training runs.
    
    Args:
        results_dict: Dictionary with run names as keys and results as values
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(results_dict)))
    
    # Episode rewards comparison
    for i, (run_name, results) in enumerate(results_dict.items()):
        rewards = results.get('rewards', [])
        if rewards:
            axes[0, 0].plot(rewards, label=run_name, color=colors[i], alpha=0.7)
    
    axes[0, 0].set_title('Episode Rewards Comparison')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Episode lengths comparison
    for i, (run_name, results) in enumerate(results_dict.items()):
        lengths = results.get('lengths', [])
        if lengths:
            axes[0, 1].plot(lengths, label=run_name, color=colors[i], alpha=0.7)
    
    axes[0, 1].set_title('Episode Lengths Comparison')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Final performance comparison
    final_rewards = []
    run_names = []
    for run_name, results in results_dict.items():
        rewards = results.get('rewards', [])
        if rewards:
            final_rewards.append(np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards))
            run_names.append(run_name)
    
    if final_rewards:
        bars = axes[1, 0].bar(run_names, final_rewards, color=colors[:len(run_names)])
        axes[1, 0].set_title('Final Performance Comparison')
        axes[1, 0].set_ylabel('Average Reward (last 100 episodes)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, final_rewards):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.2f}', ha='center', va='bottom')
    
    # Learning curve comparison (smoothed)
    for i, (run_name, results) in enumerate(results_dict.items()):
        rewards = results.get('rewards', [])
        if len(rewards) > 10:
            window = min(50, len(rewards) // 10)
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            axes[1, 1].plot(range(window-1, len(rewards)), moving_avg, 
                           label=run_name, color=colors[i], linewidth=2)
    
    axes[1, 1].set_title('Smoothed Learning Curves')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Smoothed Reward')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    
    plt.show()
