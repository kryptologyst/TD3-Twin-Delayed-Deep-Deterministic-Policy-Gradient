#!/usr/bin/env python3
"""
Setup script for TD3 project.

This script handles the initial setup and installation of dependencies.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    print("🔍 Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print(f"❌ Python {version.major}.{version.minor} is not supported.")
        print("Please use Python 3.10 or higher.")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def install_dependencies():
    """Install required dependencies."""
    print("📦 Installing dependencies...")
    
    # Check if requirements.txt exists
    if not os.path.exists("requirements.txt"):
        print("❌ requirements.txt not found")
        return False
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        print("💡 Try using 'pip3' instead of 'pip' if the command failed")
        return False
    
    return True


def verify_installation():
    """Verify that key packages are installed."""
    print("🔍 Verifying installation...")
    
    packages = [
        ("gymnasium", "gymnasium"),
        ("torch", "torch"),
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("pyyaml", "yaml")
    ]
    
    all_good = True
    for package_name, import_name in packages:
        try:
            __import__(import_name)
            print(f"✅ {package_name} is installed")
        except ImportError:
            print(f"❌ {package_name} is not installed")
            all_good = False
    
    return all_good


def create_directories():
    """Create necessary directories."""
    print("📁 Creating directories...")
    
    directories = [
        "outputs",
        "outputs/models",
        "outputs/plots", 
        "outputs/logs",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True


def test_basic_functionality():
    """Test basic functionality."""
    print("🧪 Testing basic functionality...")
    
    try:
        # Test imports
        sys.path.append(str(Path.cwd() / 'src'))
        from agents.td3 import TD3Agent, TD3Config
        from utils.logger import setup_logger
        print("✅ Core modules imported successfully")
        
        # Test environment creation
        import gymnasium as gym
        env = gym.make("Pendulum-v1")
        env.close()
        print("✅ Environment creation successful")
        
        # Test agent creation
        config = TD3Config()
        agent = TD3Agent(3, 1, 2.0, config)
        print("✅ Agent creation successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False


def main():
    """Main setup function."""
    print("🚀 TD3 Project Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\n💡 Manual installation:")
        print("pip install gymnasium torch numpy matplotlib seaborn pyyaml plotly streamlit")
        sys.exit(1)
    
    # Verify installation
    if not verify_installation():
        print("\n❌ Some packages are missing. Please install them manually.")
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Test basic functionality
    if not test_basic_functionality():
        print("\n❌ Basic functionality test failed.")
        sys.exit(1)
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run the demo: python demo.py")
    print("2. Start training: python cli.py train --env Pendulum-v1")
    print("3. List environments: python cli.py list")
    print("4. Check README.md for detailed usage instructions")


if __name__ == '__main__':
    main()
