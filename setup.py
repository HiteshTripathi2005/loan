"""
Setup script for Loan Prediction Project
Automates environment setup and initial training
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a shell command and handle errors"""
    print(f"\n🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def check_python_version():
    """Check Python version compatibility"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def create_directories():
    """Create necessary directories"""
    directories = [
        'data/raw',
        'data/processed',
        'models',
        'docs/plots',
        'logs'
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")

    return True

def install_dependencies():
    """Install Python dependencies"""
    if not os.path.exists('requirements.txt'):
        print("❌ requirements.txt not found")
        return False

    return run_command("pip install -r requirements.txt", "Installing dependencies")

def run_training():
    """Run the training pipeline"""
    return run_command("python train.py", "Running training pipeline")

def test_applications():
    """Test that applications can start (without blocking)"""
    print("\n🧪 Testing applications...")

    # Test Streamlit app import
    try:
        import streamlit
        print("✅ Streamlit available")
    except ImportError:
        print("⚠️ Streamlit not available")

    # Test FastAPI import
    try:
        import fastapi
        print("✅ FastAPI available")
    except ImportError:
        print("⚠️ FastAPI not available")

    # Test core ML libraries
    try:
        import pandas as pd
        import sklearn
        import xgboost
        print("✅ Core ML libraries available")
    except ImportError as e:
        print(f"❌ Missing core library: {e}")
        return False

    return True

def main():
    """Main setup function"""
    print("🚀 Loan Prediction Project Setup")
    print("=" * 50)

    # Check Python version
    if not check_python_version():
        return False

    # Create directories
    if not create_directories():
        return False

    # Install dependencies
    if not install_dependencies():
        return False

    # Test installations
    if not test_applications():
        return False

    # Run training
    print("\n🤖 Starting model training...")
    print("This may take several minutes...")
    if not run_training():
        print("⚠️ Training failed, but setup completed")
        print("You can run 'python train.py' manually to train models")
    else:
        print("\n🎉 Setup completed successfully!")
        print("\n📋 Next steps:")
        print("1. Web app: streamlit run app.py")
        print("2. API: uvicorn api:app --reload")
        print("3. Notebooks: jupyter notebook notebooks/")
        print("4. Documentation: docs/project_report.md")

    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n❌ Setup failed. Please check the errors above.")
        sys.exit(1)
    else:
        print("\n✅ Setup completed!")
        sys.exit(0)
