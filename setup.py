#!/usr/bin/env python3
"""
Setup script for LangChain Basics Tutorial
"""

import os
import sys
import subprocess
import platform

def print_header():
    """Print tutorial header."""
    print("🚀 LangChain Basics Tutorial Setup")
    print("=" * 50)
    print("This script will help you set up your environment for the tutorial.\n")

def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required. Current version:", sys.version)
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def check_pip():
    """Check if pip is available."""
    print("\n📦 Checking pip...")
    
    try:
        subprocess.run([sys.executable, "-m", "pip", "--version"], 
                      check=True, capture_output=True)
        print("✅ pip is available")
        return True
    except subprocess.CalledProcessError:
        print("❌ pip is not available")
        return False

def install_requirements():
    """Install required packages."""
    print("\n📚 Installing required packages...")
    
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                      check=True)
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def create_env_file():
    """Create .env file from template."""
    print("\n🔑 Setting up environment variables...")
    
    if os.path.exists(".env"):
        print("✅ .env file already exists")
        return True
    
    if os.path.exists("env_example.txt"):
        try:
            with open("env_example.txt", "r") as f:
                content = f.read()
            
            with open(".env", "w") as f:
                f.write(content)
            
            print("✅ .env file created from template")
            print("⚠️  Please edit .env with your actual API keys")
            return True
        except Exception as e:
            print(f"❌ Failed to create .env file: {e}")
            return False
    else:
        print("❌ env_example.txt not found")
        return False

def check_api_keys():
    """Check if any API keys are set."""
    print("\n🔐 Checking API keys...")
    
    from dotenv import load_dotenv
    load_dotenv()
    
    api_keys = [
        'OPENAI_API_KEY',
        'ANTHROPIC_API_KEY',
        'GOOGLE_API_KEY'
    ]
    
    available_keys = []
    for key in api_keys:
        if os.getenv(key):
            available_keys.append(key)
    
    if available_keys:
        print(f"✅ Found API keys: {', '.join(available_keys)}")
        return True
    else:
        print("⚠️  No API keys found. You'll need to set them in .env to run the tutorials")
        return False

def run_basic_test():
    """Run a basic test to verify installation."""
    print("\n🧪 Running basic test...")
    
    try:
        # Test basic imports
        import langchain
        import langchain_openai
        import langchain_core
        
        print("✅ Basic imports successful")
        
        # Test environment setup
        from dotenv import load_dotenv
        load_dotenv()
        
        print("✅ Environment loading successful")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def print_next_steps():
    """Print next steps for the user."""
    print("\n🎯 Next Steps:")
    print("1. Edit .env file with your API keys")
    print("2. Start with the first tutorial: python 01_basic_setup.py")
    print("3. Run tests: pytest tests/")
    print("4. Explore the code examples and modify them")
    print("\n📚 Tutorial Order:")
    print("  01_basic_setup.py      - Environment and basic usage")
    print("  02_model_interfaces.py - Working with different providers")
    print("  03_llm_patterns.py     - LLM interaction patterns")
    print("  04_chains_and_agents.py - Building chains and agents")
    print("  05_memory.py           - Memory management")
    print("  06_vectorstores.py     - Vector stores and embeddings")
    print("  07_testing.py          - Testing strategies")

def main():
    """Main setup function."""
    print_header()
    
    # Check prerequisites
    if not check_python_version():
        return
    
    if not check_pip():
        print("❌ Please install pip and try again")
        return
    
    # Install requirements
    if not install_requirements():
        print("❌ Failed to install requirements. Please check the error above.")
        return
    
    # Setup environment
    if not create_env_file():
        print("❌ Failed to create environment file")
        return
    
    # Check API keys
    check_api_keys()
    
    # Run basic test
    if not run_basic_test():
        print("❌ Basic test failed. Please check the installation.")
        return
    
    # Print next steps
    print_next_steps()
    
    print("\n🎉 Setup complete! You're ready to start learning LangChain!")

if __name__ == "__main__":
    main()
