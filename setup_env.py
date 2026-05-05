#!/usr/bin/env python3
"""
Environment Setup Script for LangChain Agent Workspace
=====================================================

This script helps you create a .env file with all necessary API keys
for your LangChain projects. Run this script to generate your .env file.
"""

import os
from pathlib import Path

def create_env_file():
    """Create a .env file with all necessary API keys and descriptions."""
    
    env_content = """# =============================================================================
# LANGCHAIN AGENT WORKSPACE - API KEYS CONFIGURATION
# =============================================================================
# This file contains all API keys needed for the LangChain tutorial projects
# Place your actual API keys after the equals signs
# 
# SECURITY NOTE: Never commit this file to version control!
# Add .env to your .gitignore file to keep your keys secure
# =============================================================================

# OpenAI API Key
# Used for: GPT models, embeddings, function calling
# Get from: https://platform.openai.com/api-keys
# Cost: Pay-per-token usage
OPENAI_API_KEY=your_openai_api_key_here

# Anthropic API Key  
# Used for: Claude models, advanced reasoning tasks
# Get from: https://console.anthropic.com/
# Cost: Pay-per-token usage
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Google AI API Key
# Used for: Gemini models, multimodal tasks, cost-effective alternatives
# Get from: https://makersuite.google.com/app/apikey
# Cost: Pay-per-token usage (often cheaper than OpenAI)
GOOGLE_API_KEY=your_google_api_key_here

# Hugging Face API Key (Optional)
# Used for: Open-source models, custom model hosting
# Get from: https://huggingface.co/settings/tokens
# Cost: Free tier available, paid for premium models
HUGGINGFACE_API_KEY=your_huggingface_api_key_here

# Pinecone API Key (for Vector Stores)
# Used for: Vector database for RAG applications
# Get from: https://app.pinecone.io/
# Cost: Free tier available, paid for production use
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=your_pinecone_environment_here

# Weights & Biases API Key (for Experiment Tracking)
# Used for: ML experiment tracking, model versioning
# Get from: https://wandb.ai/settings
# Cost: Free tier available, paid for team features
WANDB_API_KEY=your_wandb_api_key_here

# =============================================================================
# USAGE INSTRUCTIONS:
# 1. Replace "your_*_api_key_here" with your actual API keys
# 2. Keep this file secure and never share it
# 3. All projects in this workspace will automatically use these keys
# 4. Use load_dotenv() in your Python scripts to load these variables
# =============================================================================
"""
    
    # Get the workspace root directory
    workspace_root = Path(__file__).parent
    
    # Create .env file path
    env_file_path = workspace_root / ".env"
    
    # Check if .env already exists
    if env_file_path.exists():
        print(f"⚠️  .env file already exists at: {env_file_path}")
        response = input("Do you want to overwrite it? (y/N): ").lower()
        if response != 'y':
            print("❌ Setup cancelled. .env file not modified.")
            return
    
    # Write the .env file
    try:
        with open(env_file_path, 'w') as f:
            f.write(env_content)
        
        print(f"✅ .env file created successfully at: {env_file_path}")
        print("\n📝 Next steps:")
        print("1. Edit the .env file with your actual API keys")
        print("2. Replace 'your_*_api_key_here' with real values")
        print("3. Keep this file secure and never commit it to git")
        print("4. All your LangChain projects will automatically use these keys")
        
        # Check if .gitignore contains .env
        gitignore_path = workspace_root / ".gitignore"
        if gitignore_path.exists():
            with open(gitignore_path, 'r') as f:
                gitignore_content = f.read()
            if '.env' not in gitignore_content:
                print("\n⚠️  Warning: .env is not in your .gitignore file")
                print("   Consider adding it to prevent accidentally committing your keys")
        else:
            print("\n⚠️  No .gitignore file found")
            print("   Consider creating one with .env in it")
            
    except Exception as e:
        print(f"❌ Error creating .env file: {e}")

def main():
    """Main function to run the environment setup."""
    print("🔧 LangChain Agent Workspace - Environment Setup")
    print("=" * 50)
    print("This script will create a .env file with all necessary API keys")
    print("for your LangChain projects.\n")
    
    create_env_file()

if __name__ == "__main__":
    main()
