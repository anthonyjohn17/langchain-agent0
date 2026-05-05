#!/usr/bin/env python3
"""
Helper utilities for LangChain tutorials
"""

import os
import json
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

def load_api_keys() -> Dict[str, str]:
    """Load API keys from environment variables."""
    load_dotenv()
    
    keys = {}
    key_names = [
        'OPENAI_API_KEY',
        'ANTHROPIC_API_KEY', 
        'GOOGLE_API_KEY',
        'HUGGINGFACE_API_KEY',
        'PINECONE_API_KEY',
        'PINECONE_ENVIRONMENT'
    ]
    
    for key_name in key_names:
        value = os.getenv(key_name)
        if value:
            keys[key_name] = value
    
    return keys

def check_api_key(provider: str) -> bool:
    """Check if a specific API key is available."""
    keys = load_api_keys()
    
    provider_keys = {
        'openai': 'OPENAI_API_KEY',
        'anthropic': 'ANTHROPIC_API_KEY',
        'google': 'GOOGLE_API_KEY',
        'huggingface': 'HUGGINGFACE_API_KEY',
        'pinecone': 'PINECONE_API_KEY'
    }
    
    key_name = provider_keys.get(provider.lower())
    return key_name in keys and keys[key_name] is not None

def get_available_providers() -> List[str]:
    """Get list of available LLM providers."""
    providers = []
    
    if check_api_key('openai'):
        providers.append('OpenAI')
    if check_api_key('anthropic'):
        providers.append('Anthropic')
    if check_api_key('google'):
        providers.append('Google')
    if check_api_key('huggingface'):
        providers.append('Hugging Face')
    
    return providers

def format_response(response: Any) -> str:
    """Format LLM response for display."""
    if hasattr(response, 'content'):
        return response.content
    elif isinstance(response, str):
        return response
    elif isinstance(response, dict):
        return json.dumps(response, indent=2)
    else:
        return str(response)

def create_sample_documents() -> List[Dict[str, Any]]:
    """Create sample documents for testing."""
    return [
        {
            "content": "Python is a high-level programming language known for its simplicity and readability.",
            "metadata": {"source": "python_docs", "topic": "programming", "language": "Python"}
        },
        {
            "content": "Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
            "metadata": {"source": "ai_docs", "topic": "AI", "field": "Machine Learning"}
        },
        {
            "content": "Data science combines statistics, programming, and domain expertise to extract insights from data.",
            "metadata": {"source": "data_docs", "topic": "data", "field": "Data Science"}
        },
        {
            "content": "Web development involves creating websites and web applications using various technologies.",
            "metadata": {"source": "web_docs", "topic": "web", "field": "Web Development"}
        },
        {
            "content": "Cloud computing provides on-demand access to computing resources over the internet.",
            "metadata": {"source": "cloud_docs", "topic": "cloud", "field": "Cloud Computing"}
        }
    ]

def create_sample_questions() -> List[str]:
    """Create sample questions for testing."""
    return [
        "What is Python?",
        "How does machine learning work?",
        "What is data science?",
        "How do you build a website?",
        "What are the benefits of cloud computing?",
        "Explain artificial intelligence",
        "What programming languages are popular?",
        "How do databases work?"
    ]

def print_separator(title: str, length: int = 50):
    """Print a formatted separator with title."""
    print(f"\n{title}")
    print("=" * length)

def print_success(message: str):
    """Print a success message."""
    print(f"✅ {message}")

def print_error(message: str):
    """Print an error message."""
    print(f"❌ {message}")

def print_info(message: str):
    """Print an info message."""
    print(f"ℹ️  {message}")

def print_warning(message: str):
    """Print a warning message."""
    print(f"⚠️  {message}")

def estimate_tokens(text: str) -> int:
    """Rough estimate of token count (approximate)."""
    # Rough estimate: 1 token ≈ 4 characters for English text
    return len(text) // 4

def format_cost_estimate(tokens: int, model: str = "gpt-3.5-turbo") -> str:
    """Format cost estimate for API calls."""
    # Approximate costs per 1K tokens (as of 2024)
    costs = {
        "gpt-3.5-turbo": 0.002,  # $0.002 per 1K tokens
        "gpt-4": 0.03,           # $0.03 per 1K tokens
        "claude-3-haiku": 0.00025,  # $0.00025 per 1K tokens
        "claude-3-sonnet": 0.003,   # $0.003 per 1K tokens
        "gemini-pro": 0.0005        # $0.0005 per 1K tokens
    }
    
    cost_per_1k = costs.get(model, 0.002)
    estimated_cost = (tokens / 1000) * cost_per_1k
    
    return f"${estimated_cost:.6f} (estimated for {tokens} tokens)"
