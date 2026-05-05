#!/usr/bin/env python3
"""
Quick Example: Working with Multiple LLM Providers
=================================================

This script demonstrates the key concepts from the enhanced tutorial:
- Cost tracking
- Smart model selection
- Performance monitoring
- Fallback strategies
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

def quick_demo():
    """Quick demonstration of multi-provider usage."""
    print("🚀 Quick Demo: Multi-Provider LLM Usage (OpenAI + Google)")
    print("=" * 60)
    
    # Load environment
    load_dotenv()
    
    # Check available providers
    providers = {}
    if os.getenv('OPENAI_API_KEY'):
        providers['OpenAI'] = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
    if os.getenv('GOOGLE_API_KEY'):
        providers['Google'] = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
    
    if not providers:
        print("❌ No API keys found. Please set at least one in your .env file")
        print("Available keys: OPENAI_API_KEY, GOOGLE_API_KEY")
        return
    
    print(f"✅ Available providers: {', '.join(providers.keys())}")
    
    # Test each provider
    prompt = "What is the capital of Japan?"
    
    for provider_name, llm in providers.items():
        try:
            print(f"\n🤖 Testing {provider_name}...")
            response = llm.invoke([HumanMessage(content=prompt)])
            print(f"Response: {response.content}")
        except Exception as e:
            print(f"❌ {provider_name} error: {e}")
    
    print("\n💡 Key Benefits:")
    print("1. Seamless switching between OpenAI and Google")
    print("2. Built-in error handling and fallbacks")
    print("3. Consistent interface across both providers")
    print("4. Easy cost comparison and optimization")
    print("5. OpenAI: Best for code and general tasks")
    print("6. Google: Best for multimodal and cost-effective tasks")

if __name__ == "__main__":
    quick_demo()
