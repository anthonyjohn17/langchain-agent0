#!/usr/bin/env python3
"""
API Connection Test Script
==========================

This script tests the connection to OpenAI and other AI services.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import openai

def test_api_connection():
    """Test the API connection."""
    print("🔍 Testing API Connection...")
    print("=" * 40)
    
    # Load environment variables
    load_dotenv()
    
    # Check if API key is loaded
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key or api_key == 'your_openai_api_key_here':
        print("❌ OPENAI_API_KEY not found or still has placeholder value!")
        print("Please update your .env file with your actual API key.")
        return False
    
    print(f"✅ API Key loaded: {api_key[:10]}...{api_key[-4:]}")
    
    # Test OpenAI connection
    try:
        print("\n🧪 Testing OpenAI connection...")
        client = openai.OpenAI(api_key=api_key)
        
        # Test with a simple completion
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hello! Just testing the connection."}],
            max_tokens=10
        )
        
        print(f"✅ OpenAI connection successful!")
        print(f"Response: {response.choices[0].message.content}")
        
    except Exception as e:
        print(f"❌ OpenAI connection failed: {e}")
        return False
    
    # Test LangChain integration
    try:
        print("\n🧪 Testing LangChain integration...")
        llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.7,
            api_key=api_key
        )
        
        # Test with a simple prompt
        response = llm.invoke("Say 'LangChain is working!' in a creative way.")
        print(f"✅ LangChain integration successful!")
        print(f"Response: {response.content}")
        
    except Exception as e:
        print(f"❌ LangChain integration failed: {e}")
        return False
    
    print("\n🎉 All tests passed! Your API connection is working.")
    return True

def test_research_functionality():
    """Test the research functionality."""
    print("\n🔬 Testing Research Functionality...")
    print("=" * 40)
    
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        
        # Create a simple research chain
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful research assistant."),
            ("human", "Research the topic: {topic}")
        ])
        
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        chain = prompt | llm | StrOutputParser()
        
        # Test research
        result = chain.invoke({"topic": "Artificial Intelligence"})
        print(f"✅ Research functionality working!")
        print(f"Sample research result: {result[:100]}...")
        
    except Exception as e:
        print(f"❌ Research functionality failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    print("🚀 AI Agent Hub - API Connection Test")
    print("=" * 50)
    
    # Test API connection
    if test_api_connection():
        # Test research functionality
        test_research_functionality()
        
        print("\n" + "=" * 50)
        print("🎯 Next Steps:")
        print("1. Your API connection is working!")
        print("2. You can now run research on the website")
        print("3. Launch the enhanced app: python launch_enhanced_v2.py")
        print("4. Test research functionality in the browser")
    else:
        print("\n" + "=" * 50)
        print("❌ Issues found. Please fix them before proceeding.")
