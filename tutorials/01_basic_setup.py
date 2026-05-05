#!/usr/bin/env python3
"""
LangChain Basics Tutorial - Part 1: Basic Setup
===============================================

This tutorial covers:
- Setting up environment variables
- Basic LangChain imports and setup
- Simple LLM interactions
- Error handling and best practices
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

def setup_environment():
    """Load environment variables and check API keys."""
    print("🔧 Setting up environment...")
    
    # Load environment variables from .env file
    load_dotenv()
    
    # Check for required API keys
    required_keys = ['OPENAI_API_KEY']
    missing_keys = []
    
    for key in required_keys:
        if not os.getenv(key):
            missing_keys.append(key)
    
    if missing_keys:
        print(f"❌ Missing required API keys: {missing_keys}")
        print("Please set these in your .env file")
        return False
    
    print("✅ Environment setup complete!")
    return True

def basic_llm_interaction():
    """Demonstrate basic LLM interaction with LangChain."""
    print("\n🤖 Basic LLM Interaction")
    print("=" * 40)
    
    try:
        # Initialize the LLM
        llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.7,
            max_tokens=150
        )
        
        # Simple message-based interaction
        messages = [
            SystemMessage(content="You are a helpful AI assistant."),
            HumanMessage(content="What is LangChain and why is it useful?")
        ]
        
        response = llm.invoke(messages)
        print(f"Response: {response.content}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure your OpenAI API key is valid and you have credits.")

def prompt_template_example():
    """Show how to use prompt templates."""
    print("\n📝 Prompt Template Example")
    print("=" * 40)
    
    try:
        # Create a prompt template
        template = ChatPromptTemplate.from_messages([
            ("system", "You are a {role} expert."),
            ("human", "Explain {topic} in {style} terms.")
        ])
        
        # Format the prompt
        formatted_prompt = template.format_messages(
            role="Python programming",
            topic="decorators",
            style="simple"
        )
        
        print("Formatted prompt:")
        for msg in formatted_prompt:
            print(f"  {msg.type}: {msg.content}")
        
        # Use with LLM
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.5)
        chain = template | llm | StrOutputParser()
        
        result = chain.invoke({
            "role": "Python programming",
            "topic": "decorators",
            "style": "simple"
        })
        
        print(f"\nLLM Response: {result}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def output_parsing():
    """Demonstrate output parsing."""
    print("\n🔍 Output Parsing Example")
    print("=" * 40)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Create a prompt that asks for structured output
        template = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that provides concise answers."),
            ("human", "List 3 benefits of using LangChain. Format as: 1. Benefit 2. Benefit 3. Benefit")
        ])
        
        chain = template | llm | StrOutputParser()
        result = chain.invoke({})
        
        print("Parsed output:")
        print(result)
        
    except Exception as e:
        print(f"❌ Error: {e}")

def best_practices():
    """Show best practices for LangChain usage."""
    print("\n💡 Best Practices")
    print("=" * 40)
    
    print("1. **Environment Variables**: Always use .env files for API keys")
    print("2. **Error Handling**: Wrap LLM calls in try-catch blocks")
    print("3. **Temperature**: Use lower temperature (0-0.3) for factual tasks")
    print("4. **Max Tokens**: Set appropriate limits to control costs")
    print("5. **Prompt Engineering**: Use clear, specific prompts")
    print("6. **Rate Limiting**: Be mindful of API rate limits")
    print("7. **Cost Management**: Monitor token usage and costs")

def main():
    """Run the basic setup tutorial."""
    print("🚀 LangChain Basics Tutorial - Part 1: Basic Setup")
    print("=" * 60)
    
    # Setup environment
    if not setup_environment():
        return
    
    # Run examples
    basic_llm_interaction()
    prompt_template_example()
    output_parsing()
    best_practices()
    
    print("\n✅ Tutorial complete! You now understand:")
    print("- Environment setup and API key management")
    print("- Basic LLM interactions with LangChain")
    print("- Prompt templates and formatting")
    print("- Output parsing")
    print("- Best practices for production use")

if __name__ == "__main__":
    main()
