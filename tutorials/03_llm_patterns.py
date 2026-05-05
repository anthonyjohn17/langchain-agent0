#!/usr/bin/env python3
"""
LangChain Basics Tutorial - Part 3: LLM Interaction Patterns
============================================================

This tutorial covers:
- Zero-shot learning
- Few-shot learning with examples
- Chain-of-thought reasoning
- Structured output generation
- Prompt engineering techniques
- Temperature and sampling strategies
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
from typing import List, Dict, Any

def setup_environment():
    """Load environment variables and check API keys."""
    print("🔧 Setting up environment...")
    load_dotenv()
    
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ OpenAI API key not found")
        return False
    
    print("✅ Environment setup complete!")
    return True

def zero_shot_learning():
    """Demonstrate zero-shot learning."""
    print("\n🎯 Zero-Shot Learning")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)
        
        # Zero-shot classification
        classification_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that classifies text into categories."),
            ("human", "Classify the following text into one of these categories: [Technology, Sports, Politics, Entertainment]\n\nText: {text}")
        ])
        
        texts = [
            "The new smartphone features advanced AI capabilities",
            "Team wins championship in overtime thriller",
            "New policy aims to reduce carbon emissions"
        ]
        
        chain = classification_prompt | llm | StrOutputParser()
        
        for text in texts:
            result = chain.invoke({"text": text})
            print(f"Text: {text}")
            print(f"Category: {result}\n")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def few_shot_learning():
    """Demonstrate few-shot learning with examples."""
    print("\n📚 Few-Shot Learning")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1)
        
        # Define examples for sentiment analysis
        examples = [
            {
                "text": "I love this product! It's amazing!",
                "sentiment": "positive"
            },
            {
                "text": "This is the worst thing I've ever bought.",
                "sentiment": "negative"
            },
            {
                "text": "The product works fine, nothing special.",
                "sentiment": "neutral"
            }
        ]
        
        # Create few-shot prompt template using a simpler approach
        few_shot_template = """You are a sentiment analysis expert. Analyze the sentiment of the given text.

Examples:
Text: I love this product! It's amazing!
Sentiment: positive

Text: This is the worst thing I've ever bought.
Sentiment: negative

Text: The product works fine, nothing special.
Sentiment: neutral

Now analyze this text:
Text: {input_text}
Sentiment:"""
        
        few_shot_prompt = ChatPromptTemplate.from_template(few_shot_template)
        
        chain = few_shot_prompt | llm | StrOutputParser()
        
        # Test with new examples
        test_texts = [
            "This movie exceeded all my expectations!",
            "I'm so disappointed with the service quality.",
            "The food was okay, nothing memorable."
        ]
        
        for text in test_texts:
            result = chain.invoke({"input_text": text})
            print(f"Text: {text}")
            print(f"Sentiment: {result}\n")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def chain_of_thought():
    """Demonstrate chain-of-thought reasoning."""
    print("\n🧠 Chain-of-Thought Reasoning")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1)
        
        # Create a CoT prompt for math reasoning
        cot_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a math tutor. When solving problems, show your step-by-step reasoning."),
            ("human", "Solve this problem step by step:\n\n{problem}\n\nLet me think through this step by step:")
        ])
        
        math_problems = [
            "If a train travels 120 miles in 2 hours, what is its speed in miles per hour?",
            "A rectangle has a length of 8 units and an area of 24 square units. What is its width?",
            "If 3 workers can complete a task in 6 days, how many days would it take 2 workers?"
        ]
        
        chain = cot_prompt | llm | StrOutputParser()
        
        for problem in math_problems:
            print(f"Problem: {problem}")
            result = chain.invoke({"problem": problem})
            print(f"Solution:\n{result}\n")
            print("-" * 50)
            
    except Exception as e:
        print(f"❌ Error: {e}")

def structured_output():
    """Demonstrate structured output generation."""
    print("\n🏗️ Structured Output Generation")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1)
        
        # Create prompt for structured book review
        review_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a book critic. Write a review in this exact JSON format:\n{{\n  \"title\": \"book title\",\n  \"rating\": 5,\n  \"summary\": \"brief summary\",\n  \"key_themes\": [\"theme1\", \"theme2\"],\n  \"recommendation\": \"who would enjoy this book\"\n}}"),
            ("human", "Write a review for the book: {book_title}")
        ])
        
        # Create chain with JSON output parser
        json_parser = JsonOutputParser()
        chain = review_prompt | llm | json_parser
        
        # Test with a book
        book_title = "The Great Gatsby by F. Scott Fitzgerald"
        result = chain.invoke({"book_title": book_title})
        
        print(f"Book: {book_title}")
        print(f"Structured Review:")
        
        # Handle the result properly
        if isinstance(result, dict):
            print(f"  Title: {result.get('title', 'N/A')}")
            print(f"  Rating: {result.get('rating', 'N/A')}/5")
            print(f"  Summary: {result.get('summary', 'N/A')}")
            themes = result.get('key_themes', [])
            if isinstance(themes, list):
                print(f"  Key Themes: {', '.join(themes)}")
            else:
                print(f"  Key Themes: {themes}")
            print(f"  Recommendation: {result.get('recommendation', 'N/A')}")
        else:
            print(f"  Raw result: {result}")
            print(f"  Result type: {type(result)}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("This is expected if the model doesn't return valid JSON")

def temperature_sampling():
    """Demonstrate different temperature and sampling strategies."""
    print("\n🌡️ Temperature and Sampling Strategies")
    print("=" * 30)
    
    try:
        # Test different temperature settings
        temperatures = [0.0, 0.3, 0.7, 1.0]
        prompt = "Write a creative story about a robot learning to paint."
        
        for temp in temperatures:
            llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=temp, max_tokens=100)
            response = llm.invoke([HumanMessage(content=prompt)])
            
            print(f"\nTemperature {temp}:")
            print(f"Response: {response.content[:150]}...")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def prompt_engineering_techniques():
    """Show various prompt engineering techniques."""
    print("\n🔧 Prompt Engineering Techniques")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1)
        
        # Technique 1: Role-based prompting
        role_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert {role} with 20 years of experience. Provide detailed, professional advice."),
            ("human", "{question}")
        ])
        
        # Technique 2: Constraint-based prompting
        constraint_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Always respond in exactly {word_count} words."),
            ("human", "{question}")
        ])
        
        # Technique 3: Format-based prompting
        format_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Format your response as:\n- Point 1\n- Point 2\n- Point 3"),
            ("human", "{question}")
        ])
        
        # Test different techniques
        question = "What are the benefits of exercise?"
        
        print("1. Role-based prompting (Fitness Trainer):")
        role_chain = role_prompt | llm | StrOutputParser()
        result = role_chain.invoke({"role": "fitness trainer", "question": question})
        print(f"   {result[:100]}...")
        
        print("\n2. Constraint-based prompting (50 words):")
        constraint_chain = constraint_prompt | llm | StrOutputParser()
        result = constraint_chain.invoke({"word_count": "50", "question": question})
        print(f"   {result}")
        
        print("\n3. Format-based prompting:")
        format_chain = format_prompt | llm | StrOutputParser()
        result = format_chain.invoke({"question": question})
        print(f"   {result}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def best_practices():
    """Show best practices for LLM interaction patterns."""
    print("\n💡 Best Practices")
    print("=" * 30)
    
    print("1. **Zero-Shot Learning**:")
    print("   - Use for simple, well-defined tasks")
    print("   - Provide clear instructions")
    print("   - Set appropriate temperature (0.1-0.3)")
    
    print("\n2. **Few-Shot Learning**:")
    print("   - Provide 2-5 high-quality examples")
    print("   - Ensure examples are diverse and representative")
    print("   - Use consistent formatting")
    
    print("\n3. **Chain-of-Thought**:")
    print("   - Use for complex reasoning tasks")
    print("   - Encourage step-by-step thinking")
    print("   - Validate intermediate steps")
    
    print("\n4. **Structured Output**:")
    print("   - Use Pydantic models for validation")
    print("   - Provide clear field descriptions")
    print("   - Handle parsing errors gracefully")
    
    print("\n5. **Temperature Settings**:")
    print("   - 0.0-0.2: Factual, deterministic")
    print("   - 0.3-0.5: Balanced, creative")
    print("   - 0.6-1.0: Highly creative, varied")
    
    print("\n6. **Prompt Engineering**:")
    print("   - Be specific and clear")
    print("   - Use role-based prompts when appropriate")
    print("   - Test and iterate on prompts")
    print("   - Consider context length limitations")

def main():
    """Run the LLM interaction patterns tutorial."""
    print("🚀 LangChain Basics Tutorial - Part 3: LLM Interaction Patterns")
    print("=" * 70)
    
    # Setup environment
    if not setup_environment():
        return
    
    # Run examples
    zero_shot_learning()
    few_shot_learning()
    chain_of_thought()
    structured_output()
    temperature_sampling()
    prompt_engineering_techniques()
    best_practices()
    
    print("\n✅ Tutorial complete! You now understand:")
    print("- Zero-shot and few-shot learning patterns")
    print("- Chain-of-thought reasoning")
    print("- Structured output generation")
    print("- Temperature and sampling strategies")
    print("- Advanced prompt engineering techniques")
    print("- Best practices for each pattern")

if __name__ == "__main__":
    main()
