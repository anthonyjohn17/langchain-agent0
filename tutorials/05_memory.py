#!/usr/bin/env python3
"""
LangChain Basics Tutorial - Part 5: Memory Management
=====================================================

This tutorial covers:
- Basic memory types (Buffer, Summary, etc.)
- Conversation memory management
- Memory in chains and agents
- Custom memory implementations
- Memory best practices
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.memory import (
    ConversationBufferMemory,
    ConversationSummaryMemory,
    ConversationBufferWindowMemory,
    ConversationTokenBufferMemory,
    ConversationSummaryBufferMemory
)
from langchain.chains import ConversationChain
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.tools import Tool
from langchain_core.prompts import MessagesPlaceholder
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

def basic_memory_types():
    """Demonstrate different types of memory."""
    print("\n🧠 Basic Memory Types")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # 1. Conversation Buffer Memory (stores all messages)
        print("1. Conversation Buffer Memory:")
        buffer_memory = ConversationBufferMemory()
        buffer_memory.save_context(
            {"input": "Hi, my name is Alice"},
            {"output": "Hello Alice! Nice to meet you."}
        )
        buffer_memory.save_context(
            {"input": "What's my name?"},
            {"output": "Your name is Alice!"}
        )
        print(f"   Memory: {buffer_memory.load_memory_variables({})}")
        
        # 2. Conversation Summary Memory (summarizes long conversations)
        print("\n2. Conversation Summary Memory:")
        summary_memory = ConversationSummaryMemory(llm=llm)
        summary_memory.save_context(
            {"input": "Hi, my name is Alice"},
            {"output": "Hello Alice! Nice to meet you."}
        )
        summary_memory.save_context(
            {"input": "What's my name?"},
            {"output": "Your name is Alice!"}
        )
        print(f"   Memory: {summary_memory.load_memory_variables({})}")
        
        # 3. Conversation Buffer Window Memory (stores last N messages)
        print("\n3. Conversation Buffer Window Memory (k=2):")
        window_memory = ConversationBufferWindowMemory(k=2)
        window_memory.save_context(
            {"input": "Hi, my name is Alice"},
            {"output": "Hello Alice! Nice to meet you."}
        )
        window_memory.save_context(
            {"input": "What's my name?"},
            {"output": "Your name is Alice!"}
        )
        window_memory.save_context(
            {"input": "How are you today?"},
            {"output": "I'm doing well, thank you for asking!"}
        )
        print(f"   Memory: {window_memory.load_memory_variables({})}")
        
        # 4. Conversation Token Buffer Memory (stores messages up to token limit)
        print("\n4. Conversation Token Buffer Memory (max_token_limit=100):")
        token_memory = ConversationTokenBufferMemory(llm=llm, max_token_limit=100)
        token_memory.save_context(
            {"input": "Hi, my name is Alice"},
            {"output": "Hello Alice! Nice to meet you."}
        )
        token_memory.save_context(
            {"input": "What's my name?"},
            {"output": "Your name is Alice!"}
        )
        print(f"   Memory: {token_memory.load_memory_variables({})}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def conversation_memory():
    """Demonstrate conversation memory in practice."""
    print("\n💬 Conversation Memory")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Create a conversation chain with memory
        conversation = ConversationChain(
            llm=llm,
            memory=ConversationBufferMemory(),
            verbose=True
        )
        
        # Simulate a conversation
        questions = [
            "Hi, my name is Bob.",
            "What's my name?",
            "I'm a software engineer. What do I do?",
            "What's my profession?",
            "How long have we been talking?"
        ]
        
        for question in questions:
            print(f"\nHuman: {question}")
            response = conversation.predict(input=question)
            print(f"AI: {response}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def memory_in_chains():
    """Demonstrate memory usage in custom chains."""
    print("\n⛓️ Memory in Chains")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Create a chain that remembers user preferences
        class PreferenceChain:
            def __init__(self, llm):
                self.llm = llm
                self.memory = ConversationBufferMemory()
                self.prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a helpful assistant that remembers user preferences."),
                    MessagesPlaceholder(variable_name="chat_history"),
                    ("human", "{input}")
                ])
            
            def run(self, user_input):
                # Load memory
                memory_variables = self.memory.load_memory_variables({})
                chat_history = memory_variables.get("chat_history", [])
                
                # Create chain
                chain = self.prompt | llm | StrOutputParser()
                
                # Run chain
                result = chain.invoke({
                    "input": user_input,
                    "chat_history": chat_history
                })
                
                # Save to memory
                self.memory.save_context(
                    {"input": user_input},
                    {"output": result}
                )
                
                return result
        
        # Test the preference chain
        preference_chain = PreferenceChain(llm)
        
        preferences = [
            "I prefer action movies over romantic comedies",
            "My favorite color is blue",
            "I enjoy hiking on weekends",
            "What are my preferences?"
        ]
        
        for pref in preferences:
            print(f"\nUser: {pref}")
            response = preference_chain.run(pref)
            print(f"AI: {response}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def memory_in_agents():
    """Demonstrate memory usage in agents."""
    print("\n🤖 Memory in Agents")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Define tools
        def get_user_info():
            """Get information about the user from memory."""
            return "User information stored in memory"
        
        def remember_preference(preference):
            """Remember a user preference."""
            return f"Remembered: {preference}"
        
        tools = [
            Tool(
                name="get_user_info",
                func=get_user_info,
                description="Get information about the user from memory"
            ),
            Tool(
                name="remember_preference",
                func=remember_preference,
                description="Remember a user preference"
            )
        ]
        
        # Create agent with memory
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant with memory. Remember user preferences and use them in conversations."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        agent = create_openai_functions_agent(llm, tools, prompt)
        
        # Create agent executor with memory
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            memory=memory,
            verbose=True
        )
        
        # Test the agent with memory
        questions = [
            "Remember that I love pizza",
            "What do you know about me?",
            "I also enjoy reading science fiction",
            "What are my preferences?",
            "Can you remind me what I told you about food?"
        ]
        
        for question in questions:
            print(f"\nUser: {question}")
            result = agent_executor.invoke({"input": question})
            print(f"AI: {result['output']}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def custom_memory():
    """Demonstrate custom memory implementation."""
    print("\n⚙️ Custom Memory")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Custom memory that stores user facts
        class UserFactMemory:
            def __init__(self):
                self.facts = {}
                self.conversation_history = []
            
            def save_context(self, inputs, outputs):
                """Save conversation context and extract facts."""
                self.conversation_history.append({
                    "input": inputs.get("input", ""),
                    "output": outputs.get("output", "")
                })
                
                # Extract facts from user input
                user_input = inputs.get("input", "")
                if "my name is" in user_input.lower():
                    name = user_input.split("my name is")[-1].strip().rstrip(".")
                    self.facts["name"] = name
                elif "i am" in user_input.lower() or "i'm" in user_input.lower():
                    # Extract profession, age, etc.
                    if "years old" in user_input.lower():
                        age = user_input.split("i am")[-1].split("years old")[0].strip()
                        self.facts["age"] = age
                    elif any(word in user_input.lower() for word in ["engineer", "doctor", "teacher", "student"]):
                        for word in ["engineer", "doctor", "teacher", "student"]:
                            if word in user_input.lower():
                                self.facts["profession"] = word
                                break
            
            def load_memory_variables(self, inputs):
                """Load memory variables."""
                return {
                    "facts": self.facts,
                    "conversation_history": self.conversation_history
                }
            
            def clear(self):
                """Clear memory."""
                self.facts = {}
                self.conversation_history = []
        
        # Test custom memory
        custom_memory = UserFactMemory()
        
        # Simulate conversation
        conversation_data = [
            ("Hi, my name is Charlie", "Hello Charlie! Nice to meet you."),
            ("I am 28 years old", "That's great! You're 28 years old."),
            ("I'm a software engineer", "Software engineering is a great field!"),
            ("What do you know about me?", "Let me check my memory...")
        ]
        
        for user_input, ai_output in conversation_data:
            custom_memory.save_context(
                {"input": user_input},
                {"output": ai_output}
            )
            print(f"User: {user_input}")
            print(f"AI: {ai_output}")
        
        # Show what's in memory
        memory_vars = custom_memory.load_memory_variables({})
        print(f"\n📝 Memory Contents:")
        print(f"Facts: {memory_vars['facts']}")
        print(f"Conversation History: {len(memory_vars['conversation_history'])} messages")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def memory_management():
    """Demonstrate memory management techniques."""
    print("\n🔧 Memory Management")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Create different memory types
        buffer_memory = ConversationBufferMemory()
        summary_memory = ConversationSummaryMemory(llm=llm)
        window_memory = ConversationBufferWindowMemory(k=3)
        
        # Simulate long conversation
        long_conversation = [
            "Hi, I'm David",
            "I work as a data scientist",
            "I have a dog named Max",
            "I live in San Francisco",
            "I enjoy playing guitar",
            "My favorite food is sushi",
            "I'm learning machine learning",
            "What do you remember about me?"
        ]
        
        print("Testing different memory types with long conversation:")
        
        # Test buffer memory
        print("\n1. Buffer Memory (stores everything):")
        for message in long_conversation[:-1]:  # Skip the last question
            buffer_memory.save_context(
                {"input": message},
                {"output": f"Response to: {message}"}
            )
        buffer_vars = buffer_memory.load_memory_variables({})
        print(f"   Messages stored: {len(buffer_vars.get('chat_history', []))}")
        
        # Test summary memory
        print("\n2. Summary Memory (summarizes long conversations):")
        for message in long_conversation[:-1]:
            summary_memory.save_context(
                {"input": message},
                {"output": f"Response to: {message}"}
            )
        summary_vars = summary_memory.load_memory_variables({})
        print(f"   Summary: {summary_vars.get('chat_history', '')[:100]}...")
        
        # Test window memory
        print("\n3. Window Memory (stores last 3 messages):")
        for message in long_conversation[:-1]:
            window_memory.save_context(
                {"input": message},
                {"output": f"Response to: {message}"}
            )
        window_vars = window_memory.load_memory_variables({})
        print(f"   Messages stored: {len(window_vars.get('chat_history', []))}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def best_practices():
    """Show best practices for memory management."""
    print("\n💡 Best Practices")
    print("=" * 30)
    
    print("1. **Memory Selection**:")
    print("   - Buffer Memory: For short conversations and debugging")
    print("   - Summary Memory: For long conversations and cost efficiency")
    print("   - Window Memory: For recent context focus")
    print("   - Token Buffer: For token budget management")
    
    print("\n2. **Memory Management**:")
    print("   - Clear memory when starting new sessions")
    print("   - Monitor memory size and performance")
    print("   - Use appropriate memory types for use case")
    print("   - Implement memory cleanup strategies")
    
    print("\n3. **Privacy and Security**:")
    print("   - Don't store sensitive information in memory")
    print("   - Implement memory encryption if needed")
    print("   - Clear memory after sensitive conversations")
    print("   - Use memory expiration policies")
    
    print("\n4. **Performance Optimization**:")
    print("   - Use summary memory for long conversations")
    print("   - Implement memory caching strategies")
    print("   - Monitor token usage with memory")
    print("   - Use streaming for memory-intensive operations")
    
    print("\n5. **Testing and Debugging**:")
    print("   - Test memory with various conversation lengths")
    print("   - Verify memory persistence across sessions")
    print("   - Monitor memory behavior in production")
    print("   - Implement memory debugging tools")

def main():
    """Run the memory management tutorial."""
    print("🚀 LangChain Basics Tutorial - Part 5: Memory Management")
    print("=" * 60)
    
    # Setup environment
    if not setup_environment():
        return
    
    # Run examples
    basic_memory_types()
    conversation_memory()
    memory_in_chains()
    memory_in_agents()
    custom_memory()
    memory_management()
    best_practices()
    
    print("\n✅ Tutorial complete! You now understand:")
    print("- Different types of memory in LangChain")
    print("- Using memory in conversations and chains")
    print("- Implementing memory in agents")
    print("- Creating custom memory systems")
    print("- Memory management and optimization")
    print("- Best practices for production use")

if __name__ == "__main__":
    main()
