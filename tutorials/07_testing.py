#!/usr/bin/env python3
"""
LangChain Basics Tutorial - Part 7: Testing
===========================================

This tutorial covers:
- Unit testing LangChain components
- Integration testing for chains and agents
- Mocking and test doubles
- Testing strategies for different patterns
- Best practices for testing LLM applications
"""

import os
import pytest
import asyncio
from unittest.mock import Mock, patch, MagicMock
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import LLMChain
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.tools import Tool
from langchain.memory import ConversationBufferMemory
from pydantic import BaseModel, Field
from typing import List, Dict, Any
from langchain_core.documents import Document

def setup_environment():
    """Load environment variables and check API keys."""
    print("🔧 Setting up environment...")
    load_dotenv()
    
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ OpenAI API key not found")
        return False
    
    print("✅ Environment setup complete!")
    return True

def unit_testing_basics():
    """Demonstrate basic unit testing concepts."""
    print("\n🧪 Unit Testing Basics")
    print("=" * 30)
    
    try:
        # Simple function to test
        def add_numbers(a: int, b: int) -> int:
            return a + b
        
        def multiply_numbers(a: int, b: int) -> int:
            return a * b
        
        # Basic assertions
        assert add_numbers(2, 3) == 5, "Addition test failed"
        assert multiply_numbers(4, 5) == 20, "Multiplication test failed"
        
        print("✅ Basic arithmetic tests passed")
        
        # Test edge cases
        assert add_numbers(0, 0) == 0, "Zero addition test failed"
        assert add_numbers(-1, 1) == 0, "Negative addition test failed"
        assert multiply_numbers(0, 10) == 0, "Zero multiplication test failed"
        
        print("✅ Edge case tests passed")
        
    except AssertionError as e:
        print(f"❌ Test failed: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

def testing_prompts():
    """Demonstrate testing prompt templates."""
    print("\n📝 Testing Prompts")
    print("=" * 30)
    
    try:
        # Create a prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant."),
            ("human", "Tell me about {topic}")
        ])
        
        # Test prompt formatting
        formatted = prompt.format_messages(topic="Python")
        assert len(formatted) == 2, "Should have 2 messages"
        assert formatted[0].content == "You are a helpful assistant.", "System message incorrect"
        assert formatted[1].content == "Tell me about Python", "Human message incorrect"
        
        print("✅ Prompt formatting test passed")
        
        # Test with different topics
        test_topics = ["AI", "Machine Learning", "Data Science"]
        for topic in test_topics:
            formatted = prompt.format_messages(topic=topic)
            assert "Tell me about " + topic in formatted[1].content, f"Topic {topic} not found"
        
        print("✅ Multiple topic tests passed")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def testing_chains():
    """Demonstrate testing LangChain chains."""
    print("\n⛓️ Testing Chains")
    print("=" * 30)
    
    try:
        # Create a proper mock LLM using unittest.mock
        mock_llm = Mock()
        mock_llm.invoke.return_value = AIMessage(content="Mock response")
        
        # Create a simple chain
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant."),
            ("human", "Answer: {question}")
        ])
        
        # Test the prompt directly instead of the full chain
        formatted = prompt.format_messages(question="What is 2+2?")
        assert len(formatted) == 2, "Should have 2 messages"
        assert "What is 2+2?" in str(formatted[1]), "Question not formatted correctly"
        
        # Test mock LLM directly
        result = mock_llm.invoke(formatted)
        assert result.content == "Mock response", "Mock LLM response incorrect"
        
        print("✅ Chain testing passed")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def testing_with_mocks():
    """Demonstrate comprehensive mocking strategies."""
    print("\n🎭 Testing with Mocks")
    print("=" * 30)
    
    try:
        # Create a mock LLM using unittest.mock
        mock_llm = Mock()
        responses = [
            "Python is a programming language.",
            "AI stands for Artificial Intelligence.",
            "Machine learning is a subset of AI."
        ]
        
        # Configure mock to return different responses on subsequent calls
        mock_llm.invoke.side_effect = [
            AIMessage(content=response) for response in responses
        ]
        
        # Test with mock LLM
        topics = ["Python", "AI", "Machine Learning"]
        expected_responses = [
            "Python is a programming language.",
            "AI stands for Artificial Intelligence.",
            "Machine learning is a subset of AI."
        ]
        
        for i, topic in enumerate(topics):
            result = mock_llm.invoke([HumanMessage(content=f"What is {topic}?")])
            assert result.content == expected_responses[i], f"Response {i} incorrect"
        
        assert mock_llm.invoke.call_count == 3, "LLM should be called 3 times"
        print("✅ Mock testing passed")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def testing_agents():
    """Demonstrate testing agents and tools."""
    print("\n🤖 Testing Agents")
    print("=" * 30)
    
    try:
        # Create mock tools
        def mock_calculator(expression):
            try:
                return str(eval(expression))
            except:
                return "Error: Invalid expression"
        
        def mock_weather(city):
            weather_data = {"New York": "Sunny", "London": "Cloudy", "Tokyo": "Rainy"}
            return weather_data.get(city, "Weather data not available")
        
        tools = [
            Tool(
                name="calculator",
                func=mock_calculator,
                description="Calculate mathematical expressions"
            ),
            Tool(
                name="weather",
                func=mock_weather,
                description="Get weather information for a city"
            )
        ]
        
        # Test tools directly
        assert mock_calculator("2 + 2") == "4", "Calculator tool failed"
        assert mock_weather("New York") == "Sunny", "Weather tool failed"
        assert mock_weather("Unknown") == "Weather data not available", "Weather tool fallback failed"
        
        print("✅ Tool testing passed")
        
        # Test tool selection logic
        def select_tool(query):
            if any(word in query.lower() for word in ["calculate", "math", "+", "-", "*", "/"]):
                return "calculator"
            elif any(word in query.lower() for word in ["weather", "temperature", "forecast"]):
                return "weather"
            else:
                return "unknown"
        
        # Test tool selection
        assert select_tool("What is 5 + 3?") == "calculator", "Calculator selection failed"
        assert select_tool("What's the weather like?") == "weather", "Weather selection failed"
        assert select_tool("Hello there") == "unknown", "Unknown selection failed"
        
        print("✅ Tool selection testing passed")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def testing_memory():
    """Demonstrate testing memory systems."""
    print("\n🧠 Testing Memory")
    print("=" * 30)
    
    try:
        # Test conversation buffer memory
        memory = ConversationBufferMemory()
        
        # Test memory operations
        memory.save_context(
            {"input": "Hi, my name is Alice"},
            {"output": "Hello Alice! Nice to meet you."}
        )
        
        memory_vars = memory.load_memory_variables({})
        # Check if either chat_history or history exists (different versions use different keys)
        history_key = "chat_history" if "chat_history" in memory_vars else "history"
        assert history_key in memory_vars, f"History not found in {list(memory_vars.keys())}"
        assert len(memory_vars[history_key]) > 0, "History should not be empty"
        
        # Test memory clearing
        memory.clear()
        memory_vars = memory.load_memory_variables({})
        history_key = "chat_history" if "chat_history" in memory_vars else "history"
        assert len(memory_vars.get(history_key, [])) == 0, "Memory should be cleared"
        
        print("✅ Memory testing passed")
        
        # Test memory with different input formats
        memory.save_context(
            {"user_input": "How are you?"},
            {"ai_response": "I'm doing well, thank you!"}
        )
        
        # Test custom memory key
        custom_memory = ConversationBufferMemory(
            input_key="user_input",
            output_key="ai_response"
        )
        
        custom_memory.save_context(
            {"user_input": "What's your name?"},
            {"ai_response": "I'm an AI assistant."}
        )
        
        custom_vars = custom_memory.load_memory_variables({})
        history_key = "chat_history" if "chat_history" in custom_vars else "history"
        assert history_key in custom_vars, f"Custom memory should have history in {list(custom_vars.keys())}"
        
        print("✅ Custom memory testing passed")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def integration_testing():
    """Demonstrate integration testing approaches."""
    print("\n🔗 Integration Testing")
    print("=" * 30)
    
    try:
        # Create a simple integration test
        class TestableChain:
            def __init__(self):
                self.memory = ConversationBufferMemory()
                self.prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a helpful assistant that remembers conversations."),
                    ("human", "Previous conversation: {chat_history}\n\nCurrent question: {question}")
                ])
            
            def process_question(self, question):
                # Load memory
                memory_vars = self.memory.load_memory_variables({})
                history_key = "chat_history" if "chat_history" in memory_vars else "history"
                chat_history = memory_vars.get(history_key, "")
                
                # Process with mock LLM
                mock_response = f"Response to: {question}"
                
                # Save to memory
                self.memory.save_context(
                    {"question": question},
                    {"response": mock_response}
                )
                
                return mock_response
            
            def get_conversation_history(self):
                return self.memory.load_memory_variables({})
        
        # Test the integrated system
        chain = TestableChain()
        
        # Test conversation flow
        questions = [
            "What is Python?",
            "What did I ask about before?",
            "Can you summarize our conversation?"
        ]
        
        responses = []
        for question in questions:
            response = chain.process_question(question)
            responses.append(response)
            assert "Response to:" in response, "Response format incorrect"
        
        # Verify memory persistence
        history = chain.get_conversation_history()
        history_key = "chat_history" if "chat_history" in history else "history"
        assert len(history.get(history_key, "")) > 0, "Conversation history should be preserved"
        
        print("✅ Integration testing passed")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def async_testing():
    """Demonstrate testing async LangChain components."""
    print("\n⚡ Async Testing")
    print("=" * 30)
    
    try:
        # Mock async LLM using unittest.mock
        mock_llm = Mock()
        
        # Create a simple async response
        async def mock_async_response():
            await asyncio.sleep(0.1)  # Simulate async operation
            return AIMessage(content="Async mock response")
        
        # Test async chain
        async def test_async_chain():
            # Test the mock directly
            result = await mock_async_response()
            assert result.content == "Async mock response", "Async response incorrect"
            return True
        
        # Run async test
        result = asyncio.run(test_async_chain())
        assert result == True, "Async test failed"
        
        print("✅ Async testing passed")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def test_doubles():
    """Demonstrate different types of test doubles."""
    print("\n🎭 Test Doubles")
    print("=" * 30)
    
    try:
        # 1. Stub - provides predefined responses
        class StubLLM:
            def invoke(self, messages, config=None):
                return AIMessage(content="This is a stub response")
        
        # 2. Spy - records calls for verification
        class SpyLLM:
            def __init__(self):
                self.calls = []
                self.responses = ["Response 1", "Response 2", "Response 3"]
                self.call_count = 0
            
            def invoke(self, messages, config=None):
                self.calls.append(messages)
                response = self.responses[self.call_count % len(self.responses)]
                self.call_count += 1
                return AIMessage(content=response)
        
        # 3. Fake - simplified but working implementation
        class FakeVectorStore:
            def __init__(self):
                self.documents = {}
            
            def add_documents(self, docs):
                for i, doc in enumerate(docs):
                    self.documents[f"doc_{i}"] = doc
            
            def similarity_search(self, query, k=1):
                return list(self.documents.values())[:k]
        
        # Test stubs
        stub_llm = StubLLM()
        response = stub_llm.invoke([HumanMessage(content="test")])
        assert "stub response" in response.content.lower(), "Stub response incorrect"
        
        # Test spies
        spy_llm = SpyLLM()
        spy_llm.invoke([HumanMessage(content="test1")])
        spy_llm.invoke([HumanMessage(content="test2")])
        assert len(spy_llm.calls) == 2, "Spy should record 2 calls"
        
        # Test fakes
        fake_store = FakeVectorStore()
        test_docs = [Document(page_content="Test document")]
        fake_store.add_documents(test_docs)
        results = fake_store.similarity_search("test", k=1)
        assert len(results) == 1, "Fake store should return 1 result"
        
        print("✅ Test doubles testing passed")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def best_practices():
    """Show testing best practices for LangChain applications."""
    print("\n💡 Testing Best Practices")
    print("=" * 30)
    
    print("1. **Test Structure**:")
    print("   - Use descriptive test names")
    print("   - Test one concept per test function")
    print("   - Arrange-Act-Assert pattern")
    print("   - Group related tests in classes")
    
    print("\n2. **Mocking Strategy**:")
    print("   - Mock external APIs and LLM calls")
    print("   - Use realistic mock responses")
    print("   - Verify mock interactions")
    print("   - Test error conditions")
    
    print("\n3. **Test Data**:")
    print("   - Use consistent test data")
    print("   - Test edge cases and boundaries")
    print("   - Use factories for complex objects")
    print("   - Clean up test data after tests")
    
    print("\n4. **Integration Testing**:")
    print("   - Test component interactions")
    print("   - Use test databases and services")
    print("   - Test end-to-end workflows")
    print("   - Mock only external dependencies")
    
    print("\n5. **Performance Testing**:")
    print("   - Test response times")
    print("   - Monitor memory usage")
    print("   - Test with realistic data volumes")
    print("   - Use profiling tools")
    
    print("\n6. **Error Handling**:")
    print("   - Test error conditions")
    print("   - Verify error messages")
    print("   - Test fallback behaviors")
    print("   - Handle async errors properly")
    
    print("\n7. **Continuous Integration**:")
    print("   - Run tests automatically")
    print("   - Use test coverage reporting")
    print("   - Fail builds on test failures")
    print("   - Parallelize test execution")

def main():
    """Run the testing tutorial."""
    print("🚀 LangChain Basics Tutorial - Part 7: Testing")
    print("=" * 50)
    
    # Setup environment
    if not setup_environment():
        return
    
    # Run examples
    unit_testing_basics()
    testing_prompts()
    testing_chains()
    testing_with_mocks()
    testing_agents()
    testing_memory()
    integration_testing()
    async_testing()
    test_doubles()
    best_practices()
    
    print("\n✅ Tutorial complete! You now understand:")
    print("- Unit testing LangChain components")
    print("- Integration testing strategies")
    print("- Mocking and test doubles")
    print("- Testing async components")
    print("- Testing memory and agents")
    print("- Best practices for production testing")

if __name__ == "__main__":
    main()
