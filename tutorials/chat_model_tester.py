#!/usr/bin/env python3
"""
Chat Model Tester Component
===========================

A comprehensive testing component for evaluating different chat models:
- OpenAI GPT models
- Google Gemini models (including 2.5 Flash)
- Anthropic Claude models
- Custom model configurations
- Performance benchmarking
- Response quality analysis
"""

import os
import time
import json
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
from datetime import datetime
from dotenv import load_dotenv

# LangChain imports
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

# Model providers
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic

@dataclass
class TestResult:
    """Data class for storing test results."""
    model_name: str
    provider: str
    prompt: str
    response: str
    response_time: float
    token_count: Optional[int] = None
    cost: Optional[float] = None
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

class ChatModelTester:
    """Comprehensive chat model testing and evaluation tool."""
    
    def __init__(self):
        """Initialize the tester with environment setup."""
        self.setup_environment()
        self.models = {}
        self.test_results = []
        self.initialize_models()
    
    def setup_environment(self):
        """Load environment variables and check API keys."""
        print("🔧 Setting up environment...")
        load_dotenv()
        
        # Check for available API keys
        self.api_keys = {
            'openai': os.getenv('OPENAI_API_KEY'),
            'google': os.getenv('GOOGLE_API_KEY'),
            'anthropic': os.getenv('ANTHROPIC_API_KEY')
        }
        
        available_providers = [k for k, v in self.api_keys.items() if v]
        if not available_providers:
            print("❌ No API keys found. Please set up your environment variables.")
            return False
        
        print(f"✅ Available providers: {', '.join(available_providers)}")
        return True
    
    def initialize_models(self):
        """Initialize available chat models."""
        print("\n🤖 Initializing chat models...")
        
        # OpenAI Models (Primary choice)
        if self.api_keys['openai']:
            self.models['gpt-4'] = ChatOpenAI(
                model="gpt-4",
                temperature=0.1,
                max_tokens=1000
            )
            self.models['gpt-3.5-turbo'] = ChatOpenAI(
                model="gpt-3.5-turbo",
                temperature=0.1,
                max_tokens=1000
            )
            self.models['gpt-4-turbo'] = ChatOpenAI(
                model="gpt-4-turbo-preview",
                temperature=0.1,
                max_tokens=1000
            )
            print("✅ OpenAI models initialized (Primary)")
        
        # Google Gemini Models (Secondary choice)
        if self.api_keys['google']:
            self.models['gemini-2.5-flash'] = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash-exp",
                temperature=0.1,
                max_output_tokens=1000
            )
            self.models['gemini-1.5-pro'] = ChatGoogleGenerativeAI(
                model="gemini-1.5-pro",
                temperature=0.1,
                max_output_tokens=1000
            )
            print("✅ Google Gemini models initialized (Secondary)")
        
        # Anthropic Claude Models (Tertiary choice)
        if self.api_keys['anthropic']:
            self.models['claude-3-sonnet'] = ChatAnthropic(
                model="claude-3-sonnet-20240229",
                temperature=0.1,
                max_tokens=1000
            )
            self.models['claude-3-haiku'] = ChatAnthropic(
                model="claude-3-haiku-20240307",
                temperature=0.1,
                max_tokens=1000
            )
            print("✅ Anthropic Claude models initialized (Tertiary)")
        
        print(f"📊 Total models available: {len(self.models)}")
    
    def test_single_model(self, model_name: str, prompt: str, system_message: str = None) -> TestResult:
        """Test a single model with a given prompt."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
        
        model = self.models[model_name]
        
        # Prepare messages
        messages = []
        if system_message:
            messages.append(SystemMessage(content=system_message))
        messages.append(HumanMessage(content=prompt))
        
        # Test the model
        start_time = time.time()
        try:
            response = model.invoke(messages)
            response_time = time.time() - start_time
            
            result = TestResult(
                model_name=model_name,
                provider=self._get_provider(model_name),
                prompt=prompt,
                response=response.content,
                response_time=response_time
            )
            
            return result
            
        except Exception as e:
            print(f"❌ Error testing {model_name}: {e}")
            return None
    
    def benchmark_models(self, prompt: str, system_message: str = None, 
                        models: List[str] = None) -> List[TestResult]:
        """Benchmark multiple models with the same prompt."""
        if models is None:
            models = list(self.models.keys())
        
        print(f"\n🏁 Benchmarking {len(models)} models...")
        print(f"Prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")
        
        results = []
        for model_name in models:
            print(f"\n🔄 Testing {model_name}...")
            result = self.test_single_model(model_name, prompt, system_message)
            if result:
                results.append(result)
                print(f"✅ {model_name}: {result.response_time:.2f}s")
            else:
                print(f"❌ {model_name}: Failed")
        
        self.test_results.extend(results)
        return results
    
    def compare_responses(self, results: List[TestResult]) -> None:
        """Compare and analyze responses from different models."""
        print("\n📊 Response Comparison Analysis")
        print("=" * 50)
        
        # Sort by response time
        results.sort(key=lambda x: x.response_time)
        
        print("\n⏱️  Performance Ranking:")
        for i, result in enumerate(results, 1):
            print(f"{i}. {result.model_name}: {result.response_time:.2f}s")
        
        print("\n📝 Response Lengths:")
        for result in results:
            response_length = len(result.response)
            print(f"  {result.model_name}: {response_length} characters")
        
        print("\n🔍 Response Quality Analysis:")
        for result in results:
            # Simple quality metrics
            response = result.response.lower()
            has_code = any(keyword in response for keyword in ['```', 'def ', 'class ', 'import '])
            has_list = any(char in response for char in ['-', '•', '1.', '2.'])
            has_question = '?' in result.response
            
            print(f"\n  {result.model_name}:")
            print(f"    - Contains code: {'Yes' if has_code else 'No'}")
            print(f"    - Contains list: {'Yes' if has_list else 'No'}")
            print(f"    - Asks questions: {'Yes' if has_question else 'No'}")
            print(f"    - Response: {result.response[:100]}{'...' if len(result.response) > 100 else ''}")
    
    def run_test_suite(self, test_cases: List[Dict[str, str]]) -> None:
        """Run a comprehensive test suite."""
        print("\n🧪 Running Comprehensive Test Suite")
        print("=" * 50)
        
        all_results = []
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n📋 Test Case {i}: {test_case['name']}")
            print(f"System: {test_case.get('system', 'None')}")
            print(f"Prompt: {test_case['prompt']}")
            
            results = self.benchmark_models(
                prompt=test_case['prompt'],
                system_message=test_case.get('system'),
                models=test_case.get('models', list(self.models.keys()))
            )
            
            if results:
                self.compare_responses(results)
                all_results.extend(results)
            
            print("-" * 50)
        
        print(f"\n✅ Test suite complete! Total tests: {len(all_results)}")
        return all_results
    
    def save_results(self, filename: str = None) -> None:
        """Save test results to a JSON file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"chat_model_test_results_{timestamp}.json"
        
        # Convert results to serializable format
        serializable_results = []
        for result in self.test_results:
            serializable_results.append({
                'model_name': result.model_name,
                'provider': result.provider,
                'prompt': result.prompt,
                'response': result.response,
                'response_time': result.response_time,
                'token_count': result.token_count,
                'cost': result.cost,
                'timestamp': result.timestamp
            })
        
        with open(filename, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"💾 Results saved to {filename}")
    
    def _get_provider(self, model_name: str) -> str:
        """Get the provider name for a given model."""
        if 'gpt' in model_name:
            return 'OpenAI'
        elif 'gemini' in model_name:
            return 'Google'
        elif 'claude' in model_name:
            return 'Anthropic'
        else:
            return 'Unknown'
    
    def get_available_models(self) -> List[str]:
        """Get list of available model names."""
        return list(self.models.keys())
    
    def get_model_info(self) -> Dict[str, Dict[str, Any]]:
        """Get detailed information about available models."""
        info = {}
        for name, model in self.models.items():
            info[name] = {
                'provider': self._get_provider(name),
                'model_type': type(model).__name__,
                'temperature': getattr(model, 'temperature', 'N/A'),
                'max_tokens': getattr(model, 'max_tokens', getattr(model, 'max_output_tokens', 'N/A'))
            }
        return info
    
    def get_default_openai_model(self) -> str:
        """Get the default OpenAI model for testing."""
        openai_models = [name for name in self.models.keys() if 'gpt' in name]
        if openai_models:
            # Prefer GPT-4 if available, otherwise GPT-3.5-turbo
            if 'gpt-4' in openai_models:
                return 'gpt-4'
            elif 'gpt-4-turbo' in openai_models:
                return 'gpt-4-turbo'
            else:
                return openai_models[0]
        return None
    
    def quick_test_openai(self, prompt: str, system_message: str = None) -> TestResult:
        """Quick test using the default OpenAI model."""
        default_model = self.get_default_openai_model()
        if not default_model:
            raise ValueError("No OpenAI models available")
        
        print(f"🚀 Quick test using {default_model}...")
        return self.test_single_model(default_model, prompt, system_message)

def main():
    """Main function to demonstrate the ChatModelTester."""
    print("🚀 Chat Model Tester Component - OpenAI Focus")
    print("=" * 50)
    
    # Initialize tester
    tester = ChatModelTester()
    
    # Show available models
    print(f"\n📋 Available Models:")
    model_info = tester.get_model_info()
    
    # Show OpenAI models first
    openai_models = [(name, info) for name, info in model_info.items() if 'gpt' in name]
    other_models = [(name, info) for name, info in model_info.items() if 'gpt' not in name]
    
    if openai_models:
        print("  🎯 OpenAI Models (Primary):")
        for name, info in openai_models:
            print(f"    • {name} ({info['provider']})")
    
    if other_models:
        print("  🔧 Other Models:")
        for name, info in other_models:
            print(f"    • {name} ({info['provider']})")
    
    # Quick OpenAI test
    if openai_models:
        print(f"\n🧪 Quick OpenAI Test:")
        try:
            quick_result = tester.quick_test_openai(
                "Explain quantum computing in simple terms in 2 sentences."
            )
            if quick_result:
                print(f"✅ Response: {quick_result.response[:150]}...")
                print(f"⏱️  Time: {quick_result.response_time:.2f}s")
        except Exception as e:
            print(f"❌ Quick test failed: {e}")
    
    # Define test cases (OpenAI focused)
    test_cases = [
        {
            "name": "Creative Writing",
            "system": "You are a creative writing expert. Write in a vivid, engaging style.",
            "prompt": "Write a short story about a time traveler who discovers they can only travel to the past, never to the future.",
            "models": ["gpt-4", "gpt-4-turbo", "gpt-3.5-turbo"]
        },
        {
            "name": "Code Generation",
            "system": "You are a Python programming expert. Write clean, well-documented code.",
            "prompt": "Write a Python function that implements a binary search algorithm with proper error handling.",
            "models": ["gpt-4", "gpt-4-turbo", "gpt-3.5-turbo"]
        },
        {
            "name": "Problem Solving",
            "system": "You are a logical problem solver. Think step by step and explain your reasoning.",
            "prompt": "If a train leaves station A at 2 PM traveling at 60 mph, and another train leaves station B at 3 PM traveling at 80 mph towards station A, and the stations are 300 miles apart, when will they meet?",
            "models": ["gpt-4", "gpt-4-turbo", "gpt-3.5-turbo"]
        }
    ]
    
    # Run test suite
    results = tester.run_test_suite(test_cases)
    
    # Save results
    if results:
        tester.save_results()
    
    print("\n🎉 Chat Model Tester demonstration complete!")
    print("\n💡 OpenAI-Focused Usage Tips:")
    print("  - Use quick_test_openai() for fast OpenAI testing")
    print("  - Use test_single_model() for specific model testing")
    print("  - Use benchmark_models() for OpenAI model comparison")
    print("  - Use run_test_suite() for comprehensive OpenAI testing")
    print("  - Results are automatically saved to JSON files")
    print(f"\n🎯 Default OpenAI model: {tester.get_default_openai_model() or 'None available'}")

if __name__ == "__main__":
    main()
