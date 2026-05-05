#!/usr/bin/env python3
"""
LangChain Basics Tutorial - Part 2: Model Interfaces
====================================================

This tutorial covers:
- Working with different LLM providers (OpenAI, Google)
- Model interface abstractions
- Switching between providers seamlessly
- Provider-specific configurations
- Cost optimization and performance monitoring
- Advanced fallback strategies
"""

import os
import time
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

@dataclass
class ModelConfig:
    """Configuration for different models."""
    name: str
    provider: str
    cost_per_1k_tokens: float
    max_tokens: int
    context_length: int
    speed_rating: int  # 1-5 scale

# Model configurations with cost and performance data
MODEL_CONFIGS = {
    "gpt-3.5-turbo": ModelConfig("gpt-3.5-turbo", "OpenAI", 0.002, 4096, 16385, 4),
    "gpt-4": ModelConfig("gpt-4", "OpenAI", 0.03, 8192, 8192, 3),
    "gpt-4-turbo": ModelConfig("gpt-4-turbo", "OpenAI", 0.01, 4096, 128000, 4),
    "gemini-1.5-flash": ModelConfig("gemini-1.5-flash", "Google", 0.0005, 8192, 32768, 4),
    "gemini-1.5-pro": ModelConfig("gemini-1.5-pro", "Google", 0.0005, 8192, 32768, 4),
    "gemini-2.0-flash": ModelConfig("gemini-2.0-flash", "Google", 0.0005, 8192, 32768, 4),
    "gemini-2.0-pro": ModelConfig("gemini-2.0-pro", "Google", 0.0005, 8192, 32768, 4),
    "gemini-2.5-flash": ModelConfig("gemini-2.5-flash", "Google", 0.0005, 8192, 32768, 5),
}

class CostTracker:
    """Track API costs and usage."""
    
    def __init__(self):
        self.total_cost = 0.0
        self.usage_by_provider = {}
        self.usage_by_model = {}
    
    def add_usage(self, provider: str, model: str, input_tokens: int, output_tokens: int):
        """Add usage and calculate cost."""
        if model in MODEL_CONFIGS:
            config = MODEL_CONFIGS[model]
            input_cost = (input_tokens / 1000) * config.cost_per_1k_tokens
            output_cost = (output_tokens / 1000) * config.cost_per_1k_tokens
            total_cost = input_cost + output_cost
            
            self.total_cost += total_cost
            
            # Track by provider
            if provider not in self.usage_by_provider:
                self.usage_by_provider[provider] = {"cost": 0, "tokens": 0}
            self.usage_by_provider[provider]["cost"] += total_cost
            self.usage_by_provider[provider]["tokens"] += input_tokens + output_tokens
            
            # Track by model
            if model not in self.usage_by_model:
                self.usage_by_model[model] = {"cost": 0, "tokens": 0}
            self.usage_by_model[model]["cost"] += total_cost
            self.usage_by_model[model]["tokens"] += input_tokens + output_tokens
    
    def get_report(self) -> str:
        """Generate cost usage report."""
        report = f"\n💰 Cost Report\n{'='*30}\n"
        report += f"Total Cost: ${self.total_cost:.4f}\n\n"
        
        report += "By Provider:\n"
        for provider, data in self.usage_by_provider.items():
            report += f"  {provider}: ${data['cost']:.4f} ({data['tokens']} tokens)\n"
        
        report += "\nBy Model:\n"
        for model, data in self.usage_by_model.items():
            report += f"  {model}: ${data['cost']:.4f} ({data['tokens']} tokens)\n"
        
        return report

class SmartLLMSelector:
    """Intelligent LLM selection based on task requirements and cost constraints."""
    
    def __init__(self, cost_tracker: CostTracker):
        self.cost_tracker = cost_tracker
        self.performance_history = {}
    
    def select_model(self, task_type: str, complexity: str, budget_constraint: float = None) -> str:
        """Select the best model for a given task."""
        
        # Task-specific model recommendations
        task_recommendations = {
            "simple_qa": ["gemini-2.5-flash", "gpt-3.5-turbo", "gemini-1.5-flash"],
            "code_generation": ["gpt-4", "gemini-2.5-flash", "gpt-3.5-turbo"],
            "analysis": ["gpt-4", "gemini-2.5-flash", "gpt-4-turbo"],
            "creative": ["gpt-4", "gemini-2.5-flash", "gemini-1.5-pro"],
            "multimodal": ["gemini-2.5-flash", "gpt-4-turbo", "gemini-1.5-pro"]
        }
        
        # Complexity adjustments
        if complexity == "high":
            # Prefer more capable models for complex tasks
            recommended = task_recommendations.get(task_type, ["gpt-4", "gpt-4-turbo"])
        else:
            # Prefer cost-effective models for simple tasks
            recommended = task_recommendations.get(task_type, ["gemini-1.5-pro", "gpt-3.5-turbo"])
        
        # Filter by budget constraint if provided
        if budget_constraint:
            affordable_models = [
                model for model in recommended 
                if MODEL_CONFIGS[model].cost_per_1k_tokens * 10 <= budget_constraint  # Assume 10k tokens
            ]
            if affordable_models:
                recommended = affordable_models
        
        # Return the first available model
        for model in recommended:
            if self._is_model_available(model):
                return model
        
        # Fallback to cheapest available
        return self._get_cheapest_available()
    
    def _is_model_available(self, model: str) -> bool:
        """Check if a model is available based on API keys."""
        config = MODEL_CONFIGS.get(model)
        if not config:
            return False
        
        provider = config.provider
        if provider == "OpenAI" and os.getenv('OPENAI_API_KEY'):
            return True
        elif provider == "Google" and os.getenv('GOOGLE_API_KEY'):
            return True
        
        return False
    
    def _get_cheapest_available(self) -> str:
        """Get the cheapest available model."""
        available_models = [
            model for model in MODEL_CONFIGS.keys() 
            if self._is_model_available(model)
        ]
        
        if not available_models:
            return "gpt-3.5-turbo"  # Default fallback
        
        return min(available_models, key=lambda m: MODEL_CONFIGS[m].cost_per_1k_tokens)

class PerformanceMonitor:
    """Monitor LLM performance metrics."""
    
    def __init__(self):
        self.response_times = {}
        self.success_rates = {}
        self.error_counts = {}
    
    def record_response_time(self, model: str, response_time: float):
        """Record response time for a model."""
        if model not in self.response_times:
            self.response_times[model] = []
        self.response_times[model].append(response_time)
    
    def record_success(self, model: str, success: bool):
        """Record success/failure for a model."""
        if model not in self.success_rates:
            self.success_rates[model] = {"success": 0, "total": 0}
        
        self.success_rates[model]["total"] += 1
        if success:
            self.success_rates[model]["success"] += 1
    
    def get_performance_report(self) -> str:
        """Generate performance report."""
        report = f"\n📊 Performance Report\n{'='*30}\n"
        
        for model in self.response_times.keys():
            if model in self.response_times and self.response_times[model]:
                avg_time = sum(self.response_times[model]) / len(self.response_times[model])
                report += f"{model}:\n"
                report += f"  Avg Response Time: {avg_time:.2f}s\n"
                
                if model in self.success_rates:
                    success_rate = (self.success_rates[model]["success"] / 
                                  self.success_rates[model]["total"]) * 100
                    report += f"  Success Rate: {success_rate:.1f}%\n"
                report += "\n"
        
        return report

def setup_environment():
    """Load environment variables and check API keys."""
    print("🔧 Setting up environment...")
    load_dotenv()
    
    # Check for available API keys
    available_providers = []
    
    if os.getenv('OPENAI_API_KEY'):
        available_providers.append('OpenAI')
    if os.getenv('GOOGLE_API_KEY'):
        available_providers.append('Google')
    
    if not available_providers:
        print("❌ No API keys found. Please set at least one in your .env file")
        return False, None, None, None
    
    print(f"✅ Available providers: {', '.join(available_providers)}")
    
    # Initialize tracking and monitoring
    cost_tracker = CostTracker()
    performance_monitor = PerformanceMonitor()
    model_selector = SmartLLMSelector(cost_tracker)
    
    return True, cost_tracker, performance_monitor, model_selector

def create_llm_instance(model: str, **kwargs):
    """Create an LLM instance for the specified model."""
    config = MODEL_CONFIGS.get(model)
    if not config:
        raise ValueError(f"Unknown model: {model}")
    
    provider = config.provider
    
    if provider == "OpenAI":
        return ChatOpenAI(model=model, **kwargs)
    elif provider == "Google":
        return ChatGoogleGenerativeAI(model=model, **kwargs)
    else:
        raise ValueError(f"Unsupported provider: {provider}")

def smart_model_switching_example(cost_tracker: CostTracker, 
                                performance_monitor: PerformanceMonitor,
                                model_selector: SmartLLMSelector):
    """Demonstrate intelligent model switching."""
    print("\n🧠 Smart Model Switching")
    print("=" * 40)
    
    # Define different task types
    tasks = [
        ("simple_qa", "low", "What is 2+2?"),
        ("code_generation", "medium", "Write a Python function to calculate factorial"),
        ("analysis", "high", "Analyze the implications of quantum computing on cryptography"),
        ("creative", "medium", "Write a short poem about artificial intelligence")
    ]
    
    for task_type, complexity, prompt in tasks:
        print(f"\n📝 Task: {task_type} (Complexity: {complexity})")
        print(f"Prompt: {prompt}")
        
        # Select the best model for this task
        selected_model = model_selector.select_model(task_type, complexity)
        print(f"Selected Model: {selected_model}")
        
        try:
            # Create LLM instance
            llm = create_llm_instance(selected_model, temperature=0.7, max_tokens=200)
            
            # Measure response time
            start_time = time.time()
            response = llm.invoke([HumanMessage(content=prompt)])
            response_time = time.time() - start_time
            
            # Record metrics
            performance_monitor.record_response_time(selected_model, response_time)
            performance_monitor.record_success(selected_model, True)
            
            # Estimate token usage (simplified)
            estimated_input_tokens = len(prompt.split()) * 1.3
            estimated_output_tokens = len(response.content.split()) * 1.3
            
            # Track costs
            cost_tracker.add_usage(
                MODEL_CONFIGS[selected_model].provider,
                selected_model,
                int(estimated_input_tokens),
                int(estimated_output_tokens)
            )
            
            print(f"Response: {response.content[:100]}...")
            print(f"Response Time: {response_time:.2f}s")
            print(f"Estimated Cost: ${(estimated_input_tokens + estimated_output_tokens) / 1000 * MODEL_CONFIGS[selected_model].cost_per_1k_tokens:.4f}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            performance_monitor.record_success(selected_model, False)

def cost_optimization_example(cost_tracker: CostTracker):
    """Demonstrate cost optimization strategies."""
    print("\n💡 Cost Optimization Strategies")
    print("=" * 40)
    
    # Show cost comparison for different models
    print("Cost per 1K tokens comparison:")
    for model, config in MODEL_CONFIGS.items():
        if config.provider in ["OpenAI", "Google"]:
            print(f"  {model}: ${config.cost_per_1k_tokens:.4f}")
    
    # Demonstrate token optimization
    print("\nToken optimization strategies:")
    print("1. Use smaller models for simple tasks")
    print("2. Set appropriate max_tokens limits")
    print("3. Batch similar requests")
    print("4. Cache responses when possible")
    
    # Show current cost usage
    print(cost_tracker.get_report())

def advanced_fallback_strategy(cost_tracker: CostTracker, 
                             performance_monitor: PerformanceMonitor):
    """Demonstrate advanced fallback strategies."""
    print("\n🔄 Advanced Fallback Strategy")
    print("=" * 40)
    
    def get_response_with_fallback(prompt: str, primary_model: str = "gpt-4"):
        """Get response with intelligent fallback."""
        fallback_sequence = [
            primary_model,
            "gemini-2.5-flash",
            "gpt-3.5-turbo",
            "gemini-1.5-pro"
        ]
        
        for model in fallback_sequence:
            if not MODEL_CONFIGS.get(model):
                continue
                
            try:
                print(f"🔄 Trying {model}...")
                llm = create_llm_instance(model, temperature=0.7, max_tokens=150)
                
                start_time = time.time()
                response = llm.invoke([HumanMessage(content=prompt)])
                response_time = time.time() - start_time
                
                # Record success
                performance_monitor.record_response_time(model, response_time)
                performance_monitor.record_success(model, True)
                
                # Track costs
                estimated_input_tokens = len(prompt.split()) * 1.3
                estimated_output_tokens = len(response.content.split()) * 1.3
                cost_tracker.add_usage(
                    MODEL_CONFIGS[model].provider,
                    model,
                    int(estimated_input_tokens),
                    int(estimated_output_tokens)
                )
                
                print(f"✅ Success with {model} in {response_time:.2f}s")
                return response.content
                
            except Exception as e:
                print(f"❌ {model} failed: {e}")
                performance_monitor.record_success(model, False)
                continue
        
        return "❌ All models failed"
    
    # Test fallback strategy
    prompt = "Explain the concept of machine learning in simple terms."
    print(f"Testing fallback with prompt: {prompt}")
    
    response = get_response_with_fallback(prompt)
    print(f"\nFinal Response: {response}")

def openai_interface():
    """Demonstrate OpenAI interface."""
    print("\n🤖 OpenAI Interface")
    print("=" * 30)
    
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ OpenAI API key not found")
        return
    
    try:
        # Initialize OpenAI models
        gpt_35 = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.7,
            max_tokens=200
        )
        
        gpt_4 = ChatOpenAI(
            model="gpt-4",
            temperature=0.3,
            max_tokens=300
        )
        
        # Test both models
        prompt = "Explain quantum computing in 2 sentences."
        
        print("GPT-3.5-turbo response:")
        response_35 = gpt_35.invoke([HumanMessage(content=prompt)])
        print(f"  {response_35.content}")
        
        print("\nGPT-4 response:")
        response_4 = gpt_4.invoke([HumanMessage(content=prompt)])
        print(f"  {response_4.content}")
        
    except Exception as e:
        print(f"❌ OpenAI error: {e}")

def google_interface():
    """Demonstrate Google AI interface."""
    print("\n🔍 Google AI Interface")
    print("=" * 30)
    
    if not os.getenv('GOOGLE_API_KEY'):
        print("❌ Google API key not found")
        return
    
    try:
        # Initialize Google models
        gemini_pro = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.7,
            max_output_tokens=200
        )
        
        gemini_pro_vision = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.3,
            max_output_tokens=200
        )
        
        # Test Gemini Pro
        prompt = "Explain machine learning in simple terms."
        
        print("Gemini Pro response:")
        response_pro = gemini_pro.invoke([HumanMessage(content=prompt)])
        print(f"  {response_pro.content}")
        
        print("\nNote: Gemini Pro Vision requires image input for full functionality")
        
    except Exception as e:
        print(f"❌ Google AI error: {e}")

def unified_interface():
    """Show how to use a unified interface across providers."""
    print("\n🔄 Unified Interface")
    print("=" * 30)
    
    # Create a function that works with any provider
    def get_llm_response(provider, prompt, **kwargs):
        """Get response from any supported provider."""
        try:
            if provider == "openai" and os.getenv('OPENAI_API_KEY'):
                llm = ChatOpenAI(model="gpt-3.5-turbo", **kwargs)
            elif provider == "google" and os.getenv('GOOGLE_API_KEY'):
                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", **kwargs)
            else:
                return f"❌ Provider {provider} not available"
            
            response = llm.invoke([HumanMessage(content=prompt)])
            return response.content
            
        except Exception as e:
            return f"❌ Error with {provider}: {e}"
    
    # Test unified interface
    prompt = "What is the capital of France?"
    
    providers = ["openai", "google"]
    for provider in providers:
        print(f"\n{provider.title()} response:")
        response = get_llm_response(provider, prompt, temperature=0.1)
        print(f"  {response}")

def provider_comparison():
    """Compare different providers."""
    print("\n📊 Provider Comparison")
    print("=" * 30)
    
    comparison_data = {
        "OpenAI": {
            "models": ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"],
            "strengths": ["Fast", "Reliable", "Good documentation"],
            "use_cases": ["General purpose", "Code generation", "Creative writing"]
        },
        "Google": {
            "models": ["gemini-2.5-flash", "gemini-1.5-pro", "gemini-2.0-flash"],
            "strengths": ["Multimodal", "Cost-effective", "Good integration"],
            "use_cases": ["Image analysis", "Multimodal tasks", "Google ecosystem"]
        }
    }
    
    for provider, info in comparison_data.items():
        print(f"\n{provider}:")
        print(f"  Models: {', '.join(info['models'])}")
        print(f"  Strengths: {', '.join(info['strengths'])}")
        print(f"  Use Cases: {', '.join(info['use_cases'])}")

def best_practices():
    """Show best practices for working with different providers."""
    print("\n💡 Best Practices")
    print("=" * 30)
    
    print("1. **Provider Selection**:")
    print("   - OpenAI: Best for general purpose and code generation")
    print("   - Google: Best for multimodal and cost-sensitive applications")
    
    print("\n2. **Model Selection**:")
    print("   - Use smaller models for simple tasks (cost-effective)")
    print("   - Use larger models for complex reasoning")
    print("   - Consider context length requirements")
    
    print("\n3. **Configuration**:")
    print("   - Set appropriate temperature for task type")
    print("   - Limit max_tokens to control costs")
    print("   - Use streaming for long responses")
    
    print("\n4. **Fallbacks**:")
    print("   - Implement provider fallbacks for reliability")
    print("   - Monitor API quotas and rate limits")
    print("   - Cache responses when appropriate")

def main():
    """Run the enhanced model interfaces tutorial."""
    print("🚀 LangChain Basics Tutorial - Part 2: Enhanced Model Interfaces")
    print("=" * 70)
    
    # Setup environment with tracking
    setup_result = setup_environment()
    if not setup_result[0]:
        return
    
    _, cost_tracker, performance_monitor, model_selector = setup_result
    
    # Run basic examples
    openai_interface()
    google_interface()
    unified_interface()
    
    # Run advanced examples
    smart_model_switching_example(cost_tracker, performance_monitor, model_selector)
    cost_optimization_example(cost_tracker)
    advanced_fallback_strategy(cost_tracker, performance_monitor)
    
    # Show final reports
    provider_comparison()
    best_practices()
    
    # Display tracking results
    print(cost_tracker.get_report())
    print(performance_monitor.get_performance_report())
    
    print("\n✅ Enhanced Tutorial Complete! You now understand:")
    print("- Working with OpenAI and Google Gemini providers")
    print("- Intelligent model selection based on task requirements")
    print("- Cost tracking and optimization strategies")
    print("- Performance monitoring and fallback strategies")
    print("- Advanced provider switching techniques")

if __name__ == "__main__":
    main()
