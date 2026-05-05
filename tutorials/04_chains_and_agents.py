#!/usr/bin/env python3
"""
LangChain Basics Tutorial - Part 4: Chains and Agents
======================================================

This tutorial covers:
- Building simple chains
- Complex chain compositions
- Creating custom agents
- Tool usage and integration
- Chain and agent best practices
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.tools import Tool
from langchain.chains import SimpleSequentialChain, SequentialChain
from langchain.chains.router import MultiRouteChain
from langchain.chains.router.llm_router import LLMRouterChain
from langchain.chains.router.multi_prompt_prompt import MULTI_PROMPT_ROUTER_TEMPLATE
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

def simple_chains():
    """Demonstrate simple chains."""
    print("\n🔗 Simple Chains")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Create a simple chain
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant."),
            ("human", "Tell me a joke about {topic}")
        ])
        
        chain = prompt | llm | StrOutputParser()
        
        topics = ["programming", "science", "food"]
        for topic in topics:
            result = chain.invoke({"topic": topic})
            print(f"Topic: {topic}")
            print(f"Joke: {result}\n")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def sequential_chains():
    """Demonstrate sequential chains."""
    print("\n⛓️ Sequential Chains")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Chain 1: Generate a story
        story_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a creative storyteller."),
            ("human", "Write a short story about {topic} in exactly 100 words.")
        ])
        story_chain = story_prompt | llm | StrOutputParser()
        
        # Chain 2: Analyze the story
        analysis_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a literary critic."),
            ("human", "Analyze this story and provide:\n1. Main theme\n2. Writing style\n3. Emotional impact\n\nStory: {story}")
        ])
        analysis_chain = analysis_prompt | llm | StrOutputParser()
        
        # Create sequential chain manually
        story_result = story_chain.invoke({"topic": "a robot learning to paint"})
        print(f"Generated Story:\n{story_result}\n")
        
        analysis_result = analysis_chain.invoke({"story": story_result})
        print(f"Story Analysis:\n{analysis_result}")
        
        result = analysis_result
        print(f"Final Result:\n{result}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def complex_sequential_chains():
    """Demonstrate complex sequential chains with multiple inputs/outputs."""
    print("\n🔀 Complex Sequential Chains")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Chain 1: Generate character description
        character_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a character designer."),
            ("human", "Create a character description for a {genre} story. Include: name, age, personality, and appearance.")
        ])
        character_chain = character_prompt | llm | StrOutputParser()
        
        # Chain 2: Generate plot
        plot_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a plot writer."),
            ("human", "Write a plot summary for a {genre} story featuring this character: {character}")
        ])
        plot_chain = plot_prompt | llm | StrOutputParser()
        
        # Chain 3: Generate dialogue
        dialogue_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a dialogue writer."),
            ("human", "Write a short dialogue scene for this plot: {plot}\nCharacter: {character}")
        ])
        dialogue_chain = dialogue_prompt | llm | StrOutputParser()
        
        # Create complex sequential chain manually
        print("Generating character...")
        character = character_chain.invoke({"genre": "sci-fi"})
        
        print("Generating plot...")
        plot = plot_chain.invoke({"genre": "sci-fi", "character": character})
        
        print("Generating dialogue...")
        dialogue = dialogue_chain.invoke({"plot": plot, "character": character})
        
        result = {
            "character": character,
            "plot": plot,
            "dialogue": dialogue
        }
        
        print("\nGenerated Story Elements:")
        print(f"Character: {result['character']}")
        print(f"Plot: {result['plot']}")
        print(f"Dialogue: {result['dialogue']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def router_chains():
    """Demonstrate router chains for different types of tasks."""
    print("\n🛣️ Router Chains")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Define different prompt templates for different tasks
        physics_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a physics expert. Explain concepts clearly and provide examples."),
            ("human", "Explain this physics concept: {question}")
        ])
        
        math_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a math tutor. Show step-by-step solutions."),
            ("human", "Solve this math problem: {question}")
        ])
        
        history_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a history professor. Provide historical context and dates."),
            ("human", "Tell me about this historical event: {question}")
        ])
        
        # Create chains
        physics_chain = physics_prompt | llm | StrOutputParser()
        math_chain = math_prompt | llm | StrOutputParser()
        history_chain = history_prompt | llm | StrOutputParser()
        
        # Create router chain
        router_prompt = ChatPromptTemplate.from_template(MULTI_PROMPT_ROUTER_TEMPLATE)
        
        router_chain = LLMRouterChain.from_llm(
            llm,
            {
                "physics": physics_prompt,
                "math": math_prompt,
                "history": history_prompt
            }
        )
        
        # Create multi-route chain
        chain = MultiRouteChain(
            router_chain=router_chain,
            destination_chains={
                "physics": physics_chain,
                "math": math_chain,
                "history": history_chain
            },
            default_chain=physics_chain,
            verbose=True
        )
        
        # Test different types of questions
        questions = [
            "What is quantum entanglement?",
            "Solve: 2x + 5 = 13",
            "What happened during the French Revolution?"
        ]
        
        for question in questions:
            print(f"\nQuestion: {question}")
            # For now, let's use a simple approach to route questions
            if "quantum" in question.lower() or "physics" in question.lower():
                result = physics_chain.invoke({"question": question})
            elif "solve" in question.lower() or "math" in question.lower():
                result = math_chain.invoke({"question": question})
            elif "revolution" in question.lower() or "history" in question.lower():
                result = history_chain.invoke({"question": question})
            else:
                result = physics_chain.invoke({"question": question})
            print(f"Answer: {result}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def simple_agents():
    """Demonstrate simple agents with tools."""
    print("\n🤖 Simple Agents")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Define custom tools
        def get_current_time(*args):
            """Get the current time."""
            from datetime import datetime
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        def calculate(expression):
            """Calculate a mathematical expression."""
            try:
                return str(eval(expression))
            except:
                return "Error: Invalid expression"
        
        def get_weather(city):
            """Get weather information for a city (mock function)."""
            weather_data = {
                "New York": "Sunny, 72°F",
                "London": "Cloudy, 55°F",
                "Tokyo": "Rainy, 68°F"
            }
            return weather_data.get(city, f"Weather data not available for {city}")
        
        # Create tools
        tools = [
            Tool(
                name="get_current_time",
                func=get_current_time,
                description="Get the current date and time"
            ),
            Tool(
                name="calculate",
                func=calculate,
                description="Calculate a mathematical expression"
            ),
            Tool(
                name="get_weather",
                func=get_weather,
                description="Get weather information for a city"
            )
        ]
        
        # Create agent
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant with access to various tools. Use them when needed."),
            ("human", "{input}"),
            ("assistant", "{agent_scratchpad}")
        ])
        
        agent = create_openai_functions_agent(llm, tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
        
        # Test the agent
        questions = [
            "What time is it right now?",
            "What is 15 * 23?",
            "What's the weather like in Tokyo?",
            "Can you help me with a complex math problem: (25 + 17) * 3?"
        ]
        
        for question in questions:
            print(f"\nQuestion: {question}")
            result = agent_executor.invoke({"input": question})
            print(f"Answer: {result['output']}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def custom_agents():
    """Demonstrate custom agent creation."""
    print("\n⚙️ Custom Agents")
    print("=" * 30)
    
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Define a custom agent for creative writing
        class CreativeWritingAgent:
            def __init__(self, llm):
                self.llm = llm
                self.memory = []
            
            def generate_idea(self, genre):
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a creative writing expert."),
                    ("human", "Generate a unique story idea for {genre} genre.")
                ])
                chain = prompt | self.llm | StrOutputParser()
                return chain.invoke({"genre": genre})
            
            def expand_idea(self, idea):
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a creative writing expert."),
                    ("human", "Expand this story idea into a detailed outline: {idea}")
                ])
                chain = prompt | self.llm | StrOutputParser()
                return chain.invoke({"idea": idea})
            
            def write_scene(self, outline, scene_number):
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a creative writing expert."),
                    ("human", "Write scene {scene_number} based on this outline: {outline}")
                ])
                chain = prompt | self.llm | StrOutputParser()
                return chain.invoke({"outline": outline, "scene_number": scene_number})
            
            def run(self, genre):
                print(f"🎭 Creating a {genre} story...")
                
                # Step 1: Generate idea
                idea = self.generate_idea(genre)
                print(f"💡 Story Idea: {idea}")
                
                # Step 2: Expand outline
                outline = self.expand_idea(idea)
                print(f"📝 Outline: {outline}")
                
                # Step 3: Write first scene
                scene = self.write_scene(outline, 1)
                print(f"🎬 Scene 1: {scene}")
                
                return {
                    "idea": idea,
                    "outline": outline,
                    "scene": scene
                }
        
        # Test the custom agent
        agent = CreativeWritingAgent(llm)
        result = agent.run("mystery")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def best_practices():
    """Show best practices for chains and agents."""
    print("\n💡 Best Practices")
    print("=" * 30)
    
    print("1. **Chain Design**:")
    print("   - Keep chains focused and single-purpose")
    print("   - Use appropriate output keys for complex chains")
    print("   - Handle errors gracefully at each step")
    
    print("\n2. **Agent Design**:")
    print("   - Give agents clear, specific tools")
    print("   - Provide detailed tool descriptions")
    print("   - Implement proper error handling")
    print("   - Use appropriate temperature settings")
    
    print("\n3. **Performance**:")
    print("   - Cache intermediate results when possible")
    print("   - Use streaming for long chains")
    print("   - Monitor token usage and costs")
    
    print("\n4. **Debugging**:")
    print("   - Use verbose=True during development")
    print("   - Test individual chain components")
    print("   - Validate inputs and outputs")
    
    print("\n5. **Security**:")
    print("   - Validate all inputs")
    print("   - Limit tool access appropriately")
    print("   - Monitor for prompt injection attempts")

def main():
    """Run the chains and agents tutorial."""
    print("🚀 LangChain Basics Tutorial - Part 4: Chains and Agents")
    print("=" * 60)
    
    # Setup environment
    if not setup_environment():
        return
    
    # Run examples
    simple_chains()
    sequential_chains()
    complex_sequential_chains()
    router_chains()
    simple_agents()
    custom_agents()
    best_practices()
    
    print("\n✅ Tutorial complete! You now understand:")
    print("- Building simple and complex chains")
    print("- Sequential chain composition")
    print("- Router chains for task routing")
    print("- Creating agents with tools")
    print("- Custom agent development")
    print("- Best practices for production use")

if __name__ == "__main__":
    main()
