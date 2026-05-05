#!/usr/bin/env python3
"""
🚀 LangGraph & LangSmith Tutorial - Advanced LangChain Tools

This tutorial covers two powerful LangChain tools:
1. LangGraph: Graph-based execution for complex workflows
2. LangSmith: Observability and tracing for LLM applications

Prerequisites: Complete tutorials 01-07 first
"""

import os
import asyncio
from typing import Dict, List, Any, Optional, TypedDict
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# 🧭 LANGGRAPH TUTORIAL
# ============================================================================

def langgraph_introduction():
    """
    Introduction to LangGraph - Graph-based execution for complex workflows
    """
    print("🧭 LANGGRAPH INTRODUCTION")
    print("=" * 50)
    print("""
LangGraph is LangChain's solution for building complex, stateful workflows with LLMs.
It enables you to create directed acyclic graphs (DAGs) and finite state machines (FSMs)
that can handle multi-step decision processes, retries, and long-term memory.

Key Benefits:
✅ Complex workflow orchestration
✅ State management and persistence
✅ Multi-agent coordination
✅ Retry mechanisms and error handling
✅ Long-term memory across workflow steps
✅ Visual debugging and monitoring

Use Cases:
• Multi-agent systems
• Recursive planning and reasoning
• Complex decision trees
• Workflow automation with LLMs
• Stateful conversation systems
""")

def langgraph_basic_concepts():
    """
    Core concepts in LangGraph
    """
    print("\n🔧 LANGGRAPH CORE CONCEPTS")
    print("=" * 50)
    print("""
1. Nodes: Individual processing units (LLM calls, tool executions, etc.)
2. Edges: Connections between nodes defining workflow flow
3. State: Persistent data that flows through the graph
4. Graph: The complete workflow definition
5. Compiler: Converts graph definition to executable code

Graph Types:
• DAG (Directed Acyclic Graph): Sequential workflows
• FSM (Finite State Machine): State-based workflows
• Cyclic: Looping workflows with conditions
""")

def langgraph_simple_example():
    """
    Simple LangGraph example - Basic workflow
    """
    print("\n📝 LANGGRAPH SIMPLE EXAMPLE")
    print("=" * 50)
    
    try:
        from langgraph.graph import StateGraph, END
        from langchain_core.messages import HumanMessage, AIMessage
        from langchain_openai import ChatOpenAI
        
        # Define the state structure
        class AgentState(TypedDict):
            messages: List[Any]
            current_step: str
        
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Define nodes
        def analyze_input(state: AgentState) -> AgentState:
            """Analyze user input and determine next action"""
            messages = state["messages"]
            last_message = messages[-1].content if messages else ""
            
            # Simple logic - in real apps, use LLM for analysis
            if "help" in last_message.lower():
                next_step = "provide_help"
            elif "calculate" in last_message.lower():
                next_step = "perform_calculation"
            else:
                next_step = "general_response"
            
            return {
                "messages": messages,
                "current_step": next_step
            }
        
        def provide_help(state: AgentState) -> AgentState:
            """Provide help information"""
            messages = state["messages"]
            help_message = AIMessage(content="I'm here to help! What do you need assistance with?")
            messages.append(help_message)
            
            return {
                "messages": messages,
                "current_step": "help_provided"
            }
        
        def perform_calculation(state: AgentState) -> AgentState:
            """Perform a calculation"""
            messages = state["messages"]
            calc_message = AIMessage(content="I can help with calculations. What would you like me to compute?")
            messages.append(calc_message)
            
            return {
                "messages": messages,
                "current_step": "calculation_ready"
            }
        
        def general_response(state: AgentState) -> AgentState:
            """Provide general response"""
            messages = state["messages"]
            response = AIMessage(content="Hello! I'm your AI assistant. How can I help you today?")
            messages.append(response)
            
            return {
                "messages": messages,
                "current_step": "responded"
            }
        
        # Add nodes to graph
        workflow.add_node("analyze", analyze_input)
        workflow.add_node("help", provide_help)
        workflow.add_node("calculate", perform_calculation)
        workflow.add_node("general", general_response)
        
        # Define edges
        workflow.add_edge("analyze", "help")
        workflow.add_edge("analyze", "calculate")
        workflow.add_edge("analyze", "general")
        
        # Set entry point
        workflow.set_entry_point("analyze")
        
        # Compile the graph
        app = workflow.compile()
        
        print("✅ Simple LangGraph workflow created successfully!")
        print("This workflow can:")
        print("• Analyze user input")
        print("• Route to appropriate handler")
        print("• Maintain state across steps")
        
        return app
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Install required packages: pip install langgraph langchain-openai")
        return None

def langgraph_advanced_example():
    """
    Advanced LangGraph example - Multi-agent system
    """
    print("\n🚀 LANGGRAPH ADVANCED EXAMPLE")
    print("=" * 50)
    
    try:
        from langgraph.graph import StateGraph, END
        from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
        from langchain_openai import ChatOpenAI
        
        # Define complex state structure
        class MultiAgentState(TypedDict):
            messages: List[Any]
            research_data: Dict[str, Any]
            analysis_results: Dict[str, Any]
            current_agent: str
            task_status: str
        
        # Create the graph
        workflow = StateGraph(MultiAgentState)
        
        # Define agent nodes
        def research_agent(state: MultiAgentState) -> MultiAgentState:
            """Research agent gathers information"""
            messages = state["messages"]
            research_data = state.get("research_data", {})
            
            # Simulate research process
            research_data["sources"] = ["source1", "source2", "source3"]
            research_data["key_findings"] = ["finding1", "finding2"]
            
            messages.append(SystemMessage(content="Research completed. Moving to analysis."))
            
            return {
                "messages": messages,
                "research_data": research_data,
                "analysis_results": state.get("analysis_results", {}),
                "current_agent": "research",
                "task_status": "research_complete"
            }
        
        def analysis_agent(state: MultiAgentState) -> MultiAgentState:
            """Analysis agent processes research data"""
            research_data = state["research_data"]
            analysis_results = state.get("analysis_results", {})
            
            # Simulate analysis
            analysis_results["insights"] = ["insight1", "insight2"]
            analysis_results["recommendations"] = ["rec1", "rec2"]
            
            return {
                "messages": state["messages"],
                "research_data": research_data,
                "analysis_results": analysis_results,
                "current_agent": "analysis",
                "task_status": "analysis_complete"
            }
        
        def synthesis_agent(state: MultiAgentState) -> MultiAgentState:
            """Synthesis agent combines all results"""
            research_data = state["research_data"]
            analysis_results = state["analysis_results"]
            messages = state["messages"]
            
            # Create final synthesis
            synthesis = f"""
            Research Summary:
            - Sources: {len(research_data['sources'])} sources analyzed
            - Key Findings: {', '.join(research_data['key_findings'])}
            - Insights: {', '.join(analysis_results['insights'])}
            - Recommendations: {', '.join(analysis_results['recommendations'])}
            """
            
            messages.append(AIMessage(content=synthesis))
            
            return {
                "messages": messages,
                "research_data": research_data,
                "analysis_results": analysis_results,
                "current_agent": "synthesis",
                "task_status": "complete"
            }
        
        # Add nodes
        workflow.add_node("research", research_agent)
        workflow.add_node("analysis", analysis_agent)
        workflow.add_node("synthesis", synthesis_agent)
        
        # Define sequential flow
        workflow.add_edge("research", "analysis")
        workflow.add_edge("analysis", "synthesis")
        workflow.add_edge("synthesis", END)
        
        # Set entry point
        workflow.set_entry_point("research")
        
        # Compile
        app = workflow.compile()
        
        print("✅ Advanced multi-agent LangGraph workflow created!")
        print("This workflow demonstrates:")
        print("• Multi-agent coordination")
        print("• State persistence across agents")
        print("• Sequential workflow execution")
        print("• Complex state management")
        
        return app
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Install required packages: pip install langgraph langchain-openai")
        return None

def langgraph_use_cases():
    """
    Practical use cases for LangGraph
    """
    print("\n🎯 LANGGRAPH USE CASES")
    print("=" * 50)
    
    use_cases = [
        {
            "name": "Customer Support Workflow",
            "description": "Multi-step support ticket resolution with escalation paths",
            "agents": ["triage", "escalation", "resolution", "followup"],
            "benefits": ["Automated routing", "State tracking", "Escalation management"]
        },
        {
            "name": "Content Creation Pipeline",
            "description": "Multi-stage content generation from research to publication",
            "agents": ["research", "outline", "writing", "editing", "review"],
            "benefits": ["Quality control", "Iterative improvement", "Workflow automation"]
        },
        {
            "name": "Data Analysis Workflow",
            "description": "Automated data processing and insight generation",
            "agents": ["data_collection", "cleaning", "analysis", "visualization", "reporting"],
            "benefits": ["Data quality", "Reproducible results", "Automated insights"]
        },
        {
            "name": "Multi-Agent Research",
            "description": "Coordinated research across multiple specialized agents",
            "agents": ["researcher", "analyst", "synthesizer", "validator"],
            "benefits": ["Specialized expertise", "Coordinated effort", "Quality assurance"]
        },
        {
            "name": "Decision Support System",
            "description": "Complex decision trees with multiple evaluation criteria",
            "agents": ["criteria_evaluator", "option_analyzer", "recommendation_engine"],
            "benefits": ["Structured decisions", "Transparent reasoning", "Consistent evaluation"]
        }
    ]
    
    for i, use_case in enumerate(use_cases, 1):
        print(f"\n{i}. {use_case['name']}")
        print(f"   Description: {use_case['description']}")
        print(f"   Agents: {', '.join(use_case['agents'])}")
        print(f"   Benefits: {', '.join(use_case['benefits'])}")

# ============================================================================
# 🧪 LANGSMITH TUTORIAL
# ============================================================================

def langsmith_introduction():
    """
    Introduction to LangSmith - Observability and tracing
    """
    print("\n\n🧪 LANGSMITH INTRODUCTION")
    print("=" * 50)
    print("""
LangSmith is LangChain's observability platform that provides comprehensive tracing,
debugging, and evaluation capabilities for LLM applications.

Key Features:
✅ Trace LLM calls and tool executions
✅ Debug prompt performance and outputs
✅ Evaluate model responses and chains
✅ Monitor application performance
✅ Compare different approaches
✅ Collaborative prompt development

Benefits:
• Faster debugging and iteration
• Better prompt engineering
• Performance optimization
• Quality assurance
• Team collaboration
""")

def langsmith_setup():
    """
    Setting up LangSmith
    """
    print("\n🔧 LANGSMITH SETUP")
    print("=" * 50)
    
    # Check for API key
    langsmith_api_key = os.getenv("LANGSMITH_API_KEY")
    langsmith_project = os.getenv("LANGSMITH_PROJECT", "default")
    
    if langsmith_api_key:
        print(f"✅ LangSmith API key found")
        print(f"✅ Project: {langsmith_project}")
    else:
        print("❌ LANGSMITH_API_KEY not found in environment")
        print("To set up LangSmith:")
        print("1. Sign up at https://smith.langchain.com")
        print("2. Get your API key")
        print("3. Add to .env: LANGSMITH_API_KEY=your_key_here")
        print("4. Optionally set LANGSMITH_PROJECT=your_project_name")
    
    print("\nEnvironment Variables:")
    print("LANGSMITH_API_KEY - Your LangSmith API key")
    print("LANGSMITH_PROJECT - Project name (defaults to 'default')")
    print("LANGSMITH_ENDPOINT - API endpoint (optional, defaults to production)")

def langsmith_basic_tracing():
    """
    Basic LangSmith tracing example
    """
    print("\n📝 LANGSMITH BASIC TRACING")
    print("=" * 50)
    
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        
        # Set up LangSmith tracing
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "default")
        
        # Create a simple chain
        prompt = ChatPromptTemplate.from_template(
            "You are a helpful assistant. Answer this question: {question}"
        )
        
        model = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.7
        )
        
        chain = prompt | model | StrOutputParser()
        
        # Run with tracing
        print("Running chain with LangSmith tracing...")
        result = chain.invoke({"question": "What is the capital of France?"})
        
        print(f"✅ Result: {result}")
        print("✅ Check your LangSmith dashboard to see the trace!")
        print("   Each step (prompt, LLM call, output parsing) is recorded")
        
        return chain
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Install required packages: pip install langchain-openai")
        return None

def langsmith_advanced_tracing():
    """
    Advanced LangSmith tracing with custom tags and metadata
    """
    print("\n🚀 LANGSMITH ADVANCED TRACING")
    print("=" * 50)
    
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.runnables import RunnablePassthrough
        
        # Set up tracing
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "default")
        
        # Create a more complex chain with multiple steps
        def analyze_question(inputs):
            """Analyze the question and determine approach"""
            question = inputs["question"]
            return {
                "question": question,
                "approach": "detailed" if len(question) > 20 else "concise"
            }
        
        def create_prompt(inputs):
            """Create appropriate prompt based on approach"""
            approach = inputs["approach"]
            if approach == "detailed":
                return f"Provide a comprehensive answer to: {inputs['question']}"
            else:
                return f"Give a brief answer to: {inputs['question']}"
        
        # Build the chain
        chain = (
            RunnablePassthrough.assign(
                analysis=analyze_question
            )
            .assign(
                prompt_text=create_prompt
            )
            | ChatPromptTemplate.from_template("{prompt_text}")
            | ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
            | StrOutputParser()
        )
        
        # Run with tracing
        print("Running advanced chain with LangSmith tracing...")
        result = chain.invoke({
            "question": "Explain quantum computing in detail"
        })
        
        print(f"✅ Result: {result[:100]}...")
        print("✅ Advanced tracing shows:")
        print("   • Question analysis step")
        print("   • Dynamic prompt creation")
        print("   • LLM execution")
        print("   • Output parsing")
        print("   • Custom metadata and tags")
        
        return chain
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Install required packages: pip install langchain-openai")
        return None

def langsmith_evaluation():
    """
    LangSmith evaluation capabilities
    """
    print("\n🧪 LANGSMITH EVALUATION")
    print("=" * 50)
    
    print("""
LangSmith provides powerful evaluation capabilities:

1. Automatic Evaluation:
   • Factual accuracy
   • Relevance to input
   • Output format compliance
   • Response length appropriateness

2. Custom Evaluators:
   • Domain-specific criteria
   • Business logic validation
   • Quality scoring
   • A/B testing

3. Evaluation Metrics:
   • Precision and recall
   • F1 scores
   • Custom scoring functions
   • Comparative analysis

4. Evaluation Workflows:
   • Batch evaluation
   • Continuous monitoring
   • Performance tracking
   • Alert systems
""")

def langsmith_use_cases():
    """
    Practical use cases for LangSmith
    """
    print("\n🎯 LANGSMITH USE CASES")
    print("=" * 50)
    
    use_cases = [
        {
            "name": "Prompt Engineering",
            "description": "Iterate and optimize prompts with detailed feedback",
            "benefits": ["Faster iteration", "Better performance", "Data-driven decisions"]
        },
        {
            "name": "RAG System Testing",
            "description": "Evaluate retrieval accuracy and response quality",
            "benefits": ["Quality assurance", "Performance monitoring", "Continuous improvement"]
        },
        {
            "name": "Model Comparison",
            "description": "Compare different models and approaches",
            "benefits": ["Cost optimization", "Performance analysis", "Model selection"]
        },
        {
            "name": "Production Monitoring",
            "description": "Monitor live applications for issues and performance",
            "benefits": ["Proactive detection", "Performance tracking", "Quality maintenance"]
        },
        {
            "name": "Team Collaboration",
            "description": "Share and collaborate on prompt development",
            "benefits": ["Knowledge sharing", "Consistent quality", "Faster development"]
        }
    ]
    
    for i, use_case in enumerate(use_cases, 1):
        print(f"\n{i}. {use_case['name']}")
        print(f"   Description: {use_case['description']}")
        print(f"   Benefits: {', '.join(use_case['benefits'])}")

# ============================================================================
# 🚀 INTEGRATION EXAMPLES
# ============================================================================

def langgraph_langsmith_integration():
    """
    Combining LangGraph and LangSmith for powerful workflows
    """
    print("\n\n🚀 LANGGRAPH + LANGSMITH INTEGRATION")
    print("=" * 50)
    
    print("""
Combining both tools creates powerful, observable workflows:

Benefits:
✅ Complex workflow orchestration with full visibility
✅ Real-time monitoring of multi-agent systems
✅ Performance optimization across entire workflows
✅ Debugging complex state transitions
✅ Quality assurance for entire processes

Example Workflow:
1. Research Agent → LangSmith traces research quality
2. Analysis Agent → LangSmith evaluates analysis depth
3. Synthesis Agent → LangSmith measures output quality
4. Overall Workflow → LangSmith tracks end-to-end performance

Best Practices:
• Use LangSmith tags to identify different agents
• Track state transitions in LangGraph
• Evaluate each agent's performance separately
• Monitor workflow completion rates
• Set up alerts for workflow failures
""")

def practical_examples():
    """
    Real-world practical examples
    """
    print("\n💼 PRACTICAL EXAMPLES")
    print("=" * 50)
    
    examples = [
        {
            "domain": "E-commerce",
            "workflow": "Product Recommendation System",
            "agents": ["user_analyzer", "product_matcher", "recommendation_engine"],
            "monitoring": "Conversion rates, recommendation accuracy, user satisfaction"
        },
        {
            "domain": "Healthcare",
            "workflow": "Patient Triage System",
            "agents": ["symptom_analyzer", "risk_assessor", "triage_router"],
            "monitoring": "Accuracy, response time, patient outcomes"
        },
        {
            "domain": "Finance",
            "workflow": "Credit Risk Assessment",
            "agents": ["data_collector", "risk_analyzer", "decision_engine"],
            "monitoring": "Risk prediction accuracy, processing time, compliance"
        },
        {
            "domain": "Education",
            "workflow": "Personalized Learning Path",
            "agents": ["student_analyzer", "curriculum_matcher", "progress_tracker"],
            "monitoring": "Learning outcomes, engagement, completion rates"
        }
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"\n{i}. {example['domain']}: {example['workflow']}")
        print(f"   Agents: {', '.join(example['agents'])}")
        print(f"   Monitoring: {example['monitoring']}")

# ============================================================================
# 🎯 GETTING STARTED CHECKLIST
# ============================================================================

def getting_started_checklist():
    """
    Step-by-step getting started checklist
    """
    print("\n\n🎯 GETTING STARTED CHECKLIST")
    print("=" * 50)
    
    print("""
📋 LANGGRAPH SETUP:
□ Install: pip install langgraph
□ Understand core concepts (nodes, edges, state)
□ Start with simple DAG workflows
□ Practice state management
□ Build multi-agent systems
□ Implement error handling and retries

📋 LANGSMITH SETUP:
□ Sign up at https://smith.langchain.com
□ Get API key and set environment variables
□ Install: pip install langsmith
□ Enable tracing in your chains
□ Explore the dashboard
□ Set up custom evaluations

📋 INTEGRATION:
□ Combine both tools in simple workflows
□ Add comprehensive tracing
□ Implement monitoring and alerts
□ Build production-ready systems
□ Optimize performance based on data
□ Scale with confidence

📋 NEXT STEPS:
□ Build your first LangGraph workflow
□ Set up LangSmith monitoring
□ Create custom evaluations
□ Deploy to production
□ Monitor and iterate
□ Share with your team
""")

# ============================================================================
# 🚀 MAIN EXECUTION
# ============================================================================

async def main():
    """
    Main tutorial execution
    """
    print("🚀 LANGGRAPH & LANGSMITH TUTORIAL")
    print("=" * 60)
    print("Advanced LangChain tools for production applications\n")
    
    # LangGraph section
    langgraph_introduction()
    langgraph_basic_concepts()
    
    print("\n" + "="*60)
    print("🔧 INSTALLING REQUIRED PACKAGES")
    print("="*60)
    
    # Check and install required packages
    required_packages = [
        "langgraph",
        "langchain-openai", 
        "langsmith"
    ]
    
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✅ {package} already installed")
        except ImportError:
            print(f"❌ {package} not installed")
            print(f"   Install with: pip install {package}")
    
    print("\n" + "="*60)
    print("📝 RUNNING EXAMPLES")
    print("="*60)
    
    # Run examples
    simple_graph = langgraph_simple_example()
    advanced_graph = langgraph_advanced_example()
    
    print("\n" + "="*60)
    print("🧪 LANGSMITH SECTION")
    print("="*60)
    
    langsmith_introduction()
    langsmith_setup()
    
    basic_chain = langsmith_basic_tracing()
    advanced_chain = langsmith_advanced_tracing()
    
    langsmith_evaluation()
    
    print("\n" + "="*60)
    print("🚀 INTEGRATION & PRACTICAL EXAMPLES")
    print("="*60)
    
    langgraph_langsmith_integration()
    langgraph_use_cases()
    langsmith_use_cases()
    practical_examples()
    
    print("\n" + "="*60)
    print("🎯 GETTING STARTED")
    print("="*60)
    
    getting_started_checklist()
    
    print("\n" + "="*60)
    print("🎉 TUTORIAL COMPLETE!")
    print("="*60)
    print("""
You now have a comprehensive understanding of:
✅ LangGraph for complex workflow orchestration
✅ LangSmith for observability and evaluation
✅ How to combine both tools effectively
✅ Real-world use cases and examples
✅ Step-by-step getting started guide

Next steps:
1. Set up your environment
2. Build your first LangGraph workflow
3. Enable LangSmith tracing
4. Create custom evaluations
5. Deploy to production

Happy building! 🚀
""")

if __name__ == "__main__":
    # Run the tutorial
    asyncio.run(main())
