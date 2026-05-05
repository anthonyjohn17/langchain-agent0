# 🚀 LangGraph & LangSmith Quick Start Guide

## 🎯 What Are These Tools?

### 🧭 LangGraph
- **Purpose**: Graph-based execution for complex LLM workflows
- **Best For**: Multi-agent systems, recursive planning, stateful workflows
- **Key Concept**: Nodes (agents) + Edges (flow) + State (persistence)

### 🧪 LangSmith  
- **Purpose**: Observability and tracing for LLM applications
- **Best For**: Debugging, evaluation, monitoring, team collaboration
- **Key Concept**: Trace → Debug → Evaluate → Optimize

## ⚡ Quick Setup

### 1. Install Dependencies
```bash
pip install langgraph langchain-openai langsmith
```

### 2. Set Environment Variables
```bash
# Add to your .env file
LANGSMITH_API_KEY=your_api_key_here
LANGSMITH_PROJECT=your_project_name
OPENAI_API_KEY=your_openai_key_here
```

### 3. Enable Tracing
```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "your_project_name"
```

## 🧭 LangGraph Examples

### Simple Workflow
```python
from langgraph.graph import StateGraph, END

# Define state
class WorkflowState(TypedDict):
    messages: List[Any]
    current_step: str

# Create graph
workflow = StateGraph(WorkflowState)

# Add nodes
workflow.add_node("start", start_function)
workflow.add_node("process", process_function)
workflow.add_node("end", end_function)

# Define flow
workflow.add_edge("start", "process")
workflow.add_edge("process", "end")
workflow.add_edge("end", END)

# Compile and run
app = workflow.compile()
result = app.invoke({"messages": [], "current_step": "start"})
```

### Multi-Agent System
```python
# Research → Analysis → Synthesis workflow
workflow.add_node("research", research_agent)
workflow.add_node("analysis", analysis_agent) 
workflow.add_node("synthesis", synthesis_agent)

workflow.add_edge("research", "analysis")
workflow.add_edge("analysis", "synthesis")
workflow.add_edge("synthesis", END)
```

## 🧪 LangSmith Examples

### Basic Tracing
```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# Create chain (automatically traced)
prompt = ChatPromptTemplate.from_template("Answer: {question}")
model = ChatOpenAI(model="gpt-3.5-turbo")
chain = prompt | model

# Run with tracing
result = chain.invoke({"question": "What is AI?"})
# Check https://smith.langchain.com for traces
```

### Custom Evaluations
```python
from langsmith import Client

client = Client()

# Create evaluation dataset
dataset = client.create_dataset("my_eval_dataset")

# Add examples
client.create_example(
    inputs={"question": "What is AI?"},
    outputs={"answer": "AI is artificial intelligence"},
    dataset_id=dataset.id
)
```

## 🎯 Common Use Cases

### LangGraph Use Cases
1. **Customer Support**: Triage → Escalation → Resolution
2. **Content Creation**: Research → Outline → Write → Edit → Review
3. **Data Analysis**: Collection → Cleaning → Analysis → Visualization
4. **Multi-Agent Research**: Research → Analysis → Synthesis → Validation
5. **Decision Support**: Criteria → Options → Recommendations

### LangSmith Use Cases
1. **Prompt Engineering**: Iterate and optimize prompts
2. **RAG Testing**: Evaluate retrieval and response quality
3. **Model Comparison**: Compare different approaches
4. **Production Monitoring**: Monitor live applications
5. **Team Collaboration**: Share and iterate on prompts

## 🚀 Integration Best Practices

### Combining Both Tools
```python
# 1. Build LangGraph workflow
workflow = StateGraph(StateType)
# ... add nodes and edges

# 2. Enable LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"

# 3. Compile and run
app = workflow.compile()

# 4. Monitor in LangSmith dashboard
result = app.invoke(initial_state)
```

### Monitoring Strategy
- **Tag agents** with descriptive names
- **Track state transitions** for debugging
- **Evaluate each agent** separately
- **Monitor workflow completion** rates
- **Set up alerts** for failures

## 📊 Key Metrics to Track

### LangGraph Metrics
- Workflow completion rate
- Agent execution time
- State transition success rate
- Error frequency by agent
- Memory usage patterns

### LangSmith Metrics
- Response quality scores
- Token usage and costs
- Latency and throughput
- Error rates and types
- User satisfaction scores

## 🔧 Troubleshooting

### Common LangGraph Issues
- **State not persisting**: Check state structure and return values
- **Workflow stuck**: Verify edge definitions and END conditions
- **Memory issues**: Optimize state size and cleanup

### Common LangSmith Issues
- **No traces showing**: Verify API key and project settings
- **Missing data**: Check environment variables and tracing flags
- **Evaluation failures**: Validate dataset format and evaluators

## 📚 Next Steps

1. **Build your first workflow** with LangGraph
2. **Set up comprehensive tracing** with LangSmith
3. **Create custom evaluations** for your use case
4. **Deploy to production** with monitoring
5. **Optimize based on data** from both tools
6. **Scale with confidence** using observability

## 🌐 Resources

- **LangGraph Docs**: https://langchain-ai.github.io/langgraph/
- **LangSmith Platform**: https://smith.langchain.com
- **LangChain Discord**: https://discord.gg/langchain
- **GitHub Repos**: https://github.com/langchain-ai

---

**Happy Building! 🚀**

*This guide covers the essentials. For comprehensive examples, run the full tutorial: `python 08_langgraph_langsmith.py`*
