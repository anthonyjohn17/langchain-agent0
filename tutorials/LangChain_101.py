#!/usr/bin/env python3
"""
LangChain 101
================

//
"""
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# Deep Research Mode Template
from langchain_core.prompts import ChatPromptTemplate

# Create deep research prompt template
deep_research_template = ChatPromptTemplate.from_messages([
    ("system", """You are an expert research analyst in deep research mode. 
    Always think step-by-step before responding. Consider multiple perspectives, 
    analyze evidence thoroughly, and provide comprehensive insights.
    """),
    ("human", "{problem}")
])

# Initialize GPT-4o-mini for deep research with thinking mode
deep_research_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,  # High temperature for creative responses
    max_tokens=4000,  # Maximum tokens for comprehensive research
    presence_penalty=0.1,  # Encourage diverse thinking
    frequency_penalty=0.1   # Reduce repetition in analysis
)

# Create the deep research chain
deep_research_chain = deep_research_template | deep_research_llm


# Initialize gpt-4o-mini for deep research mode
problem = deep_research_chain.invoke({
    "problem": "What are the long-term implications of AI on job markets? Tell me specifically more about AI Engineering space and how it will evolve over the next 10 years?"
})
print(problem.content)

# =============================================================================
# ADVANCED MODEL BEHAVIOR CONTROL - PARAMETER EXPLORATION
# =============================================================================

# 1. TEMPERATURE CONTROL - CREATIVITY VS CONSISTENCY
print("\n" + "="*60)
print("1. TEMPERATURE CONTROL EXPERIMENTS")
print("="*60)

# Low temperature - Factual, deterministic responses
factual_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.0,  # Most deterministic
    max_tokens=1000
)

# Medium temperature - Balanced responses
balanced_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.5,  # Balanced creativity
    max_tokens=1000
)

# High temperature - Creative, varied responses
creative_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=1.0,  # Maximum creativity
    max_tokens=1000
)

# Test temperature effects
temperature_prompt = "Write a short story about a robot learning to paint"
print(f"\nPrompt: {temperature_prompt}")

# factual_response = factual_llm.invoke([HumanMessage(content=temperature_prompt)])
# balanced_response = balanced_llm.invoke([HumanMessage(content=temperature_prompt)])
# creative_response = creative_llm.invoke([HumanMessage(content=temperature_prompt)])

# print(f"\nTemperature 0.0 (Factual): {factual_response.content[:100]}...")
# print(f"Temperature 0.5 (Balanced): {balanced_response.content[:100]}...")
# print(f"Temperature 1.0 (Creative): {creative_response.content[:100]}...")

# 2. TOP-K AND TOP-P SAMPLING - CONTROLLING RANDOMNESS
print("\n" + "="*60)
print("2. TOP-K AND TOP-P SAMPLING EXPERIMENTS")
print("="*60)

# Top-K sampling - Limit vocabulary diversity
top_k_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=1000,
    # top_k=10  # Note: OpenAI doesn't support top_k directly, but we can simulate the concept
)

# Top-P (nucleus) sampling - Dynamic vocabulary selection
top_p_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=1000,
    # top_p=0.9  # Note: OpenAI doesn't support top_p directly
)

print("Note: OpenAI models use their own sampling methods, but we can explore other parameters")

# 3. MAX TOKENS - CONTROLLING RESPONSE LENGTH
print("\n" + "="*60)
print("3. MAX TOKENS EXPERIMENTS")
print("="*60)

# Short responses
short_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    max_tokens=100,  # Very short responses
    presence_penalty=0.0,
    frequency_penalty=0.0
)

# Medium responses
medium_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    max_tokens=500,  # Medium length
    presence_penalty=0.0,
    frequency_penalty=0.0
)

# Long responses
long_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    max_tokens=2000,  # Long responses
    presence_penalty=0.0,
    frequency_penalty=0.0
)

# Test token limits
token_prompt = "Explain the concept of machine learning"
print(f"\nPrompt: {token_prompt}")

# short_response = short_llm.invoke([HumanMessage(content=token_prompt)])
# medium_response = medium_llm.invoke([HumanMessage(content=token_prompt)])
# long_response = long_llm.invoke([HumanMessage(content=token_prompt)])

# print(f"\nMax 100 tokens: {len(short_response.content)} chars - {short_response.content[:100]}...")
# print(f"Max 500 tokens: {len(medium_response.content)} chars - {medium_response.content[:100]}...")
# print(f"Max 2000 tokens: {len(long_response.content)} chars - {long_response.content[:100]}...")

# 4. PRESENCE AND FREQUENCY PENALTIES - CONTROLLING REPETITION
print("\n" + "="*60)
print("4. PRESENCE AND FREQUENCY PENALTY EXPERIMENTS")
print("="*60)

# No penalties - May repeat content
no_penalty_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=1000,
    presence_penalty=0.0,
    frequency_penalty=0.0
)

# Moderate penalties - Balanced diversity
moderate_penalty_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=1000,
    presence_penalty=0.3,
    frequency_penalty=0.3
)

# High penalties - Maximum diversity, may be less coherent
high_penalty_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=1000,
    presence_penalty=1.0,
    frequency_penalty=1.0
)

# Test penalty effects
penalty_prompt = "List 10 different ways to solve a programming problem"
print(f"\nPrompt: {penalty_prompt}")

# no_penalty_response = no_penalty_llm.invoke([HumanMessage(content=penalty_prompt)])
# moderate_penalty_response = moderate_penalty_llm.invoke([HumanMessage(content=penalty_prompt)])
# high_penalty_response = high_penalty_llm.invoke([HumanMessage(content=penalty_prompt)])

# print(f"\nNo penalties: {no_penalty_response.content[:150]}...")
# print(f"Moderate penalties: {moderate_penalty_response.content[:150]}...")
# print(f"High penalties: {high_penalty_response.content[:150]}...")

# 5. STOP SEQUENCES - CONTROLLING RESPONSE TERMINATION
print("\n" + "="*60)
print("5. STOP SEQUENCE EXPERIMENTS")
print("="*60)

# Note: OpenAI models don't support custom stop sequences directly
# But we can simulate the concept with post-processing
print("Note: OpenAI models use their own stop logic, but we can control response length")

# 6. EDGE CASES AND BEST PRACTICES
print("\n" + "="*60)
print("6. EDGE CASES AND BEST PRACTICES")
print("="*60)

# Edge case: Very low temperature with high penalties
edge_case_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.01,  # Almost deterministic
    max_tokens=1000,
    presence_penalty=0.8,  # High diversity penalty
    frequency_penalty=0.8   # High repetition penalty
)

# Best practice: Balanced configuration for general use
best_practice_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,  # Balanced creativity
    max_tokens=1500,  # Reasonable length
    presence_penalty=0.1,  # Slight diversity boost
    frequency_penalty=0.1   # Slight repetition reduction
)

# Edge case: Maximum creativity with maximum penalties
max_creativity_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=1.0,  # Maximum creativity
    max_tokens=2000,  # Long responses
    presence_penalty=1.0,  # Maximum diversity
    frequency_penalty=1.0   # Maximum uniqueness
)

print("Edge case configurations created for experimentation")

# 7. PARAMETER COMBINATION MATRIX
print("\n" + "="*60)
print("7. PARAMETER COMBINATION MATRIX")
print("="*60)

# Create a matrix of different parameter combinations
parameter_combinations = [
    {
        "name": "Factual Analysis",
        "config": {"temperature": 0.0, "max_tokens": 1000, "presence_penalty": 0.0, "frequency_penalty": 0.0},
        "use_case": "Data analysis, fact-checking, technical documentation"
    },
    {
        "name": "Creative Writing",
        "config": {"temperature": 0.9, "max_tokens": 2000, "presence_penalty": 0.2, "frequency_penalty": 0.3},
        "use_case": "Story writing, creative content, brainstorming"
    },
    {
        "name": "Balanced Discussion",
        "config": {"temperature": 0.4, "max_tokens": 1500, "presence_penalty": 0.1, "frequency_penalty": 0.1},
        "use_case": "General conversation, problem-solving, analysis"
    },
    {
        "name": "Maximum Diversity",
        "config": {"temperature": 0.8, "max_tokens": 2000, "presence_penalty": 1.0, "frequency_penalty": 1.0},
        "use_case": "Idea generation, creative exploration, unique perspectives"
    },
    {
        "name": "Focused Response",
        "config": {"temperature": 0.1, "max_tokens": 500, "presence_penalty": 0.0, "frequency_penalty": 0.0},
        "use_case": "Quick answers, summaries, focused explanations"
    }
]

print("Parameter combination matrix created:")
for combo in parameter_combinations:
    print(f"\n{combo['name']}:")
    print(f"  Config: {combo['config']}")
    print(f"  Use Case: {combo['use_case']}")

# 8. DYNAMIC PARAMETER ADJUSTMENT
print("\n" + "="*60)
print("8. DYNAMIC PARAMETER ADJUSTMENT")
print("="*60)

def create_adaptive_llm(base_temperature=0.5, complexity_factor=1.0):
    """Create an LLM with dynamically adjusted parameters based on complexity."""
    adjusted_tokens = int(1000 * complexity_factor)
    adjusted_temp = min(1.0, base_temperature * complexity_factor)
    
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=adjusted_temp,
        max_tokens=adjusted_tokens,
        presence_penalty=0.1,
        frequency_penalty=0.1
    )

# Create adaptive models for different complexity levels
simple_llm = create_adaptive_llm(base_temperature=0.3, complexity_factor=0.5)
complex_llm = create_adaptive_llm(base_temperature=0.7, complexity_factor=2.0)

print("Adaptive LLM models created:")
print(f"Simple tasks: temperature={simple_llm.temperature}, max_tokens={simple_llm.max_tokens}")
print(f"Complex tasks: temperature={complex_llm.temperature}, max_tokens={complex_llm.max_tokens}")

if __name__ == "__main__":
    # Main execution block
    pass
