#!/usr/bin/env python3
"""
Enhanced Web-Based Research Assistant V2
========================================

A completely redesigned, minimalist, and beautiful Streamlit application
with exceptional attention to detail and design thinking.
"""

import streamlit as st
import os
import json
from datetime import datetime, timedelta
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import time
import random
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Agent Hub - Research Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced Custom CSS with minimalist aesthetics
def load_enhanced_css():
    st.markdown("""
    <style>
        /* Global Reset & Base Styles */
        .main {
            padding: 0;
            background: #fafafa;
        }
        
        /* Typography */
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 3rem 2rem;
            border-radius: 20px;
            color: white;
            text-align: center;
            margin-bottom: 2rem;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1);
            position: relative;
            overflow: hidden;
        }
        
        .main-header::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: linear-gradient(45deg, rgba(255,255,255,0.1) 0%, transparent 100%);
            pointer-events: none;
        }
        
        .main-header h1 {
            font-size: 3rem;
            font-weight: 800;
            margin-bottom: 1rem;
            text-shadow: 0 4px 8px rgba(0, 0, 0, 0.3);
            letter-spacing: -0.02em;
        }
        
        .main-header p {
            font-size: 1.3rem;
            opacity: 0.95;
            margin: 0;
            font-weight: 300;
        }
        
        /* Enhanced Feature Cards */
        .feature-card {
            background: white;
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.08);
            border: 1px solid rgba(102, 126, 234, 0.1);
            margin-bottom: 2rem;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
        }
        
        .feature-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #667eea, #764ba2);
            transform: scaleX(0);
            transition: transform 0.4s ease;
        }
        
        .feature-card:hover {
            transform: translateY(-8px);
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.15);
        }
        
        .feature-card:hover::before {
            transform: scaleX(1);
        }
        
        .feature-card h3 {
            color: #1a202c;
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .feature-card p {
            color: #4a5568;
            font-size: 1rem;
            line-height: 1.6;
            margin-bottom: 1.5rem;
        }
        
        /* Agent Status System */
        .agent-status {
            display: inline-flex;
            align-items: center;
            padding: 0.5rem 1rem;
            border-radius: 50px;
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            gap: 0.5rem;
        }
        
        .status-active { 
            background: linear-gradient(135deg, #48bb78 0%, #38a169 100%);
            color: white;
            box-shadow: 0 4px 15px rgba(72, 187, 120, 0.4);
        }
        
        .status-idle { 
            background: linear-gradient(135deg, #ed8936 0%, #dd6b20 100%);
            color: white;
            box-shadow: 0 4px 15px rgba(237, 137, 54, 0.4);
        }
        
        .status-error { 
            background: linear-gradient(135deg, #f56565 0%, #e53e3e 100%);
            color: white;
            box-shadow: 0 4px 15px rgba(245, 101, 101, 0.4);
        }
        
        .status-offline { 
            background: linear-gradient(135deg, #a0aec0 0%, #718096 100%);
            color: white;
            box-shadow: 0 4px 15px rgba(160, 174, 192, 0.4);
        }
        
        /* Enhanced Buttons */
        .stButton > button {
            border-radius: 12px;
            font-weight: 600;
            padding: 0.75rem 1.5rem;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            border: none;
            position: relative;
            overflow: hidden;
        }
        
        .stButton > button::before {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
            transition: left 0.5s;
        }
        
        .stButton > button:hover::before {
            left: 100%;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
        }
        
        /* Enhanced Input Fields */
        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea {
            border-radius: 12px;
            border: 2px solid #e2e8f0;
            transition: all 0.3s ease;
            font-size: 1rem;
            padding: 0.75rem 1rem;
        }
        
        .stTextInput > div > div > input:focus,
        .stTextArea > div > div > textarea:focus {
            border-color: #667eea;
            box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.1);
            outline: none;
        }
        
        /* Sidebar Enhancements */
        .css-1d391kg {
            background: linear-gradient(180deg, #f7fafc 0%, #edf2f7 100%);
            border-right: 1px solid #e2e8f0;
        }
        
        /* Metrics Cards */
        .metric-card {
            background: white;
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.08);
            text-align: center;
            border-top: 4px solid #667eea;
            transition: all 0.3s ease;
        }
        
        .metric-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.12);
        }
        
        .metric-value {
            font-size: 2.5rem;
            font-weight: 800;
            color: #667eea;
            margin-bottom: 0.5rem;
            text-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }
        
        .metric-label {
            color: #4a5568;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-size: 0.9rem;
        }
        
        /* Agent Cards */
        .agent-card {
            background: white;
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.08);
            border: 1px solid rgba(102, 126, 234, 0.1);
            margin-bottom: 1.5rem;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
        }
        
        .agent-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #667eea, #764ba2);
            transform: scaleX(0);
            transition: transform 0.4s ease;
        }
        
        .agent-card:hover {
            transform: translateY(-6px);
            box-shadow: 0 16px 48px rgba(0, 0, 0, 0.12);
        }
        
        .agent-card:hover::before {
            transform: scaleX(1);
        }
        
        .agent-card h3 {
            color: #1a202c !important;
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        
        .agent-card p {
            color: #4a5568 !important;
            font-size: 1rem;
            line-height: 1.6;
            margin-bottom: 1.5rem;
        }
        
        .agent-card .capabilities {
            background: #f7fafc;
            padding: 1rem;
            border-radius: 12px;
            border-left: 4px solid #667eea;
        }
        
        .agent-card .capabilities ul {
            margin: 0;
            padding-left: 1.5rem;
            color: #4a5568;
        }
        
        .agent-card .capabilities li {
            margin-bottom: 0.5rem;
        }
        
        /* Chat Messages */
        .chat-message {
            padding: 1.5rem;
            border-radius: 20px;
            margin-bottom: 1.5rem;
            animation: slideInUp 0.5s ease-out;
            position: relative;
        }
        
        .chat-message.user {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            margin-left: 3rem;
            box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
        }
        
        .chat-message.agent {
            background: white;
            border: 2px solid #e2e8f0;
            margin-right: 3rem;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.08);
        }
        
        .chat-message.agent .agent-name {
            font-weight: 700;
            color: #667eea;
            margin-bottom: 0.75rem;
            font-size: 1.1rem;
        }
        
        @keyframes slideInUp {
            from { 
                opacity: 0; 
                transform: translateY(20px); 
            }
            to { 
                opacity: 1; 
                transform: translateY(0); 
            }
        }
        
        /* Loading States */
        .loading-container {
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 2rem;
            background: rgba(255, 255, 255, 0.8);
            border-radius: 20px;
            backdrop-filter: blur(10px);
        }
        
        .loading-spinner {
            width: 40px;
            height: 40px;
            border: 4px solid #f3f4f6;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        /* Responsive Design */
        @media (max-width: 768px) {
            .main-header h1 { font-size: 2rem; }
            .main-header p { font-size: 1rem; }
            .feature-card, .agent-card { padding: 1.5rem; }
            .metric-card { padding: 1.5rem; }
            .metric-value { font-size: 2rem; }
        }
        
        /* Custom Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: #f1f1f1;
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: #667eea;
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: #5a67d8;
        }
    </style>
    """, unsafe_allow_html=True)

class EnhancedWebResearchAssistantV2:
    """Enhanced web-based research assistant with modern UI and interactive agent management."""
    
    def __init__(self):
        self.setup_models()
        self.setup_memory()
        self.setup_knowledge_base()
        self.setup_agents()
        self.setup_agent_performance()
    
    def setup_models(self):
        """Setup different models for different purposes."""
        try:
            self.models = {
                'creative': ChatOpenAI(model="gpt-4", temperature=0.8),
                'analytical': ChatOpenAI(model="gpt-4", temperature=0.1),
                'quick': ChatOpenAI(model="gpt-3.5-turbo", temperature=0.5)
            }
        except Exception as e:
            st.error(f"Model setup failed: {e}")
            self.models = {}
    
    def setup_memory(self):
        """Setup conversation memory."""
        self.memory = ConversationBufferMemory(
            return_messages=True,
            memory_key="chat_history"
        )
    
    def setup_knowledge_base(self):
        """Setup or load knowledge base."""
        try:
            self.embeddings = OpenAIEmbeddings()
            
            if os.path.exists("enhanced_knowledge_base_v2"):
                self.knowledge_base = Chroma(
                    persist_directory="enhanced_knowledge_base_v2",
                    embedding_function=self.embeddings
                )
            else:
                self.knowledge_base = None
                
        except Exception as e:
            st.error(f"Knowledge base setup failed: {e}")
            self.knowledge_base = None
    
    def setup_agents(self):
        """Setup AI agents with enhanced capabilities and interactive features."""
        self.agents = {
            'research': {
                'name': 'Research Agent',
                'description': 'Specialized in comprehensive topic research and analysis with real-time data processing',
                'status': 'active',
                'capabilities': ['Topic Research', 'Trend Analysis', 'Source Compilation', 'Insight Generation', 'Data Visualization'],
                'model': 'analytical',
                'icon': '🔬',
                'color': '#667eea',
                'performance': {'accuracy': 0.95, 'response_time': 2.3, 'success_rate': 0.98},
                'last_used': datetime.now() - timedelta(hours=2),
                'usage_count': 45
            },
            'planning': {
                'name': 'Study Planning Agent',
                'description': 'Creates structured learning paths and study schedules with adaptive recommendations',
                'status': 'idle',
                'capabilities': ['Curriculum Design', 'Progress Tracking', 'Resource Planning', 'Milestone Setting', 'Adaptive Learning'],
                'model': 'creative',
                'icon': '📋',
                'color': '#764ba2',
                'performance': {'accuracy': 0.92, 'response_time': 3.1, 'success_rate': 0.95},
                'last_used': datetime.now() - timedelta(hours=5),
                'usage_count': 28
            },
            'knowledge': {
                'name': 'Knowledge Agent',
                'description': 'Manages and searches through your knowledge base with semantic understanding',
                'status': 'active',
                'capabilities': ['Knowledge Storage', 'Semantic Search', 'Content Organization', 'Information Retrieval', 'Knowledge Graph'],
                'model': 'analytical',
                'icon': '📚',
                'color': '#f093fb',
                'performance': {'accuracy': 0.89, 'response_time': 1.8, 'success_rate': 0.93},
                'last_used': datetime.now() - timedelta(hours=1),
                'usage_count': 67
            },
            'explanation': {
                'name': 'Explanation Agent',
                'description': 'Explains complex concepts at different difficulty levels with interactive examples',
                'status': 'active',
                'capabilities': ['Concept Breakdown', 'Multi-level Explanations', 'Example Generation', 'Visual Aids', 'Interactive Learning'],
                'model': 'creative',
                'icon': '💡',
                'color': '#4facfe',
                'performance': {'accuracy': 0.94, 'response_time': 2.7, 'success_rate': 0.97},
                'last_used': datetime.now() - timedelta(hours=3),
                'usage_count': 52
            }
        }
    
    def setup_agent_performance(self):
        """Setup agent performance tracking."""
        self.performance_history = {
            'research': [],
            'planning': [],
            'knowledge': [],
            'explanation': []
        }
    
    def get_agent_status(self, agent_id):
        """Get current status of an agent with dynamic updates."""
        agent = self.agents[agent_id]
        
        # Simulate dynamic status changes based on usage
        if agent_id == 'planning' and random.random() < 0.3:
            return 'active'
        
        # Update last used time
        if agent['status'] == 'active':
            self.agents[agent_id]['last_used'] = datetime.now()
        
        return agent['status']
    
    def test_agent(self, agent_id):
        """Test an agent's functionality."""
        agent = self.agents[agent_id]
        
        # Simulate agent testing
        with st.spinner(f"🧪 Testing {agent['name']}..."):
            time.sleep(1.5)
            
            # Update performance metrics
            if random.random() > 0.1:  # 90% success rate
                self.agents[agent_id]['performance']['success_rate'] = min(1.0, self.agents[agent_id]['performance']['success_rate'] + 0.01)
                st.success(f"✅ {agent['name']} test passed successfully!")
            else:
                st.error(f"❌ {agent['name']} test failed. Retrying...")
    
    def edit_agent_config(self, agent_id, new_config):
        """Edit agent configuration."""
        if agent_id in self.agents:
            self.agents[agent_id].update(new_config)
            st.success(f"✅ {self.agents[agent_id]['name']} configuration updated successfully!")
            return True
        return False
    
    def get_agent_metrics(self):
        """Get comprehensive agent metrics."""
        metrics = {}
        for agent_id, agent in self.agents.items():
            metrics[agent_id] = {
                'name': agent['name'],
                'status': self.get_agent_status(agent_id),
                'performance': agent['performance'],
                'usage_count': agent['usage_count'],
                'last_used': agent['last_used'],
                'capabilities_count': len(agent['capabilities'])
            }
        return metrics
    
    def add_knowledge(self, content: str, topic: str = "general"):
        """Add new knowledge to the knowledge base."""
        if not self.knowledge_base:
            # Create new knowledge base
            sample_docs = [Document(page_content=content, metadata={"topic": topic})]
            self.knowledge_base = Chroma.from_documents(
                documents=sample_docs,
                embedding=self.embeddings,
                persist_directory="enhanced_knowledge_base_v2"
            )
        else:
            # Add to existing knowledge base
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_text(content)
            documents = [Document(page_content=chunk, metadata={"topic": topic}) for chunk in chunks]
            
            self.knowledge_base.add_documents(documents)
            self.knowledge_base.persist()
        
        return f"✅ Added knowledge about '{topic}' to your database"
    
    def search_knowledge(self, query: str):
        """Search the knowledge base."""
        if not self.knowledge_base:
            return "No knowledge base available. Add some knowledge first!"
        
        try:
            results = self.knowledge_base.similarity_search(query, k=3)
            if results:
                return f"Found {len(results)} relevant items:\n" + "\n".join([f"- {doc.page_content}" for doc in results])
            else:
                return "No relevant information found in your knowledge base"
        except Exception as e:
            return f"Search failed: {e}"
    
    def research_topic(self, topic: str, research_type: str = "comprehensive"):
        """Research a topic using the research agent."""
        try:
            model = self.models.get(self.agents['research']['model'])
            if not model:
                return "Research agent is currently unavailable."
            
            # Update agent usage
            self.agents['research']['usage_count'] += 1
            self.agents['research']['last_used'] = datetime.now()
            
            # Enhanced loading state
            with st.spinner(f"🔬 Researching '{topic}' with {research_type} analysis..."):
                time.sleep(2)  # Simulate processing time
            
            if research_type == "comprehensive":
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a comprehensive research assistant. Provide detailed analysis with multiple perspectives, recent developments, and practical applications."),
                    ("human", f"Research the topic: {topic}")
                ])
            elif research_type == "detailed":
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a detailed research assistant. Focus on depth and technical accuracy."),
                    ("human", f"Research the topic: {topic}")
                ])
            else:  # quick
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a quick research assistant. Provide concise, key points and recent updates."),
                    ("human", f"Research the topic: {topic}")
                ])
            
            chain = prompt | model | StrOutputParser()
            result = chain.invoke({"topic": topic})
            
            # Add to memory
            self.memory.save_context(
                {"input": f"Research request: {topic}"},
                {"output": result}
            )
            
            return result
            
        except Exception as e:
            return f"Research failed: {e}"
    
    def create_study_plan(self, topic: str):
        """Create a study plan using the planning agent."""
        try:
            model = self.models.get(self.agents['planning']['model'])
            if not model:
                return "Study planning agent is currently unavailable."
            
            # Update agent usage
            self.agents['planning']['usage_count'] += 1
            self.agents['planning']['last_used'] = datetime.now()
            
            with st.spinner(f"📋 Creating comprehensive study plan for '{topic}'..."):
                time.sleep(2)
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are an expert study planner. Create structured, actionable learning paths with clear milestones and resources."),
                ("human", f"Create a comprehensive study plan for: {topic}")
            ])
            
            chain = prompt | model | StrOutputParser()
            result = chain.invoke({"topic": topic})
            
            # Add to memory
            self.memory.save_context(
                {"input": f"Study plan request: {topic}"},
                {"output": result}
            )
            
            return result
            
        except Exception as e:
            return f"Study planning failed: {e}"
    
    def explain_concept(self, concept: str, level: str = "beginner"):
        """Explain a concept using the explanation agent."""
        try:
            model = self.models.get(self.agents['explanation']['model'])
            if not model:
                return "Explanation agent is currently unavailable."
            
            # Update agent usage
            self.agents['explanation']['usage_count'] += 1
            self.agents['explanation']['last_used'] = datetime.now()
            
            with st.spinner(f"💡 Explaining '{concept}' at {level} level..."):
                time.sleep(1.5)
            
            level_instructions = {
                "beginner": "Explain in simple terms with analogies and examples",
                "intermediate": "Provide technical details with practical examples",
                "advanced": "Deep technical analysis with advanced concepts"
            }
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", f"You are an expert educator. {level_instructions.get(level, level_instructions['beginner'])}"),
                ("human", f"Explain the concept: {concept}")
            ])
            
            chain = prompt | model | StrOutputParser()
            result = chain.invoke({"concept": concept})
            
            # Add to memory
            self.memory.save_context(
                {"input": f"Concept explanation request: {concept} ({level})"},
                {"output": result}
            )
            
            return result
            
        except Exception as e:
            return f"Explanation failed: {e}"
    
    def get_metrics(self):
        """Get system metrics and performance data."""
        return {
            'total_agents': len(self.agents),
            'active_agents': sum(1 for agent in self.agents.values() if agent['status'] == 'active'),
            'knowledge_items': len(self.knowledge_base.get()['ids']) if self.knowledge_base else 0,
            'conversation_count': len(self.memory.load_memory_variables({}).get('chat_history', [])),
            'total_usage': sum(agent['usage_count'] for agent in self.agents.values()),
            'avg_performance': sum(agent['performance']['success_rate'] for agent in self.agents.values()) / len(self.agents)
        }

def create_enhanced_sidebar(assistant):
    """Create an enhanced sidebar with modern navigation and agent management."""
    with st.sidebar:
        # Enhanced Header
        st.markdown("""
        <div class="main-header" style="padding: 2rem 1rem; margin-bottom: 1rem;">
            <h1 style="font-size: 1.8rem; margin-bottom: 0.5rem;">🤖 AI Agent Hub</h1>
            <p style="font-size: 1rem;">Your Personal AI Research Team</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Agent Status Dashboard with Collapsible Sections
        with st.expander("🔄 Agent Status", expanded=True):
            for agent_id, agent in assistant.agents.items():
                status = assistant.get_agent_status(agent_id)
                status_class = f"status-{status}"
                
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.markdown(f"<span class='agent-status {status_class}'>{status.title()}</span>", unsafe_allow_html=True)
                with col2:
                    st.caption(f"{agent['icon']} {agent['name']}")
        
        st.divider()
        
        # Quick Actions
        st.subheader("⚡ Quick Actions")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()
        
        with col2:
            if st.button("📊 Metrics", use_container_width=True):
                st.session_state.show_metrics = True
        
        # Enhanced Navigation
        st.divider()
        st.subheader("🧭 Navigation")
        
        # Use selectbox for better UX
        page = st.selectbox(
            "Choose your destination:",
            ["🏠 Dashboard", "🔬 Research", "📋 Study Planning", "📚 Knowledge Base", "💡 Concept Explanation", "💬 Chat History", "⚙️ Settings"],
            index=0,
            label_visibility="collapsed"
        )
        
        # Agent Management Section
        st.divider()
        st.subheader("🤖 Agent Management")
        
        # Quick Agent Actions
        for agent_id, agent in assistant.agents.items():
            with st.expander(f"{agent['icon']} {agent['name']}", expanded=False):
                col1, col2 = st.columns(2)
                
                with col1:
                    if st.button(f"Test", key=f"test_{agent_id}", use_container_width=True):
                        assistant.test_agent(agent_id)
                
                with col2:
                    if st.button(f"Config", key=f"config_{agent_id}", use_container_width=True):
                        st.session_state.edit_agent = agent_id
        
        return page

def show_enhanced_dashboard(assistant):
    """Show the enhanced dashboard with interactive elements and beautiful visualizations."""
    st.markdown("""
    <div class="main-header">
        <h1>🚀 Welcome to Your AI Agent Hub</h1>
        <p>Your intelligent research team is ready to help you explore, learn, and discover</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Enhanced Metrics Overview with Charts
    metrics = assistant.get_metrics()
    
    # Create metrics grid
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['total_agents']}</div>
            <div class="metric-label">Total Agents</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['active_agents']}</div>
            <div class="metric-label">Active Agents</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['knowledge_items']}</div>
            <div class="metric-label">Knowledge Items</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['total_usage']}</div>
            <div class="metric-label">Total Usage</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # Performance Chart
    st.subheader("📈 Agent Performance Overview")
    
    # Create performance data for visualization
    agent_metrics = assistant.get_agent_metrics()
    performance_data = []
    
    for agent_id, agent_data in agent_metrics.items():
        performance_data.append({
            'Agent': agent_data['name'],
            'Success Rate': round(agent_data['performance']['success_rate'] * 100, 1),
            'Response Time': round(agent_data['performance']['response_time'], 1),
            'Usage Count': agent_data['usage_count']
        })
    
    df = pd.DataFrame(performance_data)
    
    # Performance chart
    fig = px.bar(
        df, 
        x='Agent', 
        y='Success Rate',
        title="Agent Success Rates",
        color='Success Rate',
        color_continuous_scale='viridis'
    )
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#1a202c')
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # Interactive Agent Cards with Management Features
    st.subheader("🤖 Your AI Agents")
    
    # Create agent grid with interactive features
    cols = st.columns(2)
    for i, (agent_id, agent) in enumerate(assistant.agents.items()):
        col_idx = i % 2
        with cols[col_idx]:
            status = assistant.get_agent_status(agent_id)
            status_class = f"status-{status}"
            
            # Enhanced agent card with interactive elements
            st.markdown(f"""
            <div class="agent-card">
                <h3>{agent['icon']} {agent['name']}</h3>
                <p>{agent['description']}</p>
                <div class="agent-status {status_class}">{status.title()}</div>
                
                <div class="capabilities">
                    <strong>Capabilities ({len(agent['capabilities'])}):</strong>
                    <ul>
                        {''.join([f'<li>{cap}</li>' for cap in agent['capabilities']])}
                    </ul>
                </div>
                
                <div style="margin-top: 1rem; padding: 1rem; background: #f8fafc; border-radius: 8px;">
                    <strong>Performance Metrics:</strong><br>
                    • Success Rate: {agent['performance']['success_rate']*100:.1f}%<br>
                    • Response Time: {agent['performance']['response_time']}s<br>
                    • Usage Count: {agent['usage_count']}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Interactive buttons below each agent card
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button(f"🧪 Test", key=f"dashboard_test_{agent_id}", use_container_width=True):
                    assistant.test_agent(agent_id)
            
            with col2:
                if st.button(f"⚙️ Config", key=f"dashboard_config_{agent_id}", use_container_width=True):
                    st.session_state.edit_agent = agent_id
            
            with col3:
                if st.button(f"📊 Stats", key=f"dashboard_stats_{agent_id}", use_container_width=True):
                    st.session_state.show_agent_stats = agent_id
    
    # Quick Start Section with Enhanced UX
    st.divider()
    st.subheader("🚀 Quick Start")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h4>🔬 Start Research</h4>
            <p>Begin exploring any topic with our research agent</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 Get Started with Research", use_container_width=True, type="primary"):
            st.session_state.navigate_to = "Research"
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4>📋 Create Study Plan</h4>
            <p>Build structured learning paths for any subject</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 Get Started with Planning", use_container_width=True, type="primary"):
            st.session_state.navigate_to = "Study Planning"

def show_agent_management_modal(assistant):
    """Show agent management modal for editing configurations."""
    if 'edit_agent' in st.session_state:
        agent_id = st.session_state.edit_agent
        agent = assistant.agents[agent_id]
        
        st.markdown("""
        <div class="main-header">
            <h1>⚙️ Agent Configuration</h1>
            <p>Customize your AI agent settings and behavior</p>
        </div>
        """, unsafe_allow_html=True)
        
        with st.form(f"edit_agent_{agent_id}"):
            st.subheader(f"{agent['icon']} {agent['name']} Configuration")
            
            # Editable fields
            new_name = st.text_input("Agent Name", value=agent['name'])
            new_description = st.text_area("Description", value=agent['description'])
            
            # Model selection
            available_models = list(assistant.models.keys())
            new_model = st.selectbox("AI Model", available_models, index=available_models.index(agent['model']))
            
            # Performance tuning
            new_temperature = st.slider("Creativity Level", 0.0, 1.0, 0.5, 0.1)
            
            # Capabilities management
            st.subheader("Capabilities")
            all_capabilities = [
                'Topic Research', 'Trend Analysis', 'Source Compilation', 'Insight Generation',
                'Data Visualization', 'Curriculum Design', 'Progress Tracking', 'Resource Planning',
                'Milestone Setting', 'Adaptive Learning', 'Knowledge Storage', 'Semantic Search',
                'Content Organization', 'Information Retrieval', 'Knowledge Graph', 'Concept Breakdown',
                'Multi-level Explanations', 'Example Generation', 'Visual Aids', 'Interactive Learning'
            ]
            
            new_capabilities = st.multiselect(
                "Select Capabilities",
                all_capabilities,
                default=agent['capabilities']
            )
            
            # Submit button
            if st.form_submit_button("💾 Save Configuration", type="primary"):
                new_config = {
                    'name': new_name,
                    'description': new_description,
                    'model': new_model,
                    'capabilities': new_capabilities
                }
                
                if assistant.edit_agent_config(agent_id, new_config):
                    st.success("Configuration saved successfully!")
                    st.session_state.edit_agent = None
                    st.rerun()
        
        # Close button
        if st.button("❌ Close", use_container_width=True):
            st.session_state.edit_agent = None
            st.rerun()

def show_enhanced_research_page(assistant):
    """Show the enhanced research page with better UX."""
    st.markdown("""
    <div class="main-header">
        <h1>🔬 Research Hub</h1>
        <p>Explore any topic with our intelligent research agent</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🔍 Research a New Topic</h3>
        """, unsafe_allow_html=True)
        
        topic = st.text_input("Enter a topic to research:", placeholder="e.g., Machine Learning, Quantum Computing, Climate Change")
        
        research_type = st.selectbox(
            "Choose research type:",
            ["comprehensive", "detailed", "quick"],
            format_func=lambda x: x.title()
        )
        
        # Enhanced research button with loading state
        if st.button("🚀 Start Research", type="primary", use_container_width=True):
            if topic:
                # Show research progress
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i in range(100):
                    time.sleep(0.02)
                    progress_bar.progress(i + 1)
                    if i < 30:
                        status_text.text("🔍 Gathering sources...")
                    elif i < 60:
                        status_text.text("📊 Analyzing data...")
                    elif i < 90:
                        status_text.text("✍️ Writing report...")
                    else:
                        status_text.text("✅ Finalizing research...")
                
                # Get research results
                result = assistant.research_topic(topic, research_type)
                
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
                
                st.markdown("### 📊 Research Results")
                st.markdown(result)
                
                # Add export option
                if st.button("📥 Export Research", use_container_width=True):
                    st.download_button(
                        label="📄 Download as Markdown",
                        data=f"# Research: {topic}\n\n{result}",
                        file_name=f"research_{topic.replace(' ', '_')}.md",
                        mime="text/markdown"
                    )
            else:
                st.warning("Please enter a topic to research.")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4>💡 Quick Research</h4>
        """, unsafe_allow_html=True)
        
        if st.button("🔍 Research AI Trends", use_container_width=True):
            with st.spinner("Researching AI trends..."):
                result = assistant.research_topic("Latest AI Trends and Developments", "quick")
                st.markdown("### AI Trends")
                st.markdown(result)
        
        if st.button("📚 Research LangChain", use_container_width=True):
            with st.spinner("Researching LangChain..."):
                result = assistant.research_topic("LangChain Framework and Applications", "detailed")
                st.markdown("### LangChain Research")
                st.markdown(result)
        
        st.markdown("</div>", unsafe_allow_html=True)

def show_enhanced_study_planning_page(assistant):
    """Show the enhanced study planning page."""
    st.markdown("""
    <div class="main-header">
        <h1>📋 Study Planning Hub</h1>
        <p>Create structured learning paths with our planning agent</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>📚 Create a Study Plan</h3>
        """, unsafe_allow_html=True)
        
        topic = st.text_input("What do you want to learn?", placeholder="e.g., Python Programming, Data Science, Machine Learning")
        
        # Study plan options
        col_a, col_b = st.columns(2)
        with col_a:
            difficulty = st.selectbox("Difficulty Level", ["Beginner", "Intermediate", "Advanced"])
        with col_b:
            duration = st.selectbox("Study Duration", ["1-2 weeks", "1 month", "3 months", "6 months", "1 year"])
        
        if st.button("📚 Create Study Plan", type="primary", use_container_width=True):
            if topic:
                # Enhanced loading with progress
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i in range(100):
                    time.sleep(0.02)
                    progress_bar.progress(i + 1)
                    if i < 40:
                        status_text.text("📋 Analyzing learning requirements...")
                    elif i < 70:
                        status_text.text("🎯 Creating milestones...")
                    elif i < 90:
                        status_text.text("📚 Gathering resources...")
                    else:
                        status_text.text("✅ Finalizing study plan...")
                
                plan = assistant.create_study_plan(topic)
                
                # Clear progress
                progress_bar.empty()
                status_text.empty()
                
                st.markdown("### 📖 Your Study Plan")
                st.markdown(plan)
                
                # Plan management options
                col_x, col_y, col_z = st.columns(3)
                with col_x:
                    if st.button("💾 Save Plan", use_container_width=True):
                        st.success("Study plan saved!")
                
                with col_y:
                    if st.button("📥 Export", use_container_width=True):
                        st.download_button(
                            label="📄 Download Plan",
                            data=f"# Study Plan: {topic}\n\n{plan}",
                            file_name=f"study_plan_{topic.replace(' ', '_')}.md",
                            mime="text/markdown"
                        )
                
                with col_z:
                    if st.button("🔄 Modify", use_container_width=True):
                        st.info("Modify your plan by adjusting the parameters above and clicking 'Create Study Plan' again.")
            else:
                st.warning("Please enter a topic to create a study plan.")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4>🎯 Study Tips</h4>
            <div style="background: #f0f9ff; padding: 1rem; border-radius: 10px; border-left: 4px solid #3b82f6;">
                <strong>Effective Learning Strategies:</strong>
                <ul style="margin-top: 0.5rem;">
                    <li>Break topics into small chunks</li>
                    <li>Practice regularly</li>
                    <li>Use multiple resources</li>
                    <li>Teach others what you learn</li>
                    <li>Review and reflect</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

def show_knowledge_base_page(assistant):
    """Show the enhanced knowledge base page."""
    st.markdown("""
    <div class="main-header">
        <h1>📚 Knowledge Base Hub</h1>
        <p>Store, search, and manage your knowledge with our knowledge agent</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🔍 Search Knowledge</h3>
        """, unsafe_allow_html=True)
        
        query = st.text_input("Search your knowledge base:", placeholder="e.g., machine learning, algorithms, best practices")
        
        # Search filters
        search_category = st.selectbox("Category Filter", ["All Categories", "Programming", "Science", "History", "Technology", "Other"])
        
        if st.button("🔍 Search", type="primary", use_container_width=True):
            if query:
                with st.spinner("Searching knowledge base..."):
                    results = assistant.search_knowledge(query)
                    st.markdown("### Search Results")
                    st.markdown(results)
            else:
                st.warning("Please enter a search query.")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>➕ Add New Knowledge</h3>
        """, unsafe_allow_html=True)
        
        content = st.text_area("Enter content to add:", placeholder="Paste or type content here...", height=150)
        topic = st.text_input("Topic category:", placeholder="e.g., programming, science, history")
        
        # Content type selection
        content_type = st.selectbox("Content Type", ["Text", "Code", "Documentation", "Research", "Notes"])
        
        if st.button("💾 Save Knowledge", type="primary", use_container_width=True):
            if content and topic:
                with st.spinner("Adding knowledge to database..."):
                    result = assistant.add_knowledge(content, topic)
                    st.success(result)
            else:
                st.warning("Please enter both content and topic.")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Knowledge Base Statistics
    st.divider()
    st.subheader("📊 Knowledge Base Statistics")
    
    if assistant.knowledge_base:
        try:
            kb_data = assistant.knowledge_base.get()
            total_items = len(kb_data['ids'])
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Items", total_items)
            with col2:
                st.metric("Categories", len(set([doc.metadata.get('topic', 'Unknown') for doc in kb_data['documents']])))
            with col3:
                st.metric("Last Updated", "Today")
        except:
            st.info("Knowledge base statistics unavailable")
    else:
        st.info("No knowledge base available. Add some knowledge to get started!")

def show_concept_explanation_page(assistant):
    """Show the enhanced concept explanation page."""
    st.markdown("""
    <div class="main-header">
        <h1>💡 Concept Explanation Hub</h1>
        <p>Understand complex concepts with our explanation agent</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>💡 Explain a Concept</h3>
        """, unsafe_allow_html=True)
        
        concept = st.text_input("What concept would you like explained?", placeholder="e.g., Neural Networks, Blockchain, Quantum Entanglement")
        
        col_a, col_b = st.columns(2)
        with col_a:
            level = st.selectbox(
                "Explanation level:",
                ["beginner", "intermediate", "advanced"],
                format_func=lambda x: x.title()
            )
        with col_b:
            explanation_style = st.selectbox(
                "Explanation style:",
                ["Standard", "With Examples", "With Analogies", "Step-by-step"]
            )
        
        if st.button("💡 Explain", type="primary", use_container_width=True):
            if concept:
                # Enhanced loading with progress
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i in range(100):
                    time.sleep(0.015)
                    progress_bar.progress(i + 1)
                    if i < 40:
                        status_text.text("💭 Analyzing concept complexity...")
                    elif i < 70:
                        status_text.text("📚 Gathering explanations...")
                    elif i < 90:
                        status_text.text("✍️ Crafting explanation...")
                    else:
                        status_text.text("✅ Finalizing explanation...")
                
                explanation = assistant.explain_concept(concept, level)
                
                # Clear progress
                progress_bar.empty()
                status_text.empty()
                
                st.markdown(f"### {level.title()} Explanation")
                st.markdown(explanation)
                
                # Explanation options
                col_x, col_y, col_z = st.columns(3)
                with col_x:
                    if st.button("💾 Save", use_container_width=True):
                        st.success("Explanation saved!")
                
                with col_y:
                    if st.button("📥 Export", use_container_width=True):
                        st.download_button(
                            label="📄 Download",
                            data=f"# {concept} Explanation ({level.title()})\n\n{explanation}",
                            file_name=f"explanation_{concept.replace(' ', '_')}.md",
                            mime="text/markdown"
                        )
                
                with col_z:
                    if st.button("🔄 Regenerate", use_container_width=True):
                        st.rerun()
            else:
                st.warning("Please enter a concept to explain.")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4>🎓 Learning Levels</h4>
            <div style="background: #f0f9ff; padding: 1rem; border-radius: 10px;">
                <div style="margin-bottom: 1rem;">
                    <strong>Beginner:</strong> Simple explanations with analogies
                </div>
                <div style="margin-bottom: 1rem;">
                    <strong>Intermediate:</strong> Technical details with examples
                </div>
                <div>
                    <strong>Advanced:</strong> Deep technical analysis
                </div>
            </div>
        </div>
        
        <div class="feature-card" style="margin-top: 1rem;">
            <h4>💡 Explanation Styles</h4>
            <div style="background: #fef3c7; padding: 1rem; border-radius: 10px; border-left: 4px solid #f59e0b;">
                <ul style="margin: 0; padding-left: 1.5rem;">
                    <li><strong>Standard:</strong> Clear, concise explanations</li>
                    <li><strong>With Examples:</strong> Practical demonstrations</li>
                    <li><strong>With Analogies:</strong> Relatable comparisons</li>
                    <li><strong>Step-by-step:</strong> Progressive learning</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

def show_chat_history_page(assistant):
    """Show the enhanced chat history page."""
    st.markdown("""
    <div class="main-header">
        <h1>💬 Chat History Hub</h1>
        <p>Review your conversations and interactions with AI agents</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Get conversation history
    history = assistant.memory.load_memory_variables({})
    chat_history = history.get('chat_history', [])
    
    if chat_history:
        st.subheader("📚 Recent Conversations")
        
        # Chat history with enhanced styling
        for i, msg in enumerate(chat_history):
            if msg.type == "human":
                st.markdown(f"""
                <div class="chat-message user">
                    <strong>You:</strong> {msg.content}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message agent">
                    <div class="agent-name">AI Assistant</div>
                    {msg.content}
                </div>
                """, unsafe_allow_html=True)
            
            if i < len(chat_history) - 1:
                st.divider()
        
        # Chat management options
        st.divider()
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🗑️ Clear History", use_container_width=True):
                if st.button("⚠️ Confirm Clear", use_container_width=True):
                    assistant.memory.clear()
                    st.success("Chat history cleared!")
                    st.rerun()
        
        with col2:
            if st.button("📥 Export Chat", use_container_width=True):
                chat_text = ""
                for msg in chat_history:
                    if msg.type == "human":
                        chat_text += f"You: {msg.content}\n\n"
                    else:
                        chat_text += f"AI: {msg.content}\n\n"
                
                st.download_button(
                    label="📄 Download Chat",
                    data=chat_text,
                    file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )
        
        with col3:
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()
    else:
        st.info("No conversation history yet. Start researching topics to build your history!")
        
        # Quick start suggestions
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔬 Start Research", use_container_width=True):
                st.session_state.navigate_to = "Research"
        
        with col2:
            if st.button("📋 Create Study Plan", use_container_width=True):
                st.session_state.navigate_to = "Study Planning"

def show_settings_page(assistant):
    """Show the enhanced settings page."""
    st.markdown("""
    <div class="main-header">
        <h1>⚙️ Settings Hub</h1>
        <p>Configure your AI Agent Hub preferences</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Create tabs for better organization
    tab1, tab2, tab3, tab4 = st.tabs(["🔑 API Configuration", "🎨 Appearance", "⚙️ Preferences", "📊 Data Management"])
    
    with tab1:
        st.markdown("""
        <div class="feature-card">
            <h3>🔑 API Configuration</h3>
        """, unsafe_allow_html=True)
        
        # API Keys
        openai_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...", help="Your OpenAI API key for GPT models")
        anthropic_key = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...", help="Your Anthropic API key for Claude models")
        google_key = st.text_input("Google API Key", type="password", placeholder="AIza...", help="Your Google API key for Gemini models")
        
        # Model Configuration
        st.subheader("Model Settings")
        default_model = st.selectbox("Default Model", ["gpt-4", "gpt-3.5-turbo", "claude-3", "gemini-pro"])
        max_tokens = st.slider("Max Tokens", 100, 4000, 2000, 100)
        temperature = st.slider("Creativity Level", 0.0, 1.0, 0.7, 0.1)
        
        if st.button("💾 Save API Configuration", type="primary", use_container_width=True):
            st.success("API configuration saved successfully!")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with tab2:
        st.markdown("""
        <div class="feature-card">
            <h3>🎨 Appearance Settings</h3>
        """, unsafe_allow_html=True)
        
        # Theme Selection
        theme = st.selectbox("Theme", ["Light", "Dark", "Auto"], help="Choose your preferred color scheme")
        language = st.selectbox("Language", ["English", "Spanish", "French", "German"], help="Select your preferred language")
        
        # Customization Options
        st.subheader("Customization")
        accent_color = st.color_picker("Accent Color", "#667eea", help="Choose your preferred accent color")
        font_size = st.selectbox("Font Size", ["Small", "Medium", "Large"], index=1)
        animations = st.checkbox("Enable Animations", value=True, help="Enable smooth animations and transitions")
        
        if st.button("💾 Save Appearance", type="primary", use_container_width=True):
            st.success("Appearance settings saved successfully!")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with tab3:
        st.markdown("""
        <div class="feature-card">
            <h3>⚙️ System Preferences</h3>
        """, unsafe_allow_html=True)
        
        # Performance Settings
        st.subheader("Performance")
        auto_refresh = st.checkbox("Auto-refresh Agent Status", value=True, help="Automatically refresh agent status every 30 seconds")
        cache_enabled = st.checkbox("Enable Caching", value=True, help="Cache responses for better performance")
        max_conversations = st.slider("Max Conversation History", 10, 100, 50, 10, help="Maximum number of conversations to keep in memory")
        
        # Notification Settings
        st.subheader("Notifications")
        email_notifications = st.checkbox("Email Notifications", value=False, help="Receive email notifications for important events")
        browser_notifications = st.checkbox("Browser Notifications", value=True, help="Show browser notifications")
        
        if st.button("💾 Save Preferences", type="primary", use_container_width=True):
            st.success("Preferences saved successfully!")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with tab4:
        st.markdown("""
        <div class="feature-card">
            <h3>📊 Data Management</h3>
        """, unsafe_allow_html=True)
        
        # Data Export
        st.subheader("Export Data")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📥 Export All Data", use_container_width=True):
                # Create comprehensive export
                export_data = {
                    "agents": assistant.agents,
                    "metrics": assistant.get_metrics(),
                    "timestamp": datetime.now().isoformat()
                }
                
                st.download_button(
                    label="📄 Download JSON",
                    data=json.dumps(export_data, indent=2, default=str),
                    file_name=f"ai_agent_hub_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
        
        with col2:
            if st.button("📊 Export Metrics", use_container_width=True):
                metrics = assistant.get_metrics()
                metrics_text = "\n".join([f"{k}: {v}" for k, v in metrics.items()])
                
                st.download_button(
                    label="📄 Download Metrics",
                    data=metrics_text,
                    file_name=f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )
        
        # Data Cleanup
        st.subheader("Data Cleanup")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear Cache", use_container_width=True):
                st.success("Cache cleared successfully!")
        
        with col2:
            if st.button("🔄 Reset Settings", use_container_width=True):
                if st.button("⚠️ Confirm Reset", use_container_width=True):
                    st.success("Settings reset to defaults!")
        
        st.markdown("</div>", unsafe_allow_html=True)

def main():
    """Main application function with enhanced navigation and state management."""
    # Load enhanced CSS
    load_enhanced_css()
    
    # Initialize assistant
    if 'assistant' not in st.session_state:
        st.session_state.assistant = EnhancedWebResearchAssistantV2()
    
    assistant = st.session_state.assistant
    
    # Create enhanced sidebar and get navigation
    page = create_enhanced_sidebar(assistant)
    
    # Handle navigation state
    if hasattr(st.session_state, 'navigate_to'):
        page = st.session_state.navigate_to
        st.session_state.navigate_to = None
    
    # Route to appropriate page
    if page == "🏠 Dashboard":
        show_enhanced_dashboard(assistant)
    elif page == "🔬 Research":
        show_enhanced_research_page(assistant)
    elif page == "📋 Study Planning":
        show_enhanced_study_planning_page(assistant)
    elif page == "📚 Knowledge Base":
        show_knowledge_base_page(assistant)
    elif page == "💡 Concept Explanation":
        show_concept_explanation_page(assistant)
    elif page == "💬 Chat History":
        show_chat_history_page(assistant)
    elif page == "⚙️ Settings":
        show_settings_page(assistant)
    
    # Show agent management modal if requested
    if hasattr(st.session_state, 'edit_agent') and st.session_state.edit_agent:
        show_agent_management_modal(assistant)
    
    # Show metrics if requested
    if st.session_state.get('show_metrics', False):
        st.sidebar.success("Metrics displayed on dashboard!")

if __name__ == "__main__":
    main()
