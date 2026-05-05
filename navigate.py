#!/usr/bin/env python3
"""
Repository Navigation Helper
===========================

This script helps you navigate between different parts of the LangChain Learning Hub.
"""

import os
import sys
import subprocess
from pathlib import Path

def print_header():
    """Print the repository header."""
    print("🚀 LangChain Learning Hub - Navigation Helper")
    print("=" * 50)
    print()

def show_menu():
    """Show the main navigation menu."""
    print("📁 Choose your destination:")
    print()
    print("🧠 LEARNING PATH (Tutorials)")
    print("  1. 📚 Go to Tutorials Folder")
    print("  2. 🎯 Run Tutorial 1: Basic Setup")
    print("  3. 🎯 Run Tutorial 2: Model Interfaces")
    print("  4. 🎯 Run Tutorial 3: LLM Patterns")
    print("  5. 🎯 Run Tutorial 4: Chains and Agents")
    print("  6. 🎯 Run Tutorial 5: Memory Management")
    print("  7. 🎯 Run Tutorial 6: Vector Stores")
    print("  8. 🎯 Run Tutorial 7: Testing")
    print()
    print("🚀 PROJECT SHOWCASE")
    print("  9. 🔍 Go to AI Research Assistant Project")
    print(" 10. 🌐 Launch Web Interface")
    print(" 11. 💻 Launch Command Line Tool")
    print(" 12. 🤖 Run Advanced System")
    print()
    print("🛠️  UTILITIES")
    print(" 13. 📋 Install Tutorial Dependencies")
    print(" 14. 📦 Install Project Dependencies")
    print(" 15. 🔧 Setup Environment")
    print()
    print("❓ HELP")
    print(" 16. 📖 View Main README")
    print(" 17. 📚 View Tutorial README")
    print(" 18. 🔍 View Project README")
    print(" 19. 💡 View Project Ideas")
    print(" 20. 🚀 View Quick Start Guide")
    print()
    print("  0. 🚪 Exit")
    print()

def navigate_to_tutorials():
    """Navigate to the tutorials folder."""
    tutorials_path = Path("tutorials")
    if tutorials_path.exists():
        print(f"📚 Navigating to tutorials folder: {tutorials_path.absolute()}")
        os.chdir(tutorials_path)
        print("✅ You're now in the tutorials folder!")
        print("   Run: python 01_basic_setup.py to start learning")
    else:
        print("❌ Tutorials folder not found!")

def run_tutorial(tutorial_number):
    """Run a specific tutorial."""
    tutorials_path = Path("tutorials")
    if not tutorials_path.exists():
        print("❌ Tutorials folder not found!")
        return
    
    tutorial_files = {
        1: "01_basic_setup.py",
        2: "02_model_interfaces.py",
        3: "03_llm_patterns.py",
        4: "04_chains_and_agents.py",
        5: "05_memory.py",
        6: "06_vectorstores.py",
        7: "07_testing.py"
    }
    
    if tutorial_number not in tutorial_files:
        print("❌ Invalid tutorial number!")
        return
    
    tutorial_file = tutorial_files[tutorial_number]
    tutorial_path = tutorials_path / tutorial_file
    
    if not tutorial_path.exists():
        print(f"❌ Tutorial file not found: {tutorial_file}")
        return
    
    print(f"🎯 Running tutorial {tutorial_number}: {tutorial_file}")
    print("   Make sure you have your API keys set up in .env file")
    print()
    
    try:
        # Change to tutorials directory and run
        os.chdir(tutorials_path)
        subprocess.run([sys.executable, tutorial_file])
    except KeyboardInterrupt:
        print("\n⏹️  Tutorial stopped by user")
    except Exception as e:
        print(f"❌ Error running tutorial: {e}")
    finally:
        # Return to root directory
        os.chdir("..")

def navigate_to_project():
    """Navigate to the AI Research Assistant project."""
    project_path = Path("projects/ai-research-assistant")
    if project_path.exists():
        print(f"🔍 Navigating to AI Research Assistant project: {project_path.absolute()}")
        os.chdir(project_path)
        print("✅ You're now in the project folder!")
        print("   Run: streamlit run web_research_assistant.py to launch the web interface")
    else:
        print("❌ Project folder not found!")

def launch_web_interface():
    """Launch the web interface."""
    project_path = Path("projects/ai-research-assistant")
    if not project_path.exists():
        print("❌ Project folder not found!")
        return
    
    web_file = project_path / "web_research_assistant.py"
    if not web_file.exists():
        print("❌ Web interface file not found!")
        return
    
    print("🌐 Launching web interface...")
    print("   Make sure you have your API keys set up!")
    print("   The interface will open in your browser")
    print()
    
    try:
        os.chdir(project_path)
        subprocess.run([sys.executable, "-m", "streamlit", "run", "web_research_assistant.py"])
    except KeyboardInterrupt:
        print("\n⏹️  Web interface stopped by user")
    except Exception as e:
        print(f"❌ Error launching web interface: {e}")
        print("   Make sure you have streamlit installed: pip install streamlit")
    finally:
        os.chdir("../..")

def launch_command_line():
    """Launch the command line interface."""
    project_path = Path("projects/ai-research-assistant")
    if not project_path.exists():
        print("❌ Project folder not found!")
        return
    
    cli_file = project_path / "interactive_research.py"
    if not cli_file.exists():
        print("❌ Command line interface file not found!")
        return
    
    print("💻 Launching command line interface...")
    print("   Make sure you have your API keys set up!")
    print("   Type 'help' for available commands")
    print()
    
    try:
        os.chdir(project_path)
        subprocess.run([sys.executable, "interactive_research.py"])
    except KeyboardInterrupt:
        print("\n⏹️  Command line interface stopped by user")
    except Exception as e:
        print(f"❌ Error launching CLI: {e}")
    finally:
        os.chdir("../..")

def run_advanced_system():
    """Run the advanced AI research system."""
    project_path = Path("projects/ai-research-assistant")
    if not project_path.exists():
        print("❌ Project folder not found!")
        return
    
    advanced_file = project_path / "ai_research_assistant.py"
    if not advanced_file.exists():
        print("❌ Advanced system file not found!")
        return
    
    print("🤖 Running advanced AI research system...")
    print("   Make sure you have your API keys set up!")
    print("   This will demonstrate all concepts in action")
    print()
    
    try:
        os.chdir(project_path)
        subprocess.run([sys.executable, "ai_research_assistant.py"])
    except KeyboardInterrupt:
        print("\n⏹️  Advanced system stopped by user")
    except Exception as e:
        print(f"❌ Error running advanced system: {e}")
    finally:
        os.chdir("../..")

def install_dependencies(dependency_type):
    """Install dependencies."""
    if dependency_type == "tutorial":
        print("📋 Installing tutorial dependencies...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✅ Tutorial dependencies installed successfully!")
        except Exception as e:
            print(f"❌ Error installing dependencies: {e}")
    
    elif dependency_type == "project":
        print("📦 Installing project dependencies...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-r", "projects/ai-research-assistant/requirements_projects.txt"])
            print("✅ Project dependencies installed successfully!")
        except Exception as e:
            print(f"❌ Error installing dependencies: {e}")

def setup_environment():
    """Setup environment variables."""
    env_example = Path("env_example.txt")
    env_file = Path(".env")
    
    if not env_example.exists():
        print("❌ Environment example file not found!")
        return
    
    if env_file.exists():
        print("⚠️  .env file already exists!")
        response = input("Do you want to overwrite it? (y/N): ")
        if response.lower() != 'y':
            print("Setup cancelled.")
            return
    
    try:
        # Copy env_example.txt to .env
        import shutil
        shutil.copy(env_example, env_file)
        print("✅ Environment file created successfully!")
        print("📝 Please edit .env file with your actual API keys")
        print("   Required: OPENAI_API_KEY")
        print("   Optional: ANTHROPIC_API_KEY, GOOGLE_API_KEY")
    except Exception as e:
        print(f"❌ Error setting up environment: {e}")

def view_file(file_path, description):
    """View a specific file."""
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        return
    
    print(f"📖 {description}")
    print("=" * 50)
    try:
        with open(file_path, 'r') as f:
            content = f.read()
            # Show first 500 characters
            print(content[:500])
            if len(content) > 500:
                print("\n... (truncated)")
                print(f"📄 Full file: {file_path}")
    except Exception as e:
        print(f"❌ Error reading file: {e}")

def main():
    """Main navigation function."""
    while True:
        print_header()
        show_menu()
        
        try:
            choice = input("🎯 Enter your choice (0-20): ").strip()
            
            if choice == "0":
                print("👋 Goodbye! Happy learning and building!")
                break
            
            elif choice == "1":
                navigate_to_tutorials()
            
            elif choice in ["2", "3", "4", "5", "6", "7", "8"]:
                run_tutorial(int(choice))
            
            elif choice == "9":
                navigate_to_project()
            
            elif choice == "10":
                launch_web_interface()
            
            elif choice == "11":
                launch_command_line()
            
            elif choice == "12":
                run_advanced_system()
            
            elif choice == "13":
                install_dependencies("tutorial")
            
            elif choice == "14":
                install_dependencies("project")
            
            elif choice == "15":
                setup_environment()
            
            elif choice == "16":
                view_file("README.md", "Main Repository README")
            
            elif choice == "17":
                view_file("tutorials/README.md", "Tutorials README")
            
            elif choice == "18":
                view_file("projects/ai-research-assistant/README.md", "AI Research Assistant README")
            
            elif choice == "19":
                view_file("projects/ai-research-assistant/PROJECT_IDEAS.md", "Project Ideas")
            
            elif choice == "20":
                view_file("projects/ai-research-assistant/QUICK_START_PROJECTS.md", "Quick Start Guide")
            
            else:
                print("❌ Invalid choice! Please enter a number between 0-20.")
            
            if choice != "0":
                input("\n⏸️  Press Enter to continue...")
                print("\n" + "="*50 + "\n")
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Happy learning and building!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            input("\n⏸️  Press Enter to continue...")

if __name__ == "__main__":
    main()
