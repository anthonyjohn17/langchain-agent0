#!/usr/bin/env python3
"""
Enhanced AI Agent Hub V2 Launcher
=================================

This script launches the completely redesigned AI Agent Hub with all Phase 1 and Phase 2 improvements.
"""

import subprocess
import sys
import os

def main():
    """Main launcher function."""
    print("🚀 Enhanced AI Agent Hub V2 Launcher")
    print("=" * 50)
    print("✨ Featuring:")
    print("   • Modern, minimalist UI/UX design")
    print("   • Interactive agent management")
    print("   • Enhanced navigation system")
    print("   • Beautiful visualizations")
    print("   • Responsive design")
    print("   • Advanced agent configuration")
    print("=" * 50)
    
    # Check if main app exists
    if not os.path.exists('app.py'):
        print("❌ Main application not found!")
        print("Please ensure 'app.py' exists in the current directory.")
        return
    
    # Launch the main application
    print("\n🚀 Launching AI Research Assistant...")
    print("📱 The app will open in your default browser")
    print("🔄 To stop the app, press Ctrl+C in this terminal")
    print("\n" + "=" * 50)
    
    try:
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 
            'app.py', 
            '--server.port', '8502',
            '--server.headless', 'false',
            '--server.runOnSave', 'true'
        ])
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except Exception as e:
        print(f"\n❌ Error launching app: {e}")

if __name__ == "__main__":
    main()
