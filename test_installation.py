#!/usr/bin/env python3
"""
Installation Test Script
Verifies all dependencies are correctly installed
"""

import sys

def test_imports():
    """Test if all required packages can be imported"""
    
    print("=" * 60)
    print("🔍 Testing Installation")
    print("=" * 60)
    print()
    
    packages = [
        ('streamlit', 'Streamlit'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('sklearn', 'scikit-learn'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('plotly', 'Plotly'),
    ]
    
    failed = []
    
    for module_name, display_name in packages:
        try:
            __import__(module_name)
            print(f"✅ {display_name:20s} - OK")
        except ImportError as e:
            print(f"❌ {display_name:20s} - FAILED")
            failed.append((display_name, str(e)))
    
    print()
    print("=" * 60)
    
    if failed:
        print("❌ Installation Test FAILED")
        print("=" * 60)
        print()
        print("Missing packages:")
        for name, error in failed:
            print(f"  • {name}")
        print()
        print("To fix, run:")
        print("  pip install -r requirements.txt")
        return False
    else:
        print("✅ Installation Test PASSED")
        print("=" * 60)
        print()
        print("All dependencies are correctly installed!")
        print()
        print("🚀 Ready to run the app:")
        print("   streamlit run app.py")
        print()
        print("   or")
        print()
        print("   ./run.sh")
        return True


def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Python Version Check")
    print("-" * 60)
    
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    print(f"Current version: Python {version_str}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Your version: {version_str}")
        print("   Please upgrade Python")
        return False
    else:
        print("✅ Python version is compatible")
    
    print()
    return True


def main():
    """Run all tests"""
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Test imports
    if not test_imports():
        sys.exit(1)
    
    sys.exit(0)


if __name__ == "__main__":
    main()
