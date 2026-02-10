#!/bin/bash

# Simple Installation Verification Script

echo "Testing Python installation..."
python3 --version

echo ""
echo "Installing dependencies..."
pip3 install -r requirements.txt

echo ""
echo "✅ Setup complete! To run the app:"
echo ""
echo "   streamlit run app.py"
echo ""
