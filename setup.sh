#!/bin/bash
# Quick start script for text-to-sql project

echo "Setting up text-to-sql project..."

# Check Python version
python3 --version

# Create virtual environment (optional but recommended)
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create .env file from example
if [ ! -f ".env" ]; then
    echo "Creating .env file from template..."
    cp .env.example .env
    echo "Please edit .env and add your API keys and database credentials"
else
    echo ".env file already exists"
fi

echo ""
echo "Setup complete!"
echo ""
echo "To use the project:"
echo "1. Edit .env with your credentials"
echo "2. Run: python example.py"
echo ""
