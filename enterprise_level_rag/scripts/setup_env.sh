#!/bin/bash

# Enterprise RAG Environment Setup Script

set -e  # Exit on error

echo "=================================================="
echo "Enterprise RAG - Environment Setup"
echo "=================================================="

# Check if Poetry is installed
if ! command -v poetry &> /dev/null; then
    echo "❌ Poetry is not installed"
    echo "Please install Poetry first:"
    echo "  curl -sSL https://install.python-poetry.org | python3 -"
    exit 1
fi

echo "✓ Poetry is installed"

# Check Python version
python_version=$(python3 --version | cut -d ' ' -f 2)
echo "✓ Python version: $python_version"

# Install dependencies
echo ""
echo "Installing dependencies..."
poetry install

# Check if .env exists
if [ ! -f .env ]; then
    echo ""
    echo "Creating .env file from template..."
    cp .env.example .env
    echo "✓ Created .env file"
    echo ""
    echo "⚠️  IMPORTANT: Please edit .env and add your OPENAI_API_KEY"
    echo "   You can edit it with: nano .env"
else
    echo "✓ .env file already exists"
fi

echo ""
echo "=================================================="
echo "Setup Complete!"
echo "=================================================="
echo ""
echo "Next steps:"
echo "1. Activate the environment:"
echo "   poetry shell"
echo ""
echo "2. Set your OpenAI API key in .env file"
echo ""
echo "3. Run an example:"
echo "   python examples/basic_rag_example.py"
echo ""
echo "4. Run tests:"
echo "   pytest tests/"
echo ""
echo "=================================================="

