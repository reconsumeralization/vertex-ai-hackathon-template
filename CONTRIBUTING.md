# Contributing to Vertex AI Hackathon Template

Thank you for your interest in contributing! This template is designed to help developers quickly integrate Google Vertex AI into their hackathon projects.

## How to Contribute

### Reporting Issues
- Check existing issues before creating a new one
- Provide clear reproduction steps
- Include your Python version and environment details
- Share relevant error messages and logs

### Suggesting Enhancements
- Describe the enhancement and its use case
- Explain how it benefits hackathon participants
- Consider backward compatibility

### Pull Requests
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Test thoroughly
5. Commit with clear messages
6. Push to your fork
7. Open a Pull Request

### Code Guidelines
- Follow PEP 8 style guidelines
- Add docstrings to functions and classes
- Include type hints where appropriate
- Keep code simple and hackathon-ready
- Maintain the "copy-paste ready" philosophy

### Testing
- Test with Python 3.8+
- Verify integration with Google Cloud
- Ensure examples work as documented
- Test error handling

### Documentation
- Update README.md for new features
- Add examples for new functionality
- Keep documentation hackathon-focused
- Use clear, concise language

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/vertex-ai-hackathon-template.git
cd vertex-ai-hackathon-template

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env with your credentials

# Run tests
python vertex_ai.py
```

## Questions?

Feel free to open an issue for questions or join discussions!

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
