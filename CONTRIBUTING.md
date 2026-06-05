# Contributing to AMD Instinct ML Toolkit

Thank you for your interest in contributing! 🎉

## How to Contribute

### Reporting Issues
- Use GitHub Issues for bug reports and feature requests
- Include your ROCm version, GPU model, and Python version
- Provide minimal reproducible examples

### Submitting Changes
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make your changes
4. Run tests: `pytest tests/`
5. Commit: `git commit -m 'feat: add amazing feature'`
6. Push: `git push origin feature/amazing-feature`
7. Open a Pull Request

### Development Setup
```bash
git clone https://github.com/bendidiasputra/amd-instinct-ml-toolkit.git
cd amd-instinct-ml-toolkit
pip install -e ".[dev]"
pytest tests/
```

### Code Style
- Follow PEP 8
- Use type hints
- Write docstrings for public functions
- Keep functions focused and small

### Commit Convention
We use [Conventional Commits](https://www.conventionalcommits.org/):
- `feat:` — New feature
- `fix:` — Bug fix
- `docs:` — Documentation
- `test:` — Tests
- `refactor:` — Code refactoring
- `chore:` — Maintenance

## License
By contributing, you agree that your contributions will be licensed under the MIT License.
