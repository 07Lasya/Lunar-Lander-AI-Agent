# Contributing to Lunar Lander AI Agent

Thank you for considering contributing! Below are the guidelines.

## Getting Started

1. **Fork** the repository on GitHub
2. **Clone** your fork: `git clone https://github.com/YOUR_USERNAME/Lunar-Lander-AI-Agent.git`
3. **Create a branch**: `git checkout -b feature/my-feature`
4. **Install dev dependencies**: `pip install -e ".[dev]"`

## Making Changes

- Keep commits **atomic** and write clear commit messages
- Add or update **tests** for any new functionality
- Ensure `pytest tests/ -v` passes before opening a PR
- Run `ruff check src/ tests/ train.py evaluate.py` and fix any lint errors

## Pull Request Process

1. Update `README.md` or `docs/` if your change affects usage
2. Open a pull request against the `main` branch
3. Fill in the PR template with a description of your changes

## Reporting Bugs

Open a GitHub Issue with:
- **Environment**: OS, Python version, gymnasium version
- **Steps to reproduce**
- **Expected vs actual behaviour**

## Code Style

- Follow [PEP 8](https://peps.python.org/pep-0008/)
- Maximum line length: **100 characters**
- Linting: `ruff` (config in `pyproject.toml`)
- Docstrings: [NumPy docstring format](https://numpydoc.readthedocs.io/en/latest/format.html)
