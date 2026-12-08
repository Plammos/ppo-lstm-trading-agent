# Contributing to the RL Trading Bot

Thank you for considering contributing to this project! 🎉

## 📋 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How to Contribute](#how-to-contribute)
- [Setting Up the Environment](#setting-up-the-environment)
- [Code Standards](#code-standards)
- [Tests](#tests)
- [Pull Requests](#pull-requests)

---

## 📜 Code of Conduct

This project follows a simple code of conduct:
- Be respectful
- Be constructive
- Focus on improving the project

---

## 🚀 How to Contribute

### Reporting Bugs

1. Check that the bug has not already been reported
2. Create an issue with:
   - A clear description of the problem
   - Steps to reproduce
   - Expected vs actual behavior
   - Python version and dependencies

### Suggesting Improvements

1. Open an issue with the `enhancement` tag
2. Describe the proposed improvement
3. Explain the benefit to the project

### Contributing Code

1. Fork the repository
2. Create a branch (`git checkout -b feature/my-feature`)
3. Make your changes
4. Add tests
5. Commit (`git commit -m 'feat: add new feature'`)
6. Push (`git push origin feature/my-feature`)
7. Open a Pull Request

---

## ⚙️ Setting Up the Environment

```bash
# Clone the repository
git clone https://github.com/Plammos/ppo-lstm-trading-agent.git
cd ppo-lstm-trading-agent

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou: venv\Scripts\activate  # Windows

# Install dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

---

## 📏 Code Standards

### Formatting

We use **Black** for automatic formatting:

```bash
black src/ config/ tests/ --line-length=100
```

### Imports

We use **isort** to organize imports:

```bash
isort src/ config/ tests/ --profile=black
```

### Linting

We use **flake8** for linting:

```bash
flake8 src/ config/ --max-line-length=100
```

### Type Hints

All public functions must have type hints:

```python
# ✅ Correct
def calculate_reward(profit_pct: float, is_win: bool) -> float:
    """Calculates the trade reward."""
    ...

# ❌ Incorrect
def calculate_reward(profit_pct, is_win):
    ...
```

### Docstrings

We use **Google Style** for docstrings:

```python
def backtest_agent(model_path: str, test_ratio: float = 0.2) -> Dict[str, Any]:
    """
    Runs backtesting of the trained agent.

    Args:
        model_path: Path to the .zip model
        test_ratio: Proportion of the data used for testing (0.0-1.0)

    Returns:
        Dict with performance metrics

    Raises:
        FileNotFoundError: If the model does not exist

    Example:
        >>> results = backtest_agent("models/best/model.zip", 0.2)
        >>> print(results['win_rate'])
        65.5
    """
    ...
```

---

## 🧪 Tests

### Running Tests

```bash
# All tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=term-missing

# Unit tests only
pytest tests/ -v -m "unit"

# Skip slow tests
pytest tests/ -v -m "not slow"
```

### Writing Tests

- Use pytest fixtures
- One assert per test when possible
- Descriptive names: `test_long_position_calculates_profit_correctly`

```python
@pytest.mark.unit
def test_stop_loss_triggers_at_threshold():
    """Stop loss should trigger when loss >= 3%"""
    result = check_stop_loss(entry=100, current=96.9, threshold=-3.0)
    assert result is True
```

### Minimum Coverage

- New modules: 80%+
- Critical modules (strategy, core): 90%+

---

## 📝 Commits

We use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add RSI indicator
fix: correct P&L calculation for SHORT
docs: update README with instructions
test: add tests for backtest
refactor: simplify reward function
chore: update dependencies
```

---

## 🔀 Pull Requests

### Checklist

- [ ] Code follows the standards (Black, isort, flake8)
- [ ] Tests added/updated
- [ ] Coverage did not decrease
- [ ] Docstrings updated
- [ ] CHANGELOG.md updated (if necessary)

### Template

```markdown
## Description
Brief description of the change.

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation

## Tests
Describe the tests performed.

## Checklist
- [ ] Code formatted (black)
- [ ] Tests passing
- [ ] Documentation updated
```

---

## 📚 Useful Resources

- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
- [Conventional Commits](https://www.conventionalcommits.org/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)

---

Thank you for contributing! 🙏
