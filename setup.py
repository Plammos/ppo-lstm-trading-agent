"""
Setup for the PPO + LSTM Trading Agent package
Allows development with: pip install -e .
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read requirements.txt
requirements_path = Path(__file__).parent / "requirements.txt"
with open(requirements_path, "r", encoding="utf-8") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

# Read README.md for the long description
readme_path = Path(__file__).parent / "README.md"
with open(readme_path, "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="ppo-lstm-trading-agent",
    version="0.6.0",  # News-Guarded Baseline (v12)
    author="Giuliano Gobbi",
    description="Reinforcement Learning Trading Bot with News-Guarded Baseline (v12) strategy",
    long_description=long_description,
    long_description_content_type="text/markdown",

    # Automatically discover all Python packages
    packages=find_packages(where="."),
    package_dir={"": "."},

    # Dependencies taken from requirements.txt
    install_requires=requirements,

    # Minimum Python version
    python_requires=">=3.8",

    # Executable scripts (entry points)
    # Allows calling: train-bot, backtest-bot
    entry_points={
        'console_scripts': [
            'train-bot=scripts.train:main',
            'backtest-bot=scripts.backtest:main',
            'analyze-bot=scripts.analyze_results:main',
        ],
    },

    # PyPI classifiers
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Topic :: Office/Business :: Financial :: Investment",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],

    # Include non-Python files (configs, data, etc.)
    include_package_data=True,

    # Additional metadata
    keywords="reinforcement-learning trading cryptocurrency bitcoin ppo lstm",
    project_urls={
        "Documentation": "https://github.com/Plammos/ppo-lstm-trading-agent",
        "Source": "https://github.com/Plammos/ppo-lstm-trading-agent",
        "Bug Reports": "https://github.com/Plammos/ppo-lstm-trading-agent/issues",
    },
)
