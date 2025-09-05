# Wingstop Expansion AI

A neural network-based system to analyze and predict which countries Wingstop should expand into next.

## Overview

This project uses machine learning to evaluate countries based on various factors including:
- Economic indicators (GDP, GDP per capita, economic growth)
- Demographics (population, urbanization, age distribution)
- Market conditions (food service market size, disposable income)
- Cultural factors (Western food acceptance, fast food penetration)
- Business environment (ease of doing business, regulatory environment)
- Competition analysis (existing similar restaurants)

## Project Structure

```
wingstop_expansion_ai/
├── src/
│   ├── data/           # Data collection and preprocessing
│   ├── models/         # Neural network models
│   ├── utils/          # Utility functions
│   └── visualization/  # Plotting and reporting tools
├── tests/              # Unit tests
├── examples/           # Usage examples
└── data/              # Generated datasets
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from src.models.expansion_predictor import WingstopExpansionPredictor

# Initialize the model
predictor = WingstopExpansionPredictor()

# Train the model (or load pre-trained weights)
predictor.train()

# Get country recommendations
recommendations = predictor.predict_expansion_countries()
print(recommendations)
```

## Features

- Automated data collection from multiple sources
- Advanced neural network architecture optimized for country ranking
- Comprehensive evaluation metrics
- Interactive visualizations and reports
- Extensible framework for adding new features

## License

MIT License
