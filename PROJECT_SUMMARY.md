# Wingstop Expansion AI 

## Project Overview
We were told to explore countries to expand businesses into in my international business class, so I took it a step further by making a neural network.

## Key Features

### Data Collection
- **World Bank API**: Economic indicators (GDP, growth, inflation, unemployment, urbanization, internet/mobile penetration)
- **World Bank Governance Indicators**: Political stability, regulatory quality, corruption control, rule of law
- **Historical Business Rankings**: Ease of doing business scores (2020 data)
- **REST Countries API**: Population and language data
- **28 different features** collected for 53+ countries

### Neural Network
- Deep neural network with 14,721+ parameters
- Multi-layer (128→64→32 neurons)
- Dropout regularization and Xavier weight initialization
- Early stopping to prevent overfitting
- PyTorch implementation

### Comprehensive Analysis
- **Feature importance analysis** using gradient-based methods
- **Country ranking system** with categorical scoring

## Results

### Top New Market Recommendations:
1. **Hong Kong** (67.5/100)
2. **Denmark** (67.4/100)  
3. **Norway** (67.4/100)
4. **Sweden** (66.3/100)
5. **Switzerland** (65.1/100)
6. **Australia** (65.0/100)
7. **New Zealand** (64.8/100)
8. **Netherlands** (64.5/100)
9. **Belgium** (63.0/100)
10. **Austria** (62.8/100)

### Most Important Features:
1. **Ease of doing business rank** (6.3% importance)
2. **Regulatory quality score** (5.9% importance)
3. **Urban population percentage** (5.7% importance)
4. **Elderly population percentage** (4.7% importance)
5. **Government effectiveness** (4.5% importance)

## Technical Architecture

### Data Pipeline
```
APIs → Data Collection → Preprocessing → Feature Engineering → Neural Network → Predictions
```

### Core Components
- `CountryDataCollector`: Fetches data from multiple APIs
- `DataPreprocessor`: Preprocessing with multiple scaling strategies
- `ExpansionNeuralNetwork`: PyTorch neural network architecture
- `ExpansionPredictor`: Complete prediction and analysis system

## Usage

### Quick Start
```python
from src.models.expansion_neural_network import ExpansionPredictor
from src.data.country_data_collector import CountryDataCollector

collector = CountryDataCollector()
df = collector.collect_real_data()

predictor = ExpansionPredictor()
predictor.train(X_train, y_train)

rankings = predictor.get_country_rankings(X, country_names)
```

### Full Analysis
```bash
python example_real_data_analysis.py
```

## Model Performance

- **R² Score**: 0.599 (test set)
- **RMSE**: 11.94
- **MAE**: 8.03
- **MAPE**: 28.54%
- **Training Time**: ~75 epochs (early stopping)

## Future Enhancements

- Integration with additional APIs (UN data, OECD statistics)
- Real-time competitive analysis
- Market size estimation improvements
- Cultural preference modeling
- Economic forecasting integration

## Requirements

- Python 3.8+
- PyTorch 2.0+
- pandas, scikit-learn, requests
- All dependencies in `requirements.txt`