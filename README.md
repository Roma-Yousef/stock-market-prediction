# Stock Value Prediction using Machine Learning 📈

This project develops and evaluates a machine learning model to predict short-term stock price movements, providing data-driven insights for potential investment decisions.

***

## 🎯 Problem Statement and Objective

* **Problem:** Financial markets are highly complex and volatile, making it challenging for investors to make consistently informed decisions due to a lack of reliable, predictive tools.
* **Objective:** To develop a robust machine learning model (specifically a **Random Forest Classifier** and an **LSTM Neural Network**) that forecasts the future direction (up or down) of stock prices, empowering investors with statistically-backed predictions.

***

## 📂 Data and Feature Engineering

The model is trained on historical stock data for the **IBM** corporation.

| Detail | Description |
| :--- | :--- |
| **Ticker** | **IBM** |
| **Timeframe** | 1990-01-01 to Present |
| **Target Variable** | **Binary Classification**: `target` = **1** if the next day's closing price is higher than the current price, **0** otherwise. |
| **Dataset Size** | **8817 records** (after dropping NaNs from feature calculation) |
| **Target Distribution** | Highly balanced (50.8% positive target) |

### Key Engineered Features

The dataset is enriched with 27 features based on technical analysis, including:

* **Moving Averages:** Simple Moving Averages (MA5, MA10, MA20, MA50, MA200) and Exponential Moving Averages (EMA12, EMA26).
* **Momentum & Volatility:** Relative Strength Index (**RSI**), Moving Average Convergence Divergence (**MACD**, MACD\_Signal), Stochastic Oscillator (**%K**, **%D**), Average True Range (**ATR**), and Bollinger Bands (BB\_upper, BB\_lower).
* **Lagged Data:** Lagged closing prices (Lag1, Lag2) and Daily/Cumulative Returns.
* **Other:** On-Balance Volume (**OBV**).

***

## ⚙️ Modeling and Evaluation

The project evaluates two primary models: a traditional ensemble method and a deep learning approach.

1.  **Random Forest Classifier**
2.  **Long Short-Term Memory (LSTM) Neural Network**

### Evaluation Strategy

Given the time-series nature of stock data, models were evaluated using **TimeSeriesSplit** cross-validation with **5 splits** to ensure proper backtesting and prevent data leakage.

### Performance Metrics

The evaluation focuses on **Recall** and the **F2 Score** ($\beta=2$). The F2 score gives **twice the weight to Recall over Precision**, prioritizing the minimization of *False Negatives* (failing to predict a price increase when one actually occurred), which is often critical in trading strategies.

| Model | Average Accuracy | Average F2 Score ($\beta=2$) | Average Recall |
| :--- | :--- | :--- | :--- |
| **Random Forest** | 0.4988 | 0.3493 | 0.3517 |
| **LSTM** | **0.4943** | **0.5033** | **0.5383** |

### Conclusion

The **LSTM Neural Network** demonstrated superior performance across the critical metrics, achieving a significantly better **F2 Score** (0.5033) and **Recall** (0.5383) compared to the Random Forest, making it the preferred model for this classification task.

***

## ⚠️ Limitations

It is essential to understand the limitations of this model before considering any real-world application:

### 1. Low Predictive Accuracy
The average accuracy for the best-performing model (LSTM) is **0.4943**. This accuracy is essentially equivalent to a **random guess (coin flip)**. This indicates that the model, in its current state, is not reliably better than chance at predicting the next day's price movement.

### 2. Lack of Generalizability (Single Stock Focus)
The entire project is built and evaluated exclusively on the historical data of the **IBM** ticker. The model's performance and features are specific to this single stock and are **not guaranteed to generalize** to stocks in other sectors, stocks with different market caps, or the overall market index.

### 3. Binary Prediction Only
The model is designed solely as a **binary classifier** (predicting *up* or *down*). It does not predict the **magnitude** of the price change. Therefore, it cannot be used to estimate potential profits, set price targets, or determine optimal trade sizes.

### 4. Exclusion of External Factors
The features engineered for this model are based strictly on **historical price and volume data** (technical analysis). The model completely ignores fundamental factors and critical market drivers, such as:
* Macroeconomic news and Federal Reserve policies.
* Company-specific earnings reports and management changes.
* Political events and regulatory changes.
* Overall market sentiment and "Black Swan" events.

### 5. Risk of Overfitting
Despite using TimeSeriesSplit, complex models like LSTM carry a risk of **overfitting** to historical noise or non-stationary patterns. The model might perform well on the specific historical data splits but fail entirely on future, unseen data.

***

## 🛠️ Setup and Requirements

To replicate this project, you will need to install the necessary Python libraries.

```bash
# Required for running the notebook
pip install pandas numpy scikit-learn tensorflow mplfinance