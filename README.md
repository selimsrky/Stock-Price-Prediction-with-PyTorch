# Stock Price Prediction with PyTorch (LSTM & GRU)

## Description

A PyTorch pipeline that forecasts next-day stock returns and converts them back to prices. It downloads historical data, adds technical indicators, trains LSTM and GRU models, and evaluates the predictions on a chronological test set. The main goal is to compare the two architectures on the same data, and against a naive "tomorrow = today" baseline.

## Key Design Choices

- **Return target instead of price:** an earlier version predicted the raw price, but its predictions collapsed toward a flat line when test prices moved outside the training range. The model now predicts the daily return.
- **No data leakage:** train, validation and test sets are split chronologically, and the scaler is fitted on the training set only.
- **Features:** SMA-20, RSI-14 and MACD, added to the daily price and volume data.

## Directory Structure

```
├── data/
│   ├── raw/                       # Raw OHLCV CSVs downloaded via fetch_data.py (not in git)
│   └── processed/                 # preprocess.py output: train/val/test.csv + scaler.pkl (not in git)
├── models/
│   ├── best_model.pt              # LSTM weights saved at best validation loss (not in git)
│   └── best_model_gru.pt          # GRU weights, created by compare_models.py (not in git)
├── notebooks/
│   ├── 01_data_exploration.ipynb  # Data exploration, cleaning, technical indicators (SMA/RSI/MACD)
│   └── 02_results.ipynb           # Final metrics and prediction chart summary
├── results/
│   ├── loss_curve.png             # LSTM train/validation loss curve
│   ├── loss_curve_gru.png         # GRU train/validation loss curve
│   ├── model_comparison.csv       # LSTM vs GRU vs naive baseline on the test set
│   └── predictions_vs_actual.png  # Actual vs. predicted prices on test set
├── scripts/
│   ├── fetch_data.py              # Download OHLCV data using yfinance
│   ├── fetch_bist30.py            # Bulk download of all BIST-30 stocks
│   ├── preprocess.py              # Add technical indicators, train/val/test split, scaling
│   ├── test_dataset.py            # StockDataset + DataLoader shape test
│   ├── hyperparameter_search.py   # Manual grid search for lr / hidden_size / lookback
│   ├── compare_models.py          # LSTM vs GRU vs naive baseline on the test set (5 seeds)
│   ├── compare_price_vs_return.py # Old price target vs. current return target on ASELS.IS
│   ├── evaluate.py                # Test set evaluation (RMSE/MAE/MAPE) and prediction plot
│   └── symbols/bist30.txt         # BIST-30 ticker symbol list
├── src/
│   ├── dataset.py                 # StockDataset (sliding window PyTorch Dataset)
│   ├── models.py                  # LSTMModel & GRUModel definitions
│   └── train.py                   # train_one_epoch / validate / train_model and full training loop
├── app.py                         # Desktop GUI: BIST-30 symbol list + "Analyze" button
├── requirements.txt
└── README.md

```

## Installation

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Usage

### 1. Download Data

```bash
python scripts/fetch_data.py THYAO.IS
# Or for all symbols in the BIST-30 list:
python scripts/fetch_data.py --list-file scripts/symbols/bist30.txt
```

### 2. Preprocessing (technical indicators + chronological train/val/test split + scaling)

```bash
python scripts/preprocess.py --symbol THYAO.IS
```

`train.csv`, `val.csv`, `test.csv`, and `scaler.pkl` (fitted on train set only) are saved under `data/processed/`.

### 3. Model Training

```bash
python src/train.py
```

Trains `LSTMModel` for 25 epochs; the model is saved as `models/best_model.pt` at the best validation loss, and the loss curve is saved as `results/loss_curve.png`.

### 4. Evaluation

```bash
python scripts/evaluate.py
```

Runs `models/best_model.pt` on the test set, converts the predicted returns back to prices, prints RMSE/MAE/MAPE for the LSTM and the naive baseline, and generates the `results/predictions_vs_actual.png` plot.

### Other Scripts (Optional)

```bash
# Train LSTM and GRU with 5 seeds each and compare both with the naive baseline on the test set
python scripts/compare_models.py

# Manual grid search for lr / hidden_size / lookback, prints the top 3 combinations
python scripts/hyperparameter_search.py
```

## Desktop Application (GUI)

There is also a simple Tkinter interface to work from a single window instead of the command line:

```bash
python app.py
```

The home screen features the **Stock Analysis** header along with **Project Purpose** / **How to Use** info buttons (clicking them expands the explanatory text downwards). Clicking one of the dark navy BIST-30 buttons in the left sidebar displays that stock's opening price; clicking the **Analyze** button beneath it sequentially executes `fetch_data.py` → `preprocess.py` → `train_model()` (25 epochs) → `run_evaluation()` in the background (without freezing the UI) for the selected stock. A step-by-step progress log is shown during execution, and upon completion, RMSE/MAE/MAPE metrics along with loss and prediction plots are displayed in the window. Each analysis overwrites the previous run's outputs in `data/processed/`, `models/best_model.pt`, and `results/` — meaning the application always displays a single active analysis state.

## Results

Test set: THYAO.IS, 155 trading days from 3 December 2025 to 20 July 2026. LSTM and GRU use the same settings, and their scores are the mean of 5 training runs with different random seeds.

| Model | RMSE (TRY) | MAE (TRY) | MAPE |
| --- | --- | --- | --- |
| LSTM | 6.36 | 4.58 | 1.50% |
| GRU | 6.25 | 4.45 | 1.45% |
| Naive baseline (tomorrow = today) | 6.28 | 4.48 | 1.47% |

**Neither model clearly beats the naive baseline.** The GRU is 0.03 TRY better on RMSE, which is about as large as its variation between runs (standard deviation 0.03 TRY). The LSTM is slightly worse than the baseline. With daily price data and these indicators, the models found little signal about the next day's return.

The low MAPE is therefore not evidence of forecasting skill: a stock's price usually changes only a little from one day to the next, so repeating today's price already gives a small error.

![Actual vs. LSTM-predicted closing price on the test set](results/predictions_vs_actual.png)

The plot shows one LSTM run (seed 42). The full comparison is in `results/model_comparison.csv` and can be reproduced with `python scripts/compare_models.py`. `fetch_data.py` downloads the latest 5 years, so a new download will give slightly different numbers.

## Limitations

- The models were trained and evaluated on a single ticker (THYAO.IS) and a single test period; generalization to other stocks was not tested.
- The models predict the next day's return, which is applied to today's real closing price. Because the predicted returns are small, the predicted price curve follows the actual price with a one-day lag.
- Hyperparameter search covered a small grid (3 lr × 2 hidden_size × 2 lookback) with few epochs (5), for the LSTM only.
- Only price/volume data and technical indicators (SMA-20, RSI-14, MACD) were used; external data such as news or market sentiment was not included.
