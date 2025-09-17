# Portfolio Risk Visualiser (PDF)

One-file Python tool that fetches live **crypto (CoinGecko)** and
**equity (Yahoo Finance)** data, aligns series, and generates a **PDF
report** with: - Equity curve (base = 100) - **CAGR**, **Annualised
Volatility**, **Sharpe Ratio**, **Max Drawdown** - Allocation table

## Quick Start

``` bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python portfolio_risk_report.py
```

The report is saved as `Portfolio_Risk_Report.pdf`.

## Configure assets

Edit the `ASSETS`, `DAYS`, and `RF_ANNUAL` block at the top of
`portfolio_risk_report.py`:

``` python
ASSETS = [
  {"symbol": "BTC",  "type": "crypto", "weight": 0.50},
  {"symbol": "AAPL", "type": "stock",  "weight": 0.50},
]
DAYS = 180
RF_ANNUAL = 0.02
```

## Notes

-   Stocks: Yahoo Finance (trading days)
-   Crypto: CoinGecko (daily)
-   Annualisation uses 252 trading days

*Built fast to showcase AI/fintech product sense and risk metrics.*
