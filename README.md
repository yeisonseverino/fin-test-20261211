# Portfolio Optimization API

REST API in Python with **FastAPI** to compute optimal portfolio weights from daily asset returns in CSV format.

## Optimization Method & Rationale

- **Model:** Markowitz Mean-Variance Optimization (long-only, fully invested: $\sum w_i = 1$, $0 \le w_i \le \text{max\_weight}$).
- **Risk Metric:** Annualized portfolio volatility ($\sqrt{252 \cdot w^T \Sigma_{\text{LW}} w} \le \text{risk\_level}$).
- **Covariance Estimator:** Analytical **Ledoit-Wolf shrinkage** (`sklearn.covariance.LedoitWolf`), which stabilizes covariance estimation for correlated ETFs (e.g., `SPY`, `QQQM`, `FTEC`, `SOXX`) and avoids Michaud's error maximization.
- **Feasibility Guard:** Before maximizing expected return, the solver computes the Global Minimum Variance Portfolio (GMVP) under `max_weight` and returns HTTP `422` if `risk_level` is below the minimum achievable volatility.

## API Contract

- `GET /health` -> `{"status": "ok"}`
- `POST /optimize-portfolio` (`multipart/form-data`):
  - `file`: CSV file with daily returns (optional date column, header = ticker names)
  - `risk_level` (`float > 0`): maximum annualized volatility
  - `max_weight` (`0 < float <= 1`): maximum weight per asset

### Example

```bash
curl -X POST http://localhost:8000/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@base/returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

## Local Setup & Tests

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
