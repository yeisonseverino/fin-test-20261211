from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
RETURNS_CSV_PATH = Path(__file__).resolve().parent.parent / "base" / "returns.csv"


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_optimize_portfolio_nominal_curl_example():
    assert RETURNS_CSV_PATH.exists(), "base/returns.csv must exist for testing."
    with open(RETURNS_CSV_PATH, "rb") as f:
        response = client.post(
            "/optimize-portfolio",
            files={"file": ("returns.csv", f, "text/csv")},
            data={"risk_level": "1.0", "max_weight": "0.15"},
        )
    assert response.status_code == 200
    body = response.json()
    assert "optimal_portfolio" in body
    portfolio = body["optimal_portfolio"]
    assert len(portfolio) == 12
    assert pytest.approx(sum(portfolio.values()), abs=1e-5) == 1.0
    for ticker, weight in portfolio.items():
        assert isinstance(ticker, str)
        assert 0.0 <= weight <= 0.15 + 1e-6


def test_optimize_portfolio_active_risk_constraint():
    with open(RETURNS_CSV_PATH, "rb") as f:
        response = client.post(
            "/optimize-portfolio",
            files={"file": ("returns.csv", f, "text/csv")},
            data={"risk_level": "0.10", "max_weight": "0.15"},
        )
    assert response.status_code == 200
    portfolio = response.json()["optimal_portfolio"]
    assert pytest.approx(sum(portfolio.values()), abs=1e-5) == 1.0
    assert portfolio["BIL US Equity"] > 0.0
    assert portfolio["CEMB US Equity"] > 0.0

    df = pd.read_csv(RETURNS_CSV_PATH).select_dtypes(include=[np.number]).dropna()
    weights = np.array([portfolio[col] for col in df.columns])
    realized_vol = float(np.sqrt(weights.T @ (df.cov().values * 252.0) @ weights))
    assert realized_vol <= 0.105


def test_infeasible_max_weight_returns_400():
    with open(RETURNS_CSV_PATH, "rb") as f:
        response = client.post(
            "/optimize-portfolio",
            files={"file": ("returns.csv", f, "text/csv")},
            data={"risk_level": "1.0", "max_weight": "0.05"},
        )
    assert response.status_code == 400
    assert "Infeasible parameters" in response.json()["detail"]


def test_infeasible_risk_level_below_gmvp_returns_422():
    with open(RETURNS_CSV_PATH, "rb") as f:
        response = client.post(
            "/optimize-portfolio",
            files={"file": ("returns.csv", f, "text/csv")},
            data={"risk_level": "0.02", "max_weight": "0.15"},
        )
    assert response.status_code == 422
    assert "infeasible" in response.json()["detail"]


def test_empty_or_invalid_csv_returns_400():
    response_empty = client.post(
        "/optimize-portfolio",
        files={"file": ("empty.csv", b"", "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.25"},
    )
    assert response_empty.status_code == 400

    bad_csv = b"date,only_one_asset\n2024-01-01,0.01\n2024-01-02,-0.02\n"
    response_bad = client.post(
        "/optimize-portfolio",
        files={"file": ("bad.csv", bad_csv, "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.5"},
    )
    assert response_bad.status_code == 400
