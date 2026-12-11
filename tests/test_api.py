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


def test_deterministic_output():
    """Calling the endpoint twice with identical inputs must yield identical weights."""
    with open(RETURNS_CSV_PATH, "rb") as f1, open(RETURNS_CSV_PATH, "rb") as f2:
        r1 = client.post(
            "/optimize-portfolio",
            files={"file": ("returns.csv", f1, "text/csv")},
            data={"risk_level": "0.20", "max_weight": "0.15"},
        )
        r2 = client.post(
            "/optimize-portfolio",
            files={"file": ("returns.csv", f2, "text/csv")},
            data={"risk_level": "0.20", "max_weight": "0.15"},
        )
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json() == r2.json()


def test_max_weight_one_allows_full_concentration():
    """With max_weight=1.0 and high risk_level, 100% can go to the highest-return asset."""
    with open(RETURNS_CSV_PATH, "rb") as f:
        response = client.post(
            "/optimize-portfolio",
            files={"file": ("returns.csv", f, "text/csv")},
            data={"risk_level": "2.0", "max_weight": "1.0"},
        )
    assert response.status_code == 200
    portfolio = response.json()["optimal_portfolio"]
    assert pytest.approx(sum(portfolio.values()), abs=1e-5) == 1.0
    assert max(portfolio.values()) > 0.5


def test_exact_boundary_n_assets_times_max_weight_equals_one():
    """With 2 assets and max_weight=0.5, the only feasible portfolio is 0.5 / 0.5."""
    csv_data = b"A,B\n0.01,0.02\n-0.01,0.01\n0.02,-0.01\n0.015,0.005\n"
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("two.csv", csv_data, "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.5"},
    )
    assert response.status_code == 200
    portfolio = response.json()["optimal_portfolio"]
    assert pytest.approx(portfolio["A"], abs=1e-5) == 0.5
    assert pytest.approx(portfolio["B"], abs=1e-5) == 0.5


def test_csv_without_date_column():
    """CSV with only numeric ticker columns (no date column) should work."""
    csv_data = b"T1,T2,T3\n0.01,0.005,-0.002\n0.02,0.01,0.001\n-0.005,0.002,0.003\n0.015,0.008,-0.001\n"
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("nodate.csv", csv_data, "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.6"},
    )
    assert response.status_code == 200
    portfolio = response.json()["optimal_portfolio"]
    assert set(portfolio.keys()) == {"T1", "T2", "T3"}
    assert pytest.approx(sum(portfolio.values()), abs=1e-5) == 1.0


def test_zero_variance_asset_handled_cleanly():
    """An asset with constant 0.0 returns should not cause singular matrix errors."""
    csv_data = b"CASH,EQ1,EQ2\n0.0,0.01,-0.02\n0.0,0.02,0.03\n0.0,-0.01,0.01\n0.0,0.015,-0.005\n"
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("zero_var.csv", csv_data, "text/csv")},
        data={"risk_level": "0.5", "max_weight": "0.5"},
    )
    assert response.status_code == 200
    portfolio = response.json()["optimal_portfolio"]
    assert pytest.approx(sum(portfolio.values()), abs=1e-5) == 1.0


def test_invalid_risk_level_returns_400():
    for bad_risk in ["0.0", "-0.5"]:
        response = client.post(
            "/optimize-portfolio",
            files={"file": ("r.csv", b"A,B\n0.01,0.02\n0.02,0.01\n", "text/csv")},
            data={"risk_level": bad_risk, "max_weight": "0.5"},
        )
        assert response.status_code == 400


def test_invalid_max_weight_returns_400():
    for bad_weight in ["0.0", "-0.1", "1.5"]:
        response = client.post(
            "/optimize-portfolio",
            files={"file": ("r.csv", b"A,B\n0.01,0.02\n0.02,0.01\n", "text/csv")},
            data={"risk_level": "1.0", "max_weight": bad_weight},
        )
        assert response.status_code == 400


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

    single_row_csv = b"A,B\n0.01,0.02\n"
    response_single = client.post(
        "/optimize-portfolio",
        files={"file": ("one_row.csv", single_row_csv, "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.5"},
    )
    assert response_single.status_code == 400


def test_missing_form_fields_returns_422():
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("r.csv", b"A,B\n0.01,0.02\n0.02,0.01\n", "text/csv")},
        data={"risk_level": "1.0"},
    )
    assert response.status_code == 422
