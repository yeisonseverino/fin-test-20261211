import io
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.optimizer import InfeasibleRiskError, optimize_markowitz
from app.schemas import HealthResponse, OptimizePortfolioResponse

app = FastAPI(
    title="Portfolio Optimization API",
    description="REST API for optimal portfolio allocation using Markowitz Mean-Variance with Ledoit-Wolf shrinkage.",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/optimize-portfolio", response_model=OptimizePortfolioResponse)
async def optimize_portfolio(
    file: UploadFile = File(...),
    risk_level: float = Form(...),
    max_weight: float = Form(...),
) -> OptimizePortfolioResponse:
    if risk_level <= 0:
        raise HTTPException(status_code=400, detail="risk_level must be greater than 0.")
    if not (0 < max_weight <= 1.0):
        raise HTTPException(status_code=400, detail="max_weight must be in (0, 1].")

    raw_bytes = await file.read()
    if not raw_bytes.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    numeric_df = df.select_dtypes(include=[np.number]).dropna()
    if numeric_df.shape[1] < 2:
        raise HTTPException(status_code=400, detail="CSV must contain at least 2 numeric asset return columns.")
    if numeric_df.shape[0] < 2:
        raise HTTPException(status_code=400, detail="CSV must contain at least 2 valid return rows.")

    n_assets = numeric_df.shape[1]
    if n_assets * max_weight < 1.0 - 1e-9:
        raise HTTPException(
            status_code=400,
            detail=f"Infeasible parameters: {n_assets} assets with max_weight={max_weight} cannot sum to 1.0.",
        )

    tickers = list(numeric_df.columns)
    returns_matrix = numeric_df.to_numpy(dtype=np.float64)

    try:
        weights = optimize_markowitz(
            returns_matrix=returns_matrix,
            tickers=tickers,
            risk_level=risk_level,
            max_weight=max_weight,
        )
    except InfeasibleRiskError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return OptimizePortfolioResponse(optimal_portfolio=weights)
