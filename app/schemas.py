from pydantic import BaseModel


class OptimizePortfolioResponse(BaseModel):
    optimal_portfolio: dict[str, float]


class HealthResponse(BaseModel):
    status: str
