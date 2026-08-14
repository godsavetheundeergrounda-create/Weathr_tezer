from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    city: str = Field(min_length=1)
    horizon: int = Field(ge=1, le=7)
    model_type: str = Field(pattern="^(tabular|ets|lstm)$")


class ForecastPoint(BaseModel):
    date: date
    y_pred: float


class ForecastResponse(BaseModel):
    city: str
    model_type: str
    horizon: int
    points: list[ForecastPoint]
    postfact_mae: float | None = None
    postfact_rmse: float | None = None


class ActualPoint(BaseModel):
    date: date
    t_avg: float


class ActualsResponse(BaseModel):
    city: str
    points: list[ActualPoint]


class RetrainResponse(BaseModel):
    status: str
    detail: str

