from typing import Literal
from pydantic import BaseModel, Field


class Carfeatures(BaseModel):
    buying: Literal["low", "med", "high", "vhigh"] = Field(
        ..., description="Buying price category"
    )
    maint: Literal["low", "med", "high", "vhigh"] = Field(
        ..., description="Maintenance cot category"
    )
    doors: Literal["2", "3", "4", "5more"] = Field(..., description="Number of doors")
    persons: Literal["2", "4", "5more"] = Field(..., description="Number of passengers")
    lug_boot: Literal["small", "med", "big"] = Field(
        ..., description="Luggage boot capacity"
    )
    safety: Literal["low", "med", "high"] = Field(..., description="Safety rating")


class PredictionResponse(BaseModel):
    """Öutput schema returned by the /predict endpoint"""

    prediction: Literal["unacc", "acc", "good", "vgood"]
