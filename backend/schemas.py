from pydantic import BaseModel,Field
from typing import List
class Prediction(BaseModel):
    prediction_class:str
    probability: float = Field(..., ge=0, le=1)

class PredictionResponse(BaseModel):
    filename: str
    size: int
    predictions: List[Prediction]