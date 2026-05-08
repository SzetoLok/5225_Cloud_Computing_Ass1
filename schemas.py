from pydantic import BaseModel
from typing import List

# Shouldn't this is a request for annotation as well?
class PredictRequest(BaseModel):
    uuid: str
    image: str  # base64 string

class Box(BaseModel):
    x: float
    y: float
    width: float
    height: float
    probability: float

class PredictResponse(BaseModel):
    uuid: str
    count: int
    detections: List[str]
    boxes: List[Box]
    speed_preprocess_ms: float
    speed_inference_ms: float
    speed_postprocess_ms: float

class AnnotateResponse(BaseModel):
    uuid: str
    annotated_image: str  # base64 of annotated image