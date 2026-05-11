'''
200 – OK: Request is valid and your service returned a normal response (this is what you want for successful 
/api/predict and /api/annotate).

400 – Bad Request: The JSON shape is valid, but the content is wrong, for example the image field is present 
but the base64 string is invalid and cannot be decoded.

422 – Unprocessable Entity: The JSON itself is malformed or missing required fields, 
e.g. no image, or bad JSON syntax; FastAPI’s validation fails before your logic runs.

500 – Internal Server Error: Something went wrong on the server side (e.g. YOLO crashes), 
even though the request from the client looked fine.
'''

# from fastapi import FastAPI, HTTPException, Request
# from fastapi.exceptions import RequestValidationError
# from fastapi.responses import JSONResponse
# from fastapi.concurrency import run_in_threadpool

# from schemas import PredictRequest, PredictResponse, AnnotateResponse
# from inference_service import InferenceService

# app = FastAPI()
# service = InferenceService("best_model.pt")


# @app.exception_handler(RequestValidationError)
# async def validation_exception_handler(request: Request, exc: RequestValidationError):
#     return JSONResponse(
#         status_code=422,
#         content={
#             "detail": "Invalid JSON payload or missing required fields",
#             "errors": exc.errors(),
#         },
#     )


# @app.post("/api/predict", response_model=PredictResponse)
# async def predict(req: PredictRequest):
#     try:
#         return await run_in_threadpool(service.predict, req.uuid, req.image)
#     except ValueError as e:
#         raise HTTPException(status_code=400, detail=str(e))
#     except Exception:
#         raise HTTPException(status_code=500, detail="Internal server error during prediction")


# @app.post("/api/annotate", response_model=AnnotateResponse)
# async def annotate(req: PredictRequest):
#     try:
#         return await run_in_threadpool(service.annotate, req.uuid, req.image)
#     except ValueError as e:
#         raise HTTPException(status_code=400, detail=str(e))
#     except Exception:
#         raise HTTPException(status_code=500, detail="Internal server error during annotation")


from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool
from contextlib import asynccontextmanager

from schemas import PredictRequest, PredictResponse, AnnotateResponse
from inference_service import InferenceService

service = None
model_ready = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    global service, model_ready
    try:
        service = InferenceService("best_model.pt")
        model_ready = True
    except Exception:
        model_ready = False
        raise
    yield

app = FastAPI(lifespan=lifespan)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Invalid JSON payload or missing required fields",
            "errors": exc.errors(),
        },
    )

@app.get("/health/live")
async def liveness():
    return {"status": "alive"}

@app.get("/health/ready")
async def readiness():
    if not model_ready or service is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    return {"status": "ready"}

@app.post("/api/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    if not model_ready or service is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    try:
        return await run_in_threadpool(service.predict, req.uuid, req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Internal server error during prediction")

@app.post("/api/annotate", response_model=AnnotateResponse)
async def annotate(req: PredictRequest):
    if not model_ready or service is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    try:
        return await run_in_threadpool(service.annotate, req.uuid, req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Internal server error during annotation")