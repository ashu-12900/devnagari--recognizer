from fastapi import FastAPI, UploadFile, File, HTTPException
import io

from PIL import Image, UnidentifiedImageError

from inference import predict_image

from schemas import PredictionResponse, Prediction

app = FastAPI()


@app.get("/")
def status_check():
    return {"status": "ok"}


@app.post("/predict",response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    buffer = io.BytesIO(data)

    try:
        image = Image.open(buffer).convert("L")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Not a valid image")

    try:
        predictions = predict_image(image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "filename": file.filename,
        "size": len(data),
        "predictions": [
            {"prediction_class": name, "probability": conf}
            for name, conf in predictions
        ],
    }