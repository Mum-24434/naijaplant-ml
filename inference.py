"""
NaijaPlant AI - FastAPI ML Inference Service
Runs as a separate microservice on port 8000.
The backend calls this service for plant predictions.
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
import io
import os
import glob
import json
from typing import Optional, List, Dict, Any

app = FastAPI(title="NaijaPlant ML Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5000", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Constants ──────────────────────────────────────────────────────
CLASS_NAMES = [
    "Aloe Vera", "Castor", "Catharanthus", "Eucalyptus", "Ginger",
    "Guava", "Henna", "Hibiscus", "Lantana", "Mango",
    "Mint", "Neem", "Onion", "Papaya", "Pumpkin"
]

IMG_SIZE = (224, 224)
MODELS_DIR = os.environ.get("MODELS_DIR", "./models")
ACTIVE_DIR = os.path.join(MODELS_DIR, "active")

# ── Model loader ──────────────────────────────────────────────────
current_model = None
current_model_path: Optional[str] = None
model_type: Optional[str] = None  # "keras", "tflite"


def load_model_from_path(model_path: str):
    """Load a model from a given path. Supports .keras, .h5, .tflite"""
    global current_model, current_model_path, model_type

    ext = os.path.splitext(model_path)[1].lower()

    if ext in [".keras", ".h5"]:
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            current_model = model
            current_model_path = model_path
            model_type = "keras"
            print(f"✅ Loaded Keras model: {model_path}")
            return True
        except Exception as e:
            print(f"❌ Failed to load Keras model: {e}")
            return False

    elif ext == ".tflite":
        try:
            import tflite_runtime.interpreter as tflite
            interpreter = tflite.Interpreter(model_path=model_path)
            interpreter.allocate_tensors()
            current_model = interpreter
            current_model_path = model_path
            model_type = "tflite"
            print(f"✅ Loaded TFLite model: {model_path}")
            return True
        except ImportError:
            try:
                import tensorflow as tf
                interpreter = tf.lite.Interpreter(model_path=model_path)
                interpreter.allocate_tensors()
                current_model = interpreter
                current_model_path = model_path
                model_type = "tflite"
                print(f"✅ Loaded TFLite model (via TF): {model_path}")
                return True
            except Exception as e:
                print(f"❌ Failed to load TFLite model: {e}")
                return False

    return False


def find_and_load_active_model():
    """Find and load the first model in the active directory"""
    os.makedirs(ACTIVE_DIR, exist_ok=True)

    for ext in ["*.keras", "*.h5", "*.tflite"]:
        matches = glob.glob(os.path.join(ACTIVE_DIR, ext))
        if matches:
            return load_model_from_path(matches[0])

    print("⚠️  No model found in active directory. Using mock predictions.")
    return False


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Preprocess image for MobileNetV2"""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    # MobileNetV2 preprocessing: scale to [-1, 1]
    arr = (arr / 127.5) - 1.0
    return np.expand_dims(arr, axis=0)


def predict_keras(img_array: np.ndarray) -> np.ndarray:
    preds = current_model.predict(img_array, verbose=0)
    return preds[0]


def predict_tflite(img_array: np.ndarray) -> np.ndarray:
    input_details = current_model.get_input_details()
    output_details = current_model.get_output_details()

    current_model.set_tensor(input_details[0]['index'], img_array)
    current_model.invoke()
    output_data = current_model.get_tensor(output_details[0]['index'])
    return output_data[0]


def run_prediction(image_bytes: bytes) -> Dict[str, Any]:
    """Run inference on image bytes, return predictions"""
    img_array = preprocess_image(image_bytes)

    if current_model is None:
        # Return mock when no model loaded
        mock_idx = np.random.randint(0, len(CLASS_NAMES))
        mock_conf = 0.80 + np.random.random() * 0.18
        probs = np.random.dirichlet(np.ones(len(CLASS_NAMES)))
        probs[mock_idx] = mock_conf
        probs = probs / probs.sum()
    elif model_type == "keras":
        probs = predict_keras(img_array)
    elif model_type == "tflite":
        probs = predict_tflite(img_array)
    else:
        probs = np.ones(len(CLASS_NAMES)) / len(CLASS_NAMES)

    # Softmax safety
    if probs.sum() == 0:
        probs = np.ones(len(CLASS_NAMES)) / len(CLASS_NAMES)

    top_idx = int(np.argmax(probs))
    all_preds = sorted(
        [{"class": CLASS_NAMES[i], "confidence": float(probs[i])} for i in range(len(CLASS_NAMES))],
        key=lambda x: x["confidence"],
        reverse=True
    )

    return {
        "predicted_class": CLASS_NAMES[top_idx],
        "confidence": float(probs[top_idx]),
        "all_predictions": all_preds
    }


# ── Startup ──────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    find_and_load_active_model()


# ── Endpoints ──────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": current_model is not None,
        "model_path": current_model_path,
        "model_type": model_type
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    image_bytes = await file.read()

    try:
        result = run_prediction(image_bytes)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/reload")
async def reload_model(body: Dict[str, str] = {}):
    """Hot-reload a new model without restarting the service"""
    model_path = body.get("model_path")

    if model_path and os.path.exists(model_path):
        success = load_model_from_path(model_path)
        if success:
            return {"status": "reloaded", "model": model_path}
        else:
            raise HTTPException(status_code=500, detail="Failed to load model")

    # Fallback: scan active dir
    success = find_and_load_active_model()
    if success:
        return {"status": "reloaded", "model": current_model_path}

    return {"status": "no_model", "message": "No model found to load"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
