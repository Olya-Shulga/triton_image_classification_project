from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import io
import json
import os
import tritonclient.http as httpclient

TRITON_URL = os.getenv("TRITON_URL", "triton:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "image_classifier")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES_PATH = os.path.join(ROOT_DIR, "classes.json")
META_PATH = os.path.join(ROOT_DIR, "model_meta.json")

app = FastAPI(
    title="Image Classification API with NVIDIA Triton",
    description="API для классификации изображений через NVIDIA Triton Inference Server",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)["classes"]

with open(META_PATH, "r", encoding="utf-8") as f:
    META = json.load(f)

IMG_SIZE = int(META.get("img_size", 224))

def get_triton_client():
    return httpclient.InferenceServerClient(url=TRITON_URL)

def get_model_io():
    client = get_triton_client()
    metadata = client.get_model_metadata(MODEL_NAME)
    input_name = metadata["inputs"][0]["name"]
    output_name = metadata["outputs"][0]["name"]
    return input_name, output_name

def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(image).astype(np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr.astype(np.float32)

@app.get("/")
def home():
    return {
        "message": "FastAPI работает. Модель обслуживается через NVIDIA Triton.",
        "triton_url": TRITON_URL,
        "model_name": MODEL_NAME,
        "docs": "/docs",
    }

@app.get("/health")
def health():
    client = get_triton_client()
    return {
        "triton_live": client.is_server_live(),
        "triton_ready": client.is_server_ready(),
        "model_ready": client.is_model_ready(MODEL_NAME),
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    input_name, output_name = get_model_io()
    input_data = preprocess_image(image)

    infer_input = httpclient.InferInput(input_name, input_data.shape, "FP32")
    infer_input.set_data_from_numpy(input_data)
    infer_output = httpclient.InferRequestedOutput(output_name)

    client = get_triton_client()
    response = client.infer(
        model_name=MODEL_NAME,
        inputs=[infer_input],
        outputs=[infer_output],
    )

    probs = response.as_numpy(output_name)[0]
    probs = np.asarray(probs, dtype=np.float32)

    n = min(len(CLASS_NAMES), len(probs))
    probabilities = {CLASS_NAMES[i]: float(probs[i]) for i in range(n)}

    best_idx = int(np.argmax(probs[:n]))
    predicted_class = CLASS_NAMES[best_idx]
    confidence = float(probs[best_idx])

    return {
        "class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
    }
