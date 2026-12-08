import base64
import io
import os
from pathlib import Path
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
from ultralytics import YOLO

app = FastAPI(title="PCB Defect Detection")

BASE_DIR = Path(__file__).parent
WEIGHTS_PATH = BASE_DIR / ("best.pt" if (BASE_DIR / "best.pt").exists() else "best.torchscript")
DEVICE = 0 if torch.cuda.is_available() else "cpu"

model = YOLO(str(WEIGHTS_PATH), task="detect")

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return (BASE_DIR / "index.html").read_text(encoding="utf-8")

@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = Form(0.25)):
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    results = model.predict(source=img, imgsz=640, conf=conf, device=DEVICE, verbose=False)
    result = results[0]

    annotated_rgb = result.plot()[:, :, ::-1]
    out_img = Image.fromarray(annotated_rgb)
    buf = io.BytesIO()
    out_img.save(buf, format="JPEG", quality=92)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    detections = [
        {
            "class": model.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 4),
            "bbox": [round(float(v), 1) for v in box.xyxy[0]],
        }
        for box in result.boxes
    ]

    return {
        "image_size": [img.width, img.height],
        "count": len(detections),
        "detections": detections,
        "annotated_image": f"data:image/jpeg;base64,{img_b64}",
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)