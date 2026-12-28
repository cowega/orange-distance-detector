import argparse
import base64
from io import BytesIO
import os
from pathlib import Path

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL.Image import open as open_image

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))


from ultralytics import YOLO
from orange_postprocess import filter_detections


IMAGE_SIZE = 320
CONFIDENCE = 0.09
NMS_IOU = 0.40


def create_app(weights):
    # Загружаем модель один раз при запуске сервера.
    model = YOLO(weights)
    app = FastAPI(title="Детектирование апельсинов")

    @app.get("/")
    def home():
        return FileResponse(ROOT / "templates" / "oranges.html")

    @app.post("/detect")
    def detect(photo: bytes = Body(media_type="application/octet-stream"),
               confidence: float = Query(CONFIDENCE, ge=0.01, le=1)):
        # Читаем фотографию, учитывая поворот из её метаданных.
        try:
            with open_image(BytesIO(photo), formats=("JPEG", "PNG")) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(400, "Не удалось открыть фото. Выберите JPG или PNG.") from None

        result = model.predict(image, conf=confidence, imgsz=IMAGE_SIZE, max_det=300, device="cpu", verbose=False)[0]
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=max(14, min(32, image.width // 65)))
        detections = []
        boxes = result.boxes.xyxy.tolist()
        scores = result.boxes.conf.tolist()
        keep = filter_detections(result.boxes.xyxy, result.boxes.conf, NMS_IOU)
        for index in keep:
            box, score = boxes[index], scores[index]
            x1, y1, x2, y2 = box
            width, height = round(x2 - x1), round(y2 - y1)
            detections.append({
                "class": "orange", "confidence": round(score, 4),
                "box_xyxy_px": box, "width_px": width, "height_px": height,
            })
            label = f"{width} x {height} px"
            top = max(0, y1 - font.size - 6)
            draw.rectangle(box, outline="#ff8500", width=3)
            draw.rectangle((x1, top, x1 + draw.textlength(label, font=font) + 8,
                            top + font.size + 5), fill="#171717")
            draw.text((x1 + 4, top), label, fill="white", font=font)

        jpeg = BytesIO()
        image.save(jpeg, format="JPEG", quality=90)
        return {
            "count": len(detections), "detections": detections,
            "image": base64.b64encode(jpeg.getvalue()).decode("ascii"),
        }

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "orange_best.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Веса не найдены. Сначала запустите python train_oranges.py.")
    uvicorn.run(create_app(args.weights), host=args.host, port=args.port)
