import argparse
import json
import os
from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parent


def box_iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


def measure_errors(model, dataset, settings):
    matches = 0
    width_error = height_error = 0.0
    photo_results = []
    for photo in sorted((dataset / "images" / "test").glob("*.jpg")):
        result = model.predict(photo, imgsz=settings["imgsz"], device=settings["device"],
                               conf=0.25, verbose=False)[0]
        height, width = result.orig_shape
        expected = []
        label = dataset / "labels" / "test" / f"{photo.stem}.txt"
        for line in label.read_text(encoding="utf-8").splitlines():
            _, x, y, w, h = map(float, line.split())
            expected.append(((x - w / 2) * width, (y - h / 2) * height,
                             (x + w / 2) * width, (y + h / 2) * height))

        used = set()
        predictions = sorted(zip(result.boxes.conf.tolist(), result.boxes.xyxy.tolist()),
                             key=lambda detection: detection[0], reverse=True)
        for _, box in predictions:
            candidates = [(box_iou(box, target), i) for i, target in enumerate(expected) if i not in used]
            overlap, index = max(candidates, default=(0, -1))
            if overlap < 0.5:
                continue
            used.add(index)
            target = expected[index]
            width_error += abs((box[2] - box[0]) - (target[2] - target[0]))
            height_error += abs((box[3] - box[1]) - (target[3] - target[1]))
            matches += 1
        photo_results.append({
            "photo": photo.name, "matched": len(used),
            "missed": len(expected) - len(used), "false_positives": len(predictions) - len(used),
        })
    return {
        "confidence_threshold": 0.25, "matching_iou_threshold": 0.5,
        "matched": matches, "width_mae_px": width_error / matches if matches else None,
        "height_mae_px": height_error / matches if matches else None, "images": photo_results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))
    from ultralytics import YOLO

    dataset = ROOT / "dataset"
    settings = dict(
        data=str(dataset / "data.yaml"), imgsz=320, batch=4, device=args.device,
        workers=0, plots=False, project=str(ROOT / "runs"),
    )
    model = YOLO(ROOT / "weights" / "yolo26n.pt")
    model.train(**settings, epochs=args.epochs, seed=42, mosaic=0.35, scale=0.30, name="oranges")

    best = Path(model.trainer.best)
    trained = YOLO(best)
    report = measure_errors(trained, dataset, settings)
    validation = trained.val(**settings, split="test", name="test")
    report["mAP50"] = float(validation.box.map50)
    report_path = best.parent.parent / "test_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    copy2(best, ROOT / "weights" / "orange_best.pt")
    print(f"mAP50 на test: {report['mAP50']:.3f}")
    print(f"Отчёт об ошибках и результатах по снимкам: {report_path}")


if __name__ == "__main__":
    main()
