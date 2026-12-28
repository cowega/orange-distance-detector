from torchvision.ops import nms
import torch


def filter_detections(boxes, scores, overlap):
    """Keep the highest-confidence box when two boxes overlap too much."""
    if not len(boxes):
        return []
    return nms(boxes.detach().cpu().float(), scores.detach().cpu().float(), overlap).tolist()
