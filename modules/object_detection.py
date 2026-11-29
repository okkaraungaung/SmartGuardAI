import cv2
from ultralytics import YOLOWorld

PACKAGE_LABELS = {"cardboard box", "parcel", "package", "backpack", "handbag", "suitcase"}


class ObjectDetector:
    def __init__(self, model_path="yolov8s-worldv2.pt", target_classes=None, conf_threshold=0.30):
        # Override default yolov8n.pt from app.py so YOLOWorld always loads a WorldModel
        if not model_path or "world" not in model_path:
            model_path = "yolov8s-worldv2.pt"

        self.model = YOLOWorld(model_path)
        self.custom_classes = [
            "person",
            "cardboard box",
            "parcel",
            "package",
            "backpack",
            "handbag",
            "suitcase",
        ]
        self.model.set_classes(self.custom_classes)
        self.target_classes = {idx: name for idx, name in enumerate(self.custom_classes)}
        self.conf_threshold = conf_threshold

        self.colors = {
            "known_person": (0, 220, 0),     # Bright Green
            "unknown_person": (0, 80, 255),  # Red-Orange
            "vehicle": (255, 165, 0),        # Blue-Orange
            "package": (0, 215, 255)         # Yellow
        }

    def reset_tracker(self):
        """Resets the YOLO predictor and ByteTrack state cleanly before a new stream."""
        self.model.predictor = None

    def detect_and_track(self, frame):
        """
        Runs YOLOWorld + ByteTrack with a short 3-frame buffer so boxes vanish immediately when someone leaves.
        """
        results = self.model.track(
            source=frame,
            conf=min(self.conf_threshold, 0.30),
            persist=True,
            tracker="custom_bytetrack.yaml",
            verbose=False
        )

        detections = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return detections

        boxes = results[0].boxes
        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = round(float(box.conf[0].item()), 3)
            label = self.target_classes.get(cls_id, "unknown")

            # Keep higher confidence bar for people to prevent false human detections
            if label == "person" and conf < max(self.conf_threshold, 0.45):
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            track_id = int(box.id[0].item()) if box.id is not None else None

            detections.append({
                "track_id": track_id,
                "class_id": cls_id,
                "label": label,
                "person_name": None,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2]
            })

        return detections

    def draw_detections(self, frame, detections):
        """
        Draws bounding boxes for People (with Name/Unknown + dwell timer) and Packages only.
        """
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = det["label"]
            tid = det.get("track_id")
            person_name = det.get("person_name")
            dwell = det.get("dwell_time", 0.0)
            face_score = det.get("face_score", 0.0)

            if label == "person":
                display_name = person_name or "Scanning..."
                if display_name in ("Unknown", "Scanning..."):
                    color = self.colors["unknown_person"]
                    if display_name == "Unknown":
                        extra = f" ({dwell:.1f}s)" if det.get("in_roi", True) else " (Outside ROI)"
                    else:
                        extra = ""
                else:
                    color = self.colors["known_person"]
                    extra = f" ({face_score:.2f})" if face_score > 0 else ""
                id_prefix = f"ID #{tid} | " if tid is not None else ""
                text = f"{id_prefix}{display_name}{extra}"
            elif label in PACKAGE_LABELS:
                color = self.colors["package"]
                text = f"Package ({label}) {det['confidence']:.2f}"
            else:
                continue

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(annotated, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                annotated,
                text,
                (x1 + 3, max(y1 - 4, th + 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255) if label == "person" else (0, 0, 0),
                2
            )
        return annotated