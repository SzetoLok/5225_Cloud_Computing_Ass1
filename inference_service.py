from ultralytics import YOLO
from schemas import PredictResponse, AnnotateResponse, Box
from image_helper import ImageHelper


class InferenceService:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        self.class_names = ["Glass", "Metal", "Paper", "Plastic", "Waste"]

    def predict(self, uuid: str, image_b64: str) -> PredictResponse:
        img = ImageHelper.base64_to_image(image_b64)

        results = self.model.predict(img, conf=0.25, verbose=False)
        result = results[0]

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()

        detections = []
        boxes = []

        for box_xyxy, cls_id, conf in zip(boxes_xyxy, classes, confidences):
            x1, y1, x2, y2 = box_xyxy
            boxes.append(
                Box(
                    x=float(x1),
                    y=float(y1),
                    width=float(x2 - x1),
                    height=float(y2 - y1),
                    probability=float(conf),
                )
            )
            detections.append(self.class_names[int(cls_id)])

        speed = result.speed if hasattr(result, "speed") else {}

        return PredictResponse(
            uuid=uuid,
            count=len(detections),
            detections=detections,
            boxes=boxes,
            speed_preprocess_ms=float(speed.get("preprocess", 0.0)),
            speed_inference_ms=float(speed.get("inference", 0.0)),
            speed_postprocess_ms=float(speed.get("postprocess", 0.0)),
        )

    def annotate(self, uuid: str, image_b64: str) -> AnnotateResponse:
        img = ImageHelper.base64_to_image(image_b64)

        results = self.model.predict(img, conf=0.25, verbose=False)
        result = results[0]

        annotated_image = result.plot()
        annotated_b64 = ImageHelper.image_to_base64(annotated_image)

        return AnnotateResponse(
            uuid=uuid,
            annotated_image=annotated_b64,
        )