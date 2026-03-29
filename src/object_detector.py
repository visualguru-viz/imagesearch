import logging
from ultralytics import YOLO


class ObjectDetector:
    def __init__(self, model_name='yolov8n.pt'):
        logging.info(f'Loading object detector model {model_name}...')
        self.model = YOLO(model_name)

    def detect(self, image):
        """Return a set of detected class names for a PIL image or numpy array."""
        if image is None:
            return set()

        results = self.model(image, verbose=False)
        labels = set()
        for result in results:
            if result.boxes is None:
                continue
            for cls in result.boxes.cls.tolist():
                name = self.model.names.get(int(cls), None)
                if name:
                    labels.add(str(name))
        return labels
