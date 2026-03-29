import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.feature_index import FeatureIndexer
from src.object_detector import ObjectDetector


class ImageSearchEngine:
    def __init__(self, image_folder='data/images', index_path='data/index.pth'):
        self.image_folder = image_folder
        self.index_path = index_path
        self.indexer = FeatureIndexer()
        self.detector = ObjectDetector()

        if os.path.exists(index_path):
            self.index = self.indexer.load_index(index_path)
        else:
            self.index = self.indexer.build_index(image_folder, index_path)

        self.image_objects = {}  # path -> set of labels

    def build_object_index(self):
        for img_path in self.index['paths']:
            if os.path.exists(img_path):
                self.image_objects[img_path] = self.detector.detect(img_path)

    def search(self, query_image_path, top_k=5):
        query_feature = self.indexer.extract_feature(query_image_path)
        db_features = self.index['features']

        # Filter to only paths that exist and have object data
        valid_indices = [i for i, p in enumerate(self.index['paths']) if p in self.image_objects]
        if not valid_indices:
            return []

        db_features = db_features[valid_indices]
        valid_paths = [self.index['paths'][i] for i in valid_indices]

        scores = cosine_similarity(query_feature.reshape(1, -1), db_features).reshape(-1)

        query_objects = self.detector.detect(query_image_path)

        ranked = []
        for score, path, objects in zip(scores, valid_paths, [self.image_objects[p] for p in valid_paths]):
            shared = query_objects.intersection(objects)
            boost = 0.1 * len(shared)
            final_score = min(score + boost, 1.0)
            ranked.append((final_score, score, path, objects, shared))

        ranked.sort(key=lambda x: x[0], reverse=True)
        top = ranked[:top_k]

        return [
            {
                'path': item[2],
                'score': float(item[0]),
                'base_score': float(item[1]),
                'objects': list(item[3]),
                'shared_objects': list(item[4]),
            }
            for item in top
        ]
