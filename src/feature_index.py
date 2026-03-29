import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import timm


class FeatureIndexer:
    def __init__(self, model_name='resnet50', pretrained=True, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='avg').to(self.device)
        self.model.eval()
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_feature(self, image_path):
        image = Image.open(image_path).convert('RGB')
        x = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(x)
        feat = feat.cpu().numpy().reshape(-1)
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat = feat / norm
        return feat

    def build_index(self, image_folder, save_path='data/index.pth'):
        image_folder = Path(image_folder)
        filepaths = sorted([str(p) for p in image_folder.glob('*') if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']])
        features = []
        for img in filepaths:
            features.append(self.extract_feature(img))

        index = {
            'paths': filepaths,
            'features': np.stack(features, axis=0),
        }
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump(index, f)

        return index

    def load_index(self, load_path='data/index.pth'):
        with open(load_path, 'rb') as f:
            index = pickle.load(f)
        return index
