# Image Search Application

A Python app for image similarity search + object-based relevance.

## Features
- Upload a query image via UI
- Extract global semantic embedding (ResNet50)
- Detect objects (YOLOv8)
- Return top-5 matching images from `data/images/` by similarity
- Boost/filter results by shared object labels

## Structure
- `app.py`: Gradio UI handler
- `build_index.py`: build index from image datastore
- `src/feature_index.py`: embeddings/index persistence
- `src/object_detector.py`: object detection pipeline
- `src/image_search.py`: search engine logic
- `data/images/`: place dataset images here
- `data/index.pth`: auto-saved index file

## Setup
1. Create virtual env and install:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Add images to `data/images/` (jpg/png)
3. Build index:
   ```bash
   python build_index.py
   ```
4. Run app:
   ```bash
   python app.py
   ```

## Usage
- Upload a sample image and click `Search`
- Results show top 5 with similarity scores and detected object tags.
