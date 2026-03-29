import os
from pathlib import Path

import gradio as gr
from PIL import Image

from src.image_search import ImageSearchEngine


def make_search_engine():
    os.makedirs('data/images', exist_ok=True)
    engine = ImageSearchEngine(image_folder='data/images', index_path='data/index.pth')
    engine.build_object_index()
    return engine


engine = make_search_engine()


def format_results(query_image, top_results):
    if not top_results:
        return []

    out = []
    for item in top_results:
        try:
            img = Image.open(item['path'])
            label = f"{Path(item['path']).name} | score: {item['score']:.4f} | objects: {', '.join(item['objects']) or 'none'} | shared: {', '.join(item['shared_objects']) or 'none'}"
            out.append((img, label))
        except Exception:
            continue
    return out


def run_search(uploaded_image):
    if uploaded_image is None:
        return None

    query_path = 'data/_query.png'
    uploaded_image.save(query_path)
    results = engine.search(query_path, top_k=5)
    formatted = format_results(uploaded_image, results)
    return formatted


title = 'Image Search: Visual and Object Matching'

description = '''
Upload one sample image.
The app returns up to top-5 similar images from data/images using ResNet50 embeddings and YOLO object matching.
'''

iface = gr.Interface(
    fn=run_search,
    inputs=gr.Image(type='pil', label='Upload query image'),
    outputs=gr.Gallery(label='Top 5 Results', columns=1),
    title=title,
    description=description,
)

if __name__ == '__main__':
    iface.launch(server_name='0.0.0.0', server_port=7860, share=False)
