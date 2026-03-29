from src.image_search import ImageSearchEngine


if __name__ == '__main__':
    engine = ImageSearchEngine(image_folder='data/images', index_path='data/index.pth')
    engine.build_object_index()
    print('Index built and object labels extracted.')
