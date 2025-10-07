import pandas as pd
import os
from PIL import Image
from tqdm import tqdm

def load_csv_data():
    buyer_orders = pd.read_csv("data/buyer_orders.csv")
    category_trends = pd.read_csv("data/category_trends.csv")
    return buyer_orders, category_trends

def load_images(image_folder="data/images"):
    image_paths = [
        os.path.join(image_folder, f)
        for f in os.listdir(image_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    images = []
    for path in tqdm(image_paths, desc="Loading images"):
        try:
            img = Image.open(path)
            images.append((os.path.basename(path), img))
        except:
            print(f"⚠️ Could not open {path}")
    return images
