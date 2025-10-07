import cv2, numpy as np, os
from PIL import Image

def analyze_image(path):
    img = cv2.imread(path)
    if img is None:
        return {"sharpness":0,"brightness":0,"contrast":0}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = np.mean(img)
    contrast = img.std()
    return {"sharpness":round(sharpness,2),"brightness":round(brightness,2),"contrast":round(contrast,2)}

def grade_uploaded_images(saved_paths):
    return [analyze_image(p) for p in saved_paths]
