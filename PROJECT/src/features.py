# features.py
import os
import numpy as np
import cv2
from skimage.feature import hog
from skimage import exposure
from src.config import IMG_WIDTH, IMG_HEIGHT, AUGMENTATIONS_PER_IMAGE
import random

def extract_hu_moments(img):
    # expects binary or grayscale
    moments = cv2.moments(img)
    hu = cv2.HuMoments(moments).flatten()
    # log scale transform (common)
    for i in range(0, len(hu)):
        hu[i] = -1 * np.sign(hu[i]) * np.log10(abs(hu[i]) + 1e-12)
    return hu

def extract_hog(img):
    # HOG on resized grayscale image
    # skimage hog returns feature vector
    fd = hog(img, orientations=9, pixels_per_cell=(8, 8),
             cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False, feature_vector=True)
    return fd

def contour_geometry(img):
    # returns compact geometry features: area ratio, aspect ratio, solidity
    # ensure binary: non-zero is foreground
    bin_img = (img > 0).astype('uint8') * 255
    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(3)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    x,y,w,h = cv2.boundingRect(c)
    rect_area = w*h if w*h>0 else 1
    hull = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull) if hull is not None else 0
    area_ratio = area / float(bin_img.shape[0]*bin_img.shape[1])
    aspect = float(w)/float(h) if h>0 else 0
    solidity = area / hull_area if hull_area>0 else 0
    return np.array([area_ratio, aspect, solidity])

def random_augment(img):
    # small augmentations: rotate small angle, small scale jitter, translate
    h, w = img.shape
    out = img.copy()
    # rotation
    angle = random.uniform(-7, 7)
    scale = random.uniform(0.95, 1.05)
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, scale)
    out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # small translation
    tx = random.randint(-6, 6)
    ty = random.randint(-6, 6)
    M2 = np.float32([[1,0,tx],[0,1,ty]])
    out = cv2.warpAffine(out, M2, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out

def extract_feature_vector(img, use_augment=False):
    # img expected to be grayscale/resized (IMG_WIDTH x IMG_HEIGHT)
    if use_augment:
        img = random_augment(img)
    # HOG expects / prefers float image between 0-1
    img_float = (img / 255.).astype('float32')
    hog_vec = extract_hog(img_float)
    hu = extract_hu_moments(img)
    geom = contour_geometry(img)
    feat = np.concatenate([hog_vec, hu, geom])
    return feat

def load_all_features(processed_dir, augment=False):
    """
    processed_dir: folder with per-person subfolders containing processed images
    Returns:
      features_dict[person] = [feat arrays...]
    """
    features = {}
    for person in sorted(os.listdir(processed_dir)):
        pdir = os.path.join(processed_dir, person)
        if not os.path.isdir(pdir): continue
        features[person] = []
        for fname in sorted(os.listdir(pdir)):
            path = os.path.join(pdir, fname)
            try:
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                # main feature
                features[person].append(extract_feature_vector(img, use_augment=False))
                # optional augmentations to increase training variety
                if augment:
                    for _ in range(AUGMENTATIONS_PER_IMAGE):
                        features[person].append(extract_feature_vector(img, use_augment=True))
            except Exception as e:
                print(f"Feature extraction error for {path}: {e}")
    return features
