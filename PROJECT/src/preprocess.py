import os
import cv2
import numpy as np
from pathlib import Path
from src.config import RAW_DIR, PROCESSED_DIR, IMG_WIDTH, IMG_HEIGHT, MIN_CONTOUR_AREA

def ensure_dirs():
    Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

def load_image(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot load image {path}")
    return img

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def denoise(img):
    # Bilateral + median filtering
    return cv2.medianBlur(cv2.bilateralFilter(img, 9, 75, 75), 3)

def binarize(img):
    # Adaptive threshold for robustness
    return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 10)

def crop_to_signature(binary):
    contours, _ = cv2.findContours(binary.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return binary

    # Keep only meaningful contours
    contours = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]
    if not contours:
        return binary

    # ✅ Merge all valid contours into one bounding box
    x_min = min(cv2.boundingRect(c)[0] for c in contours)
    y_min = min(cv2.boundingRect(c)[1] for c in contours)
    x_max = max(cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] for c in contours)
    y_max = max(cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] for c in contours)

    w, h = x_max - x_min, y_max - y_min
    pad_x, pad_y = int(0.12 * w), int(0.12 * h)

    x1, y1 = max(0, x_min - pad_x), max(0, y_min - pad_y)
    x2, y2 = min(binary.shape[1], x_max + pad_x), min(binary.shape[0], y_max + pad_y)
    return binary[y1:y2, x1:x2]

def deskew(img):
    coords = np.column_stack(np.where(img > 0))
    if coords.size == 0:
        return img
    angle = cv2.minAreaRect(coords.astype(np.int32))[2]
    angle = -(90 + angle) if angle < -45 else -angle
    (h, w) = img.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def resize_and_pad(img, width=IMG_WIDTH, height=IMG_HEIGHT):
    h, w = img.shape
    scale = min(width / w, height / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width), dtype=np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas[y:y+nh, x:x+nw] = resized
    return canvas

def process_single(path_in, path_out):
    img = load_image(path_in)
    gray = to_gray(img)
    den = denoise(gray)
    bin_img = binarize(den)
    cropped = crop_to_signature(bin_img)
    desk = deskew(cropped)
    final = resize_and_pad(desk)
    ext = os.path.splitext(path_out)[1].lower() or ".png"
    if not path_out.lower().endswith(ext):
        path_out += ext
    _, enc = cv2.imencode(ext, final)
    enc.tofile(path_out)

def preprocess_dataset(raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR):
    ensure_dirs()
    print("🚀 Starting preprocessing of signatures...")
    total, success = 0, 0

    for person in sorted(os.listdir(raw_dir)):
        ppath = os.path.join(raw_dir, person)
        if not os.path.isdir(ppath):
            continue
        out_person_dir = os.path.join(processed_dir, person)
        os.makedirs(out_person_dir, exist_ok=True)

        for fname in sorted(os.listdir(ppath)):
            inf = os.path.join(ppath, fname)
            outf = os.path.join(out_person_dir, fname)
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            total += 1
            try:
                process_single(inf, outf)
                success += 1
                print(f"✅ {person}/{fname} processed")
            except Exception as e:
                print(f"⚠️ Skipped {inf} (error: {e})")

    print(f"🎯 Preprocessing complete — {success}/{total} images processed.")
    print(f"📂 Output folder: {processed_dir}")


# ✅ Helper for GUI — preprocess a single uploaded/captured image
def preprocess_image(path_in):
    """
    Preprocess a single image for GUI verification.
    Returns path to the processed image.
    """
    ensure_dirs()
    temp_out = os.path.join(PROCESSED_DIR, "temp_query.png")
    try:
        process_single(path_in, temp_out)
    except Exception as e:
        raise RuntimeError(f"Failed to preprocess image {path_in}: {e}")
    return temp_out


if __name__ == "__main__":
    preprocess_dataset()
