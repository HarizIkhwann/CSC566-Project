"""
clean_dataset.py
----------------
Scans dataset/train and dataset/val for truncated or corrupted image files
and permanently deletes them. Run this ONCE before training.
"""

import os
from PIL import Image, ImageFile

# Allow partial reads so we can verify truncated files without crashing
ImageFile.LOAD_TRUNCATED_IMAGES = True

DATASET_DIRS = ["dataset/train", "dataset/val"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

def is_valid_image(filepath):
    """Return True if image can be fully decoded, False if truncated/corrupt."""
    try:
        with Image.open(filepath) as img:
            img.verify()        # fast structural check
        # verify() rewinds internally; re-open to do a full pixel decode
        with Image.open(filepath) as img:
            img.load()
        return True
    except Exception:
        return False

def clean_directory(root_dir):
    removed = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            fpath = os.path.join(dirpath, fname)
            if not is_valid_image(fpath):
                print(f"  [BAD]  {fpath}")
                os.remove(fpath)
                removed.append(fpath)
    return removed

def main():
    total_removed = []
    for d in DATASET_DIRS:
        if not os.path.isdir(d):
            print(f"[SKIP] Directory not found: {d}")
            continue
        print(f"\nScanning: {d}")
        removed = clean_directory(d)
        total_removed.extend(removed)

    print("\n" + "=" * 50)
    if total_removed:
        print(f"Removed {len(total_removed)} corrupted image(s).")
    else:
        print("No corrupted images found. Dataset is clean!")
    print("=" * 50)

if __name__ == "__main__":
    main()
