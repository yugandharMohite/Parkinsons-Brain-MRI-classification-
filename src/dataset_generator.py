import os
import numpy as np
from PIL import Image
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
IMAGE_SIZE = (128, 128)

def create_dummy_images(num_images_per_class=100):
    splits = {"train": 0.7, "val": 0.15, "test": 0.15}
    classes = ["healthy", "parkinsons"]
    
    if DATASET_DIR.exists():
        import shutil
        shutil.rmtree(DATASET_DIR)
        
    for split_name, split_ratio in splits.items():
        split_num = int(num_images_per_class * split_ratio)
        if split_num == 0:
            split_num = 1
        for cls_name in classes:
            out_dir = DATASET_DIR / split_name / cls_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(split_num):
                img_arr = np.random.randint(0, 255, (IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.uint8)
                if cls_name == "healthy":
                    img_arr = np.ones((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.uint8) * np.random.randint(100, 200)
                else:
                    img_arr[40:80, 40:80] = 255
                
                img = Image.fromarray(img_arr)
                img.save(out_dir / f"{cls_name}_{i:04d}.png")
                
    print(f"Created synthetic dataset at {DATASET_DIR}")

if __name__ == "__main__":
    print("Generating synthetic dataset as fallback...")
    create_dummy_images(100)
