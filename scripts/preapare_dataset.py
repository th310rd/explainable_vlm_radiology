import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW_ROOT = Path("data/raw/Dataset")
TRAIN_RAW = RAW_ROOT / "Train"
TEST_RAW  = RAW_ROOT / "Test"
PROCESSED_DIR = Path("data/processed")

VALID_CLASSES = {"COVID", "Normal"}

def collect_images_with_labels(root_dir: Path):
    img_paths = []
    labels = []
    exts = {".png", ".jpg", ".jpeg"}

    for class_dir in root_dir.iterdir():
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        if class_name not in VALID_CLASSES:
            continue
        for img_file in class_dir.iterdir():
            if img_file.suffix.lower() in exts:
                img_paths.append(img_file)
                labels.append(class_name)
    return img_paths, labels

def copy_split(paths, labels, split_name: str):
    for src, label in zip(paths, labels):
        dst_dir = PROCESSED_DIR / split_name / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        shutil.copy2(src, dst)

def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_paths, train_labels = collect_images_with_labels(TRAIN_RAW)
    print(f"Found {len(train_paths)} images in Train with labels {set(train_labels)}")

    X_train, X_val, y_train, y_val = train_test_split(
        train_paths, train_labels,
        test_size=0.20,
        stratify=train_labels,
        random_state=42,
    )

    copy_split(X_train, y_train, "train")
    copy_split(X_val,   y_val,   "val")
    print(f"Created train ({len(X_train)}) and val ({len(X_val)}) splits.")

    test_paths, test_labels = collect_images_with_labels(TEST_RAW)
    print(f"Found {len(test_paths)} images in Test.")
    copy_split(test_paths, test_labels, "test")
    print(f"Created test split ({len(test_paths)})")

if __name__ == "__main__":
    main()
