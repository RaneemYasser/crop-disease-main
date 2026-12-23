
"""Prepare the Tomato PlantVillage dataset into train and validation folders."""

from pathlib import Path
import random
import shutil

import config

SOURCE_DIR = config.RAW_DATA_DIR / "plantvillage dataset" / "color"

TRAIN_RATIO = 0.8
SEED = config.SEED

def prepare_data():
    random.seed(SEED)

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Source folder not found: {SOURCE_DIR}")

    config.TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    config.VAL_DIR.mkdir(parents=True, exist_ok=True)

    class_folders = sorted(
        folder for folder in SOURCE_DIR.iterdir()
        if folder.is_dir() and folder.name.startswith("Tomato___")
    )

    if not class_folders:
        raise FileNotFoundError("No Tomato classes found!")

    for class_folder in class_folders:
        images = [
            file for file in class_folder.iterdir()
            if file.is_file() and file.suffix.lower() in
            (".jpg", ".jpeg", ".png")
        ]

        random.shuffle(images)

        split_index = int(len(images) * TRAIN_RATIO)

        train_images = images[:split_index]
        val_images = images[split_index:]

        train_class_dir = config.TRAIN_DIR / class_folder.name
        val_class_dir = config.VAL_DIR / class_folder.name

        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)

        for image in train_images:
            shutil.copy2(image, train_class_dir / image.name)

        for image in val_images:
            shutil.copy2(image, val_class_dir / image.name)

        print(
            f"{class_folder.name}: "
            f"Train={len(train_images)}, "
            f"Validation={len(val_images)}"
        )

    print("\nDataset preparation completed successfully!")

if __name__ == "__main__":
    prepare_data()
