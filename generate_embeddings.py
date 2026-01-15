#!/usr/bin/env python3
"""Generate CLIP embeddings for images in a folder."""
from __future__ import annotations

import glob
import os

import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

IMAGES_FOLDER = os.getenv("IMAGES_FOLDER", "./images")
EMBEDDINGS_FILE = os.getenv("EMBEDDINGS_FILE", "./embeddings.pt")
MODEL_NAME = os.getenv("CLIP_MODEL", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load model with float16 on GPU for speed
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading model: {MODEL_NAME}")
    model = CLIPModel.from_pretrained(MODEL_NAME, torch_dtype=dtype)
    model.to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    # Find all images (case-insensitive)
    image_paths: list[str] = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_paths.extend(glob.glob(os.path.join(IMAGES_FOLDER, "**", ext), recursive=True))
    image_paths = sorted(set(image_paths))

    print(f"Found {len(image_paths)} images in {IMAGES_FOLDER}")

    if len(image_paths) == 0:
        print("No images found. Exiting.")
        return

    # Generate embeddings
    embeddings = []
    with torch.inference_mode():
        for path in tqdm(image_paths, desc="Generating embeddings"):
            try:
                image = Image.open(path).convert("RGB")
                inputs = processor(images=image, return_tensors="pt").to(device)
                embedding = model.get_image_features(**inputs)
                embeddings.append(embedding.cpu())
            except Exception as e:
                print(f"Error processing {path}: {e}")
                # Add zero embedding to maintain alignment
                embeddings.append(torch.zeros(1, model.config.projection_dim))

    # Stack and save
    all_embeddings = torch.cat(embeddings, dim=0)
    torch.save(all_embeddings, EMBEDDINGS_FILE)
    print(f"Saved {len(all_embeddings)} embeddings to {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    main()
