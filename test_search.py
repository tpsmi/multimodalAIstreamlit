#!/usr/bin/env python3
"""Quick test to verify the search functionality works."""
from __future__ import annotations

import glob
import os

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

IMAGES_FOLDER = "./images"
EMBEDDINGS_FILE = "./embeddings.pt"
MODEL_NAME = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"


def test_text_search():
    """Test text-based search."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(MODEL_NAME, torch_dtype=dtype)
    model.to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    # Load embeddings
    embeddings = torch.load(EMBEDDINGS_FILE, map_location=device, weights_only=True)
    print(f"Loaded {len(embeddings)} embeddings")

    # Get image paths
    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_paths.extend(glob.glob(os.path.join(IMAGES_FOLDER, "**", ext), recursive=True))
    image_paths = sorted(set(image_paths))
    print(f"Found {len(image_paths)} images")

    # Test text search
    query = "people"
    print(f"\nSearching for: '{query}'")

    with torch.inference_mode():
        inputs = processor(text=[query], return_tensors="pt", padding=True).to(device)
        query_embedding = model.get_text_features(**inputs)

    # Normalize and compute similarity
    query_norm = query_embedding / query_embedding.norm(dim=-1, keepdim=True)
    ref_norm = embeddings / embeddings.norm(dim=-1, keepdim=True)
    similarities = torch.matmul(ref_norm, query_norm.T).squeeze().cpu()

    # Get top 5
    top_k_values, top_k_indices = torch.topk(similarities, 5)

    print("\nTop 5 results:")
    for i, (idx, score) in enumerate(zip(top_k_indices, top_k_values)):
        print(f"  {i+1}. {os.path.basename(image_paths[idx])} (score: {score:.3f})")

    print("\n✓ Text search works!")


def test_image_search():
    """Test image-based search."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(MODEL_NAME, torch_dtype=dtype)
    model.to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    embeddings = torch.load(EMBEDDINGS_FILE, map_location=device, weights_only=True)

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_paths.extend(glob.glob(os.path.join(IMAGES_FOLDER, "**", ext), recursive=True))
    image_paths = sorted(set(image_paths))

    # Use first image as query
    query_path = image_paths[0]
    print(f"\nSearching for images similar to: {os.path.basename(query_path)}")

    with torch.inference_mode():
        image = Image.open(query_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        query_embedding = model.get_image_features(**inputs)

    query_norm = query_embedding / query_embedding.norm(dim=-1, keepdim=True)
    ref_norm = embeddings / embeddings.norm(dim=-1, keepdim=True)
    similarities = torch.matmul(ref_norm, query_norm.T).squeeze().cpu()

    top_k_values, top_k_indices = torch.topk(similarities, 5)

    print("\nTop 5 similar images:")
    for i, (idx, score) in enumerate(zip(top_k_indices, top_k_values)):
        print(f"  {i+1}. {os.path.basename(image_paths[idx])} (score: {score:.3f})")

    print("\n✓ Image search works!")


if __name__ == "__main__":
    test_text_search()
    test_image_search()
    print("\n✅ All tests passed!")
