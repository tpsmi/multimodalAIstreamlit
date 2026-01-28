#!/usr/bin/env python3
"""Generate CLIP/SigLIP embeddings for images in a folder."""
from __future__ import annotations

import argparse
import glob
import os

import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoProcessor
import open_clip

IMAGES_FOLDER = os.getenv("IMAGES_FOLDER", "./images")

# Model configurations
MODEL_CONFIGS = {
    "clip": {
        "name": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        "embeddings_file": "./embeddings_clip.pt",
        "library": "transformers",
    },
    "siglip": {
        "name": "ViT-SO400M-14-SigLIP",
        "pretrained": "webli",
        "embeddings_file": "./embeddings_siglip.pt",
        "library": "open_clip",
    },
}


def load_model(model_type: str, device: str):
    """Load model and processor based on type."""
    config = MODEL_CONFIGS[model_type]
    model_name = config["name"]
    library = config.get("library", "transformers")
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading model: {model_name} (library: {library})")

    if library == "open_clip":
        # Open CLIP (for SigLIP)
        pretrained = config.get("pretrained", "openai")
        model, _, processor = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=device,
        )
        model.eval()
        return model, processor
    else:
        # HuggingFace Transformers (for CLIP)
        if model_type == "siglip":
            model = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
            processor = AutoProcessor.from_pretrained(model_name)
        else:  # clip
            model = CLIPModel.from_pretrained(model_name, torch_dtype=dtype)
            processor = CLIPProcessor.from_pretrained(model_name)

        model.to(device)
        model.eval()
        return model, processor


def get_embedding_dim(model, model_type: str, library: str = "transformers", device: str = "cpu") -> int:
    """Get the embedding dimension for the model."""
    if library == "open_clip":
        # For open_clip models, infer dimension from a dummy forward pass
        import torch
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224).to(device)
            emb = model.encode_image(dummy)
            return emb.shape[-1]
    elif model_type == "siglip":
        return model.config.vision_config.hidden_size
    return model.config.projection_dim


def main():
    parser = argparse.ArgumentParser(description="Generate image embeddings")
    parser.add_argument(
        "--model",
        type=str,
        choices=["clip", "siglip", "both"],
        default="both",
        help="Model to use for embeddings (default: both)",
    )
    parser.add_argument(
        "--images-folder",
        type=str,
        default=IMAGES_FOLDER,
        help=f"Folder containing images (default: {IMAGES_FOLDER})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for processing images (default: 32)",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Find all images (case-insensitive)
    image_paths: list[str] = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_paths.extend(
            glob.glob(os.path.join(args.images_folder, "**", ext), recursive=True)
        )
    image_paths = sorted(set(image_paths))

    print(f"Found {len(image_paths)} images in {args.images_folder}")

    if len(image_paths) == 0:
        print("No images found. Exiting.")
        return

    # Determine which models to run
    models_to_run = ["clip", "siglip"] if args.model == "both" else [args.model]

    for model_type in models_to_run:
        print(f"\n{'='*60}")
        print(f"Generating embeddings with {model_type.upper()}")
        print(f"{'='*60}")

        config = MODEL_CONFIGS[model_type]
        library = config.get("library", "transformers")
        model, processor = load_model(model_type, device)
        embedding_dim = get_embedding_dim(model, model_type, library, device)
        embeddings_file = config["embeddings_file"]

        # Generate embeddings in batches for speed
        embeddings = []
        batch_size = args.batch_size
        num_batches = (len(image_paths) + batch_size - 1) // batch_size

        print(f"Processing {len(image_paths)} images in batches of {batch_size}")

        with torch.inference_mode():
            for batch_idx in tqdm(range(num_batches), desc=f"Generating {model_type} embeddings"):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(image_paths))
                batch_paths = image_paths[start_idx:end_idx]

                # Load batch of images
                batch_images = []
                valid_indices = []
                for idx, path in enumerate(batch_paths):
                    try:
                        image = Image.open(path).convert("RGB")
                        batch_images.append(image)
                        valid_indices.append(idx)
                    except Exception as e:
                        print(f"\nError loading {path}: {e}")

                if not batch_images:
                    # All images in batch failed, add zeros
                    embeddings.append(torch.zeros(len(batch_paths), embedding_dim))
                    continue

                try:
                    if library == "open_clip":
                        # Open CLIP processing
                        images_tensor = torch.stack([processor(img) for img in batch_images]).to(device)
                        batch_embeddings = model.encode_image(images_tensor)
                        # Normalize embeddings for open_clip
                        batch_embeddings = batch_embeddings / batch_embeddings.norm(dim=-1, keepdim=True)
                    else:
                        # HuggingFace Transformers processing
                        inputs = processor(images=batch_images, return_tensors="pt", padding=True).to(device)
                        batch_embeddings = model.get_image_features(**inputs)

                    # Handle failed images in batch
                    if len(valid_indices) < len(batch_paths):
                        full_batch = torch.zeros(len(batch_paths), embedding_dim)
                        full_batch[valid_indices] = batch_embeddings.cpu()
                        embeddings.append(full_batch)
                    else:
                        embeddings.append(batch_embeddings.cpu())

                except Exception as e:
                    print(f"\nError processing batch {batch_idx}: {e}")
                    embeddings.append(torch.zeros(len(batch_paths), embedding_dim))

        # Stack and save
        all_embeddings = torch.cat(embeddings, dim=0)
        torch.save(all_embeddings, embeddings_file)
        print(f"Saved {len(all_embeddings)} embeddings to {embeddings_file}")

        # Free GPU memory before loading next model
        del model, processor
        torch.cuda.empty_cache() if device == "cuda" else None


if __name__ == "__main__":
    main()
