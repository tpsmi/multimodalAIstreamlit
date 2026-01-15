from __future__ import annotations

import glob
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import umap
from PIL import Image
from sklearn.cluster import KMeans
from transformers import CLIPModel, CLIPProcessor

# Set page configuration
st.set_page_config(
    page_title="Visual History Search",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Visual History Image Search")
st.markdown("*Find similar images using AI-powered visual search*")

# ============================================================================
# CONFIGURATION
# ============================================================================

IMAGES_FOLDER = os.getenv("IMAGES_FOLDER", "./images")
EMBEDDINGS_FILE = os.getenv("EMBEDDINGS_FILE", "./embeddings.pt")
MODEL_NAME = os.getenv("CLIP_MODEL", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# IMAGE SIMILARITY SEARCH CLASS
# ============================================================================

class ImageSimilaritySearch:
    def __init__(
        self,
        processor: CLIPProcessor,
        model: CLIPModel,
        device: str,
    ):
        self.processor = processor
        self.model = model
        self.device = device
        self._reference_embeddings_gpu: torch.Tensor | None = None

    def _normalize_embedding(self, embedding: torch.Tensor) -> torch.Tensor:
        """Normalize embedding vectors."""
        return embedding / embedding.norm(dim=-1, keepdim=True)

    def get_embedding(
        self, input_data: str | Image.Image, input_type: str = "text"
    ) -> torch.Tensor:
        """Get embedding for either text or image input."""
        with torch.inference_mode():
            if input_type == "text":
                inputs = self.processor(
                    text=[input_data], return_tensors="pt", padding=True
                ).to(self.device)
                embedding = self.model.get_text_features(**inputs)
            else:  # image
                if isinstance(input_data, str):
                    input_data = Image.open(input_data).convert("RGB")
                inputs = self.processor(images=input_data, return_tensors="pt").to(
                    self.device
                )
                embedding = self.model.get_image_features(**inputs)
        return embedding

    def compute_similarities(
        self, query_embedding: torch.Tensor, reference_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """Compute similarity scores on GPU for speed."""
        # Keep reference embeddings on GPU for fast repeated queries
        if self._reference_embeddings_gpu is None:
            self._reference_embeddings_gpu = reference_embeddings.to(self.device)

        query_gpu = query_embedding.to(self.device)
        query_norm = self._normalize_embedding(query_gpu)
        ref_norm = self._normalize_embedding(self._reference_embeddings_gpu)

        return torch.matmul(ref_norm, query_norm.T).squeeze().cpu()

    def find_similar_items(
        self,
        query: str | Image.Image,
        reference_paths: list[str],
        reference_embeddings: torch.Tensor,
        top_k: int = 5,
        query_type: str = "text",
    ) -> tuple[list[str], list[float]]:
        """Find most similar items to a query (text or image)."""
        query_embedding = self.get_embedding(query, query_type)
        similarities = self.compute_similarities(query_embedding, reference_embeddings)

        top_k_values, top_k_indices = torch.topk(
            similarities, min(top_k, len(reference_paths))
        )
        top_k_paths = [reference_paths[i] for i in top_k_indices]
        top_k_similarities = [sim.item() for sim in top_k_values]

        return top_k_paths, top_k_similarities


# ============================================================================
# INITIALIZATION AND CACHING
# ============================================================================

@st.cache_resource
def load_model_and_processor() -> tuple[CLIPModel, CLIPProcessor, str]:
    """Load CLIP model and processor once at startup."""
    try:
        # Use float16 on GPU for faster inference
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        model = CLIPModel.from_pretrained(MODEL_NAME, torch_dtype=dtype)
        model.to(DEVICE)
        model.eval()
        processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        return model, processor, DEVICE
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()


@st.cache_resource
def load_embeddings_and_paths() -> tuple[torch.Tensor, list[str]]:
    """Load pre-computed embeddings and image paths."""
    if not os.path.exists(EMBEDDINGS_FILE):
        st.error(f"Embeddings file not found: {EMBEDDINGS_FILE}")
        st.stop()

    # Use weights_only=True for security (prevents arbitrary code execution)
    image_embeddings = torch.load(EMBEDDINGS_FILE, map_location=DEVICE, weights_only=True)

    if not os.path.exists(IMAGES_FOLDER):
        st.error(f"Images folder not found: {IMAGES_FOLDER}")
        st.stop()

    image_paths: list[str] = []
    # Case-insensitive extension matching
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]

    for ext in image_extensions:
        image_paths.extend(
            glob.glob(os.path.join(IMAGES_FOLDER, "**", ext), recursive=True)
        )

    # Remove duplicates (from case-insensitive matching) and sort
    image_paths = sorted(set(image_paths))

    if len(image_paths) == 0:
        st.error(f"No images found in {IMAGES_FOLDER}")
        st.stop()

    if len(image_paths) != len(image_embeddings):
        st.warning(
            f"Number of images ({len(image_paths)}) doesn't match embeddings ({len(image_embeddings)})"
        )

    return image_embeddings, image_paths


@st.cache_resource
def compute_umap(_embeddings: torch.Tensor | np.ndarray) -> np.ndarray:
    """Compute UMAP coordinates for embeddings."""
    embeddings_np = (
        _embeddings.cpu().numpy()
        if isinstance(_embeddings, torch.Tensor)
        else _embeddings
    )
    embeddings_norm = embeddings_np / np.linalg.norm(
        embeddings_np, axis=1, keepdims=True
    )

    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        metric="cosine",
        random_state=42,
    )
    return reducer.fit_transform(embeddings_norm)


@st.cache_data
def run_kmeans(_embeddings_np: np.ndarray, num_clusters: int) -> np.ndarray:
    """Run K-Means clustering on normalized embeddings."""
    embeddings_norm = _embeddings_np / np.linalg.norm(
        _embeddings_np, axis=1, keepdims=True
    )
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    return kmeans.fit_predict(embeddings_norm)


# Load models and data
model, processor, device = load_model_and_processor()
image_embeddings, image_paths = load_embeddings_and_paths()

# Initialize searcher
searcher = ImageSimilaritySearch(processor, model, device)

# Display info
st.sidebar.info(
    f"📊 **Dataset Info**\n\n"
    f"• Total images: {len(image_paths)}\n"
    f"• Device: {device.upper()}\n"
    f"• Model: {MODEL_NAME}"
)

# ============================================================================
# MAIN INTERFACE
# ============================================================================

tab1, tab2, tab3 = st.tabs(["🔤 Text Search", "🖼️ Image Search", "🎨 Clustering"])

# ============================================================================
# TAB 1: TEXT SEARCH
# ============================================================================

with tab1:
    st.subheader("🔤 Text-Based Search")
    text_query = st.text_input(
        "Describe what you're looking for:",
        placeholder="e.g., 'people at a protest', 'vintage cars', 'outdoor landscape'",
        label_visibility="collapsed"
    )
    
    top_k = st.slider("Number of results:", min_value=1, max_value=50, value=10, key="text_topk")
    
    if text_query:
        with st.spinner("🔍 Searching..."):
            similar_paths, scores = searcher.find_similar_items(
                text_query,
                image_paths,
                image_embeddings,
                top_k=top_k,
                query_type='text'
            )
        
        st.success(f"Found {len(similar_paths)} results!")
        
        cols = st.columns(min(3, len(similar_paths)))
        
        for idx, (path, score) in enumerate(zip(similar_paths, scores)):
            col = cols[idx % len(cols)]
            with col:
                try:
                    img = Image.open(path).convert("RGB")
                    st.image(img, use_container_width=True)
                    st.caption(f"**Similarity:** {score:.3f}")
                    st.caption(f"*{os.path.basename(path)}*", help=path)
                except Exception as e:
                    st.error(f"Could not load image: {e}")

# ============================================================================
# TAB 2: IMAGE SEARCH
# ============================================================================

with tab2:
    st.subheader("🖼️ Image-Based Search")
    
    uploaded_file = st.file_uploader("Upload an image to find similar ones:", type=['jpg', 'jpeg', 'png'], key="image_upload")
    
    top_k_img = st.slider("Number of results:", min_value=1, max_value=50, value=10, key="image_topk")
    
    if uploaded_file is not None:
        query_image = Image.open(uploaded_file).convert("RGB")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("**Query Image:**")
            st.image(query_image, use_container_width=True)
        
        with col2:
            with st.spinner("Searching for similar images..."):
                # Pass PIL Image directly - no temp file needed
                similar_paths, scores = searcher.find_similar_items(
                    query_image,
                    image_paths,
                    image_embeddings,
                    top_k=top_k_img,
                    query_type="image",
                )
        
        st.success(f"Found {len(similar_paths)} similar images!")
        
        cols = st.columns(min(3, len(similar_paths)))
        
        for idx, (path, score) in enumerate(zip(similar_paths, scores)):
            col = cols[idx % len(cols)]
            with col:
                try:
                    img = Image.open(path).convert("RGB")
                    st.image(img, use_container_width=True)
                    st.caption(f"**Similarity:** {score:.3f}")
                    st.caption(f"*{os.path.basename(path)}*", help=path)
                except Exception as e:
                    st.error(f"Could not load image: {e}")

# ============================================================================
# TAB 3: K-MEANS CLUSTERING
# ============================================================================

with tab3:
    st.subheader("K-Means Clustering & UMAP Visualization")

    # K-means parameters
    col1, col2 = st.columns(2)

    with col1:
        num_clusters = st.slider(
            "Number of clusters (K):",
            min_value=3,
            max_value=50,
            value=10,
            step=1,
        )

    with col2:
        num_samples_per_cluster = st.slider(
            "Images per cluster:",
            min_value=1,
            max_value=10,
            value=4,
            step=1,
        )

    if st.button("Run K-Means Clustering", key="run_kmeans"):
        # Compute UMAP (cached after first run)
        with st.spinner("Computing UMAP coordinates (cached after first run)..."):
            embeddings_2d = compute_umap(image_embeddings)

        # Run K-Means (cached per num_clusters)
        with st.spinner(f"Running K-Means with K={num_clusters}..."):
            embeddings_np = (
                image_embeddings.cpu().numpy()
                if isinstance(image_embeddings, torch.Tensor)
                else image_embeddings
            )
            clusters = run_kmeans(embeddings_np, num_clusters)
        
        # Create UMAP visualization
        st.subheader(f"UMAP Visualization (K={num_clusters})")

        fig, ax = plt.subplots(figsize=(12, 8))
        colors = plt.cm.tab20c(np.linspace(0, 1, max(num_clusters, 20)))

        for cluster_id in range(num_clusters):
            mask = clusters == cluster_id
            ax.scatter(
                embeddings_2d[mask, 0],
                embeddings_2d[mask, 1],
                c=[colors[cluster_id % len(colors)]],
                alpha=0.6,
                s=30,
                label=f"Cluster {cluster_id}",
                edgecolors="none",
            )

        ax.set_title(
            f"K-Means Clustering (K={num_clusters})", fontsize=14, fontweight="bold"
        )
        ax.set_xlabel("UMAP 1", fontsize=11)
        ax.set_ylabel("UMAP 2", fontsize=11)
        ax.grid(True, alpha=0.3)

        if num_clusters <= 15:
            ax.legend(fontsize=9, markerscale=1.5, loc="best")

        st.pyplot(fig, use_container_width=True)

        # Display sample images from each cluster
        st.subheader(f"Sample Images ({num_samples_per_cluster} per cluster)")

        # Use reproducible random sampling
        rng = np.random.default_rng(42)

        for cluster_id in range(num_clusters):
            cluster_indices = np.where(clusters == cluster_id)[0]

            if len(cluster_indices) == 0:
                continue

            # Sample images with reproducible randomness
            sample_indices = rng.choice(
                cluster_indices,
                size=min(num_samples_per_cluster, len(cluster_indices)),
                replace=False,
            )

            # Display cluster header
            st.markdown(f"**Cluster {cluster_id}** ({len(cluster_indices)} images)")

            # Display images in columns
            cols = st.columns(min(num_samples_per_cluster, 4))

            for col_idx, img_idx in enumerate(sample_indices):
                try:
                    with cols[col_idx]:
                        img = Image.open(image_paths[img_idx]).convert("RGB")
                        st.image(img, use_container_width=True)
                        st.caption(
                            os.path.basename(image_paths[img_idx])[:30],
                            help=image_paths[img_idx],
                        )
                except Exception as e:
                    with cols[col_idx]:
                        st.error(f"Error: {e}")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #999;'>"
    "Built with Streamlit & CLIP for Visual History Research"
    "</div>",
    unsafe_allow_html=True
)
