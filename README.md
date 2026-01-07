# Visual History Search

An AI-powered visual search streamlit app for exploring and clustering historical image collections using CLIP embeddings and UMAP dimensionality reduction.

## Features

- **Text-to-Image Search**: Find images using natural language descriptions
- **Image-to-Image Search**: Upload an image to find visually similar ones
- **K-Means Clustering**: Automatically group similar images and explore clusters
- **UMAP Visualization**: Interactive 2D visualization of your image collection

## Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (optional, but recommended for faster performance)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/visual-history-search.git
cd visual-history-search
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Prepare your data**
   - Place your images in the `./images` folder
   - Generate embeddings
   - 
4. **Run the app**
```bash
streamlit run streamlit_app_with_clustering.py
```

The app will open in your browser at `http://localhost:8501`

## Project Structure
```
visual-history-search/
├── streamlit_app_with_clustering.py   # Main Streamlit application
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
├── images/                            # Your image collection (not included)
│   ├── photo1.jpg
│   ├── photo2.jpg
│   └── ...
└── embeddings.pt                      # Pre-computed embeddings (generated)
```

## Model Information

This project uses **CLIP (Contrastive Language-Image Pre-training)**:
- Model: `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`
- 1024-dimensional embeddings
- State-of-the-art vision-language model
- Trained on 2 billion image-text pairs

## Troubleshooting

**"Embeddings file not found"**
- Make sure you've run `generate_embeddings.py` first

**"No images found"**
- Check that images are in the `./images` folder
- Verify file extensions (`.jpg`, `.jpeg`, `.png`)

**Out of memory errors**
- Reduce batch size in embedding generation
- Use CPU instead of GPU
- Process images in smaller batches

**Slow UMAP computation**
- Normal for first run (1-2 minutes)
- Subsequent runs use cached results
- Consider reducing dataset size for testing

## License

MIT License - feel free to use for research and commercial purposes

## Acknowledgments

- **OpenAI CLIP**: Vision-language model
- **LAION**: Large-scale model training
- **Streamlit**: Interactive web framework
- **UMAP**: Dimensionality reduction
- **HDBSCAN**: Density-based clustering

## Contact

Questions or suggestions? Open an issue or contact me
