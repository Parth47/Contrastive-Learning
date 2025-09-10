# Contrastive Learning for Image Similarity with MNIST

![UMAP Visualization](images/umap_visualization.png) ## 📝 Overview

This project demonstrates the power of **Contrastive Learning** to build a robust image similarity model. Instead of traditional classification, this model learns to generate powerful 64-dimensional **embeddings** for images of handwritten digits. The core idea is to create an embedding space where similar images (e.g., two different '7's) are pulled together, while dissimilar images (e.g., a '7' and a '1') are pushed apart.

The model is built using a **PyTorch-based CNN** and trained on the **MNIST dataset**. The effectiveness of the learned embeddings is showcased through interactive 3D and 2D visualizations using dimensionality reduction techniques like **PCA** and **UMAP**, which reveal clear, well-defined clusters for each digit.

## ✨ Key Features

-   **Model**: Siamese-like CNN architecture implemented in PyTorch.
-   **Loss Function**: Custom contrastive loss using **Cosine Similarity** and **Mean Squared Error (MSE)**.
-   **Data Handling**: Custom `Dataset` class to provide anchor, positive, and negative image pairs.
-   **Visualization**: Interactive 3D plots with Plotly and 2D plots with UMAP to explore the high-dimensional embedding space.
-   **Training**: Includes scripts for both training from scratch and loading a pre-trained model checkpoint.

## 🛠️ Tech Stack

-   **Framework**: PyTorch
-   **Libraries**: NumPy, Pandas, Scikit-learn, Matplotlib, Plotly, UMAP

## 🚀 Getting Started

### Prerequisites

-   Python 3.8+
-   Conda or a virtual environment manager

### Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/contrastive-learning-mnist.git](https://github.com/your-username/contrastive-learning-mnist.git)
    cd contrastive-learning-mnist
    ```

2.  **Create and activate a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### Running the Notebook

All the code, analysis, and visualizations are in a single Jupyter Notebook.

1.  **Launch Jupyter:**
    ```bash
    jupyter notebook
    ```
2.  Navigate to `notebooks/` and open `Contrastive_Learning.ipynb`.
3.  You can run the cells sequentially. By default, the notebook is set to load a pre-trained model for quick results. To train the model yourself, simply change the `train` variable to `True` in the "Execute Training or Load Model" section.

## 📊 Results

The model successfully learns to group images of the same digit into tight, distinct clusters in the embedding space. This is clearly visible in the UMAP visualization, which shows excellent separation between the 10 digit classes. This demonstrates that contrastive learning is a powerful technique for learning meaningful data representations without relying on explicit class labels for classification.

## 🙏 Acknowledgements

This project is a practical implementation of concepts from self-supervised and contrastive learning literature.