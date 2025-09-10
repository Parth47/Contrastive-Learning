# =============================================================================
# # 1. Project Overview: Contrastive Learning for Image Similarity
# =============================================================================

# This notebook demonstrates the power of contrastive learning to teach a model
# about image similarity. Instead of training a model to classify images into
# predefined categories, we will train it to generate powerful numerical
# representations (embeddings) for images. The goal is to create an embedding
# space where images of the same digit are located close to each other, and
# images of different digits are far apart.
#
# We will use the famous MNIST dataset of handwritten digits.

# =============================================================================
# # 2. Environment Setup
# =============================================================================

# ---
# ### 2.1. Suppress Warnings
# ---
# Clean up the output by ignoring unnecessary warnings.
import warnings
warnings.filterwarnings('ignore')

# ---
# ### 2.2. Install Dependencies
# ---
# Install all required libraries for the project.
# - `pandas`, `matplotlib`, `scikit-image`: For data handling and visualization.
# - `datashader`, `bokeh`, `holoviews`, `colorcet`: For advanced plotting (used by UMAP).
# - `torch`, `accelerate`: Core PyTorch library for building and training neural networks.
# - `scikit-learn`: For machine learning utilities, specifically PCA.
# - `umap-learn`: For UMAP, a powerful dimensionality reduction technique.
# - `tqdm`: For displaying progress bars during training.

%pip install pandas matplotlib datashader bokeh holoviews scikit-image colorcet torch accelerate scikit-learn umap-learn tqdm -q

# =============================================================================
# # 3. Importing Libraries
# =============================================================================

# ---
# ### 3.1. PyTorch & Neural Network Libraries
# ---
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms

# ---
# ### 3.2. Data Manipulation & Visualization Libraries
# ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
from sklearn.decomposition import PCA
import umap
import umap.plot
import plotly.graph_objs as go
import plotly.io as pio
pio.renderers.default = 'iframe' # Set default renderer for Colab/Jupyter

# ---
# ### 3.3. Custom Dataset Class
# ---
# We will use a custom dataset class `MNISTDataset`. This class is crucial for
# contrastive learning as it is responsible for providing triplets:
# 1.  **Anchor**: A base image (e.g., a '7').
# 2.  **Positive**: Another image of the same class (e.g., another '7').
# 3.  **Negative**: An image from a different class (e.g., a '1').
# The class returns (anchor, contrastive_sample, distance_label), where the
# contrastive_sample is either positive or negative. The distance_label is `1.0`
# for a positive pair and `0.0` for a negative pair.
from mnist_dataset import MNISTDataset # Make sure mnist_dataset.py is in the src/ folder

# =============================================================================
# # 4. Data Loading and Preparation
# =============================================================================

# ---
# ### 4.1. Load and Split the Dataset
# ---
# Load the data from the CSV file and split it into a training and a smaller validation set.
data = pd.read_csv('data/train.csv')
val_count = 1000

# Define a standard transformation pipeline for the images.
# - ToPILImage(): Converts the input data (numpy array) to a PIL Image.
# - ToTensor(): Converts the PIL Image to a PyTorch tensor.
# - Normalize(0.5, 0.5): Normalizes the tensor's pixel values to have a mean of 0.5
#   and a standard deviation of 0.5. This scales the pixel values from [0, 1] to [-1, 1],
#   which helps stabilize training.
default_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(0.5, 0.5)
])

# Create dataset instances
dataset = MNISTDataset(data.iloc[:-val_count], default_transform)
val_dataset = MNISTDataset(data.iloc[-val_count:], default_transform)

print(f"Training dataset size: {len(dataset)}")
print(f"Validation dataset size: {len(val_dataset)}")


# ---
# ### 4.2. Setup DataLoaders
# ---
# DataLoaders provide an efficient way to iterate over the dataset in batches.
# - `batch_size`: Number of samples per batch.
# - `shuffle`: Randomly shuffles the data at the beginning of each epoch.
# - `pin_memory`: Speeds up data transfer to the GPU by pinning memory.
# - `num_workers`: Number of subprocesses to use for data loading.
# - `prefetch_factor`: Number of batches to pre-load, further improving performance.
trainLoader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    pin_memory=True,
    num_workers=2,
    prefetch_factor=100
)

valLoader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False, # No need to shuffle validation data
    pin_memory=True,
    num_workers=2,
    prefetch_factor=100
)

# ---
# ### 4.3. Visualize Data Samples
# ---
# It's always a good practice to visualize your data to ensure it's loaded correctly.
# Here, we'll check the anchor images and their corresponding contrastive examples.
# The contrastive example could be either a positive (same digit) or negative (different digit) sample.

def show_images(images, title=''):
    """Helper function to display a row of images."""
    num_images = len(images)
    fig, axes = plt.subplots(1, num_images, figsize=(9, 3))
    for i in range(num_images):
        # Squeeze removes single-dimensional entries from the shape of an array.
        # This is needed because the image tensor has a channel dimension (e.g., 1x28x28).
        img = np.squeeze(images[i])
        axes[i].imshow(img, cmap='gray')
        axes[i].axis('off')
    fig.suptitle(title, fontsize=16)
    plt.show()

# Fetch one batch from the DataLoader to visualize
for batch_idx, (anchor_images, contrastive_images, distances, labels) in enumerate(trainLoader):
    print("Visualizing a batch of data...")
    print(f"Anchor labels: {labels[:4].numpy()}")
    print(f"Distance labels (1=Positive, 0=Negative): {distances[:4].numpy()}")

    # Display the first 4 samples from the batch
    show_images(anchor_images[:4].numpy(), title='Anchor Images')
    show_images(contrastive_images[:4].numpy(), title='Contrastive Samples (+/- Examples)')

    # Break after one batch for demonstration purposes
    break

# =============================================================================
# # 5. Model Architecture and Loss Function
# =============================================================================

# ---
# ### 5.1. Neural Network Architecture (Embedding Generator)
# ---
# We define a Convolutional Neural Network (CNN) that will take an MNIST image
# (1x28x28) and transform it into a 64-dimensional vector (embedding).

class Network(nn.Module):
    def __init__(self):
        super(Network, self).__init__()
        # First convolutional block
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=5), # Output: 32x24x24
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # Output: 32x12x12
            nn.Dropout(0.3)
        )
        # Second convolutional block
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5), # Output: 64x8x8
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # Output: 64x4x4
            nn.Dropout(0.3)
        )
        # Fully connected layers to produce the 64-dimensional embedding
        self.linear1 = nn.Sequential(
            nn.Linear(64 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 64),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        # Flatten the output from the convolutional layers before passing to linear layers
        x = x.view(x.size(0), -1)
        x = self.linear1(x)
        return x

# ---
# ### 5.2. Contrastive Loss Function
# ---
# This loss function is the core of our contrastive learning setup.
# It calculates the cosine similarity between the embeddings of the anchor and
# the contrastive image. It then uses Mean Squared Error (MSE) to push this
# similarity score towards a target `distance` value.
# - For a **positive pair** (same digits), the target `distance` is 1.0.
# - For a **negative pair** (different digits), the target `distance` is 0.0.

class ContrastiveLoss(nn.Module):
    def __init__(self):
        super(ContrastiveLoss, self).__init__()
        self.similarity = nn.CosineSimilarity(dim=-1, eps=1e-7)

    def forward(self, anchor, contrastive, distance):
        # Calculate the cosine similarity score between the two embeddings
        score = self.similarity(anchor, contrastive)
        # Use MSE to compare the score with the target distance (1.0 or 0.0)
        return nn.MSELoss()(score, distance)

# =============================================================================
# # 6. Training Setup
# =============================================================================

# ---
# ### 6.1. Training Configuration
# ---
import os

# Set the device to GPU if available, otherwise CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Instantiate the network, loss function, and optimizer
net = Network().to(device)
loss_function = ContrastiveLoss()
optimizer = optim.Adam(net.parameters(), lr=0.005)

# A learning rate scheduler to decrease the learning rate over time,
# which can help the model converge to a better solution.
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.3)

# Define a directory to save model checkpoints
checkpoint_dir = 'checkpoints/'
if not os.path.exists(checkpoint_dir):
    os.makedirs(checkpoint_dir)


# ---
# ### 6.2. Training Loop
# ---
def train_model(epoch_count=10):
    """Function to train the model."""
    losses = []
    lrs = []
    net.train() # Set the model to training mode

    for epoch in range(epoch_count):
        print(f"--- Epoch {epoch+1}/{epoch_count} ---")
        epoch_loss = 0
        batches = 0
        
        # Store current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        lrs.append(current_lr)
        print(f"Learning Rate: {current_lr}")

        # Iterate over the training data
        for anchor, contrastive, distance, _ in tqdm(trainLoader):
            batches += 1
            
            # Move data to the selected device
            anchor, contrastive, distance = anchor.to(device), contrastive.to(device), distance.to(torch.float32).to(device)

            # 1. Zero the gradients
            optimizer.zero_grad()
            
            # 2. Forward pass: compute embeddings
            anchor_out = net(anchor)
            contrastive_out = net(contrastive)
            
            # 3. Calculate the loss
            loss = loss_function(anchor_out, contrastive_out, distance)
            
            # 4. Backward pass: compute gradients
            loss.backward()
            
            # 5. Update the weights
            optimizer.step()
            
            epoch_loss += loss.item()

        # Calculate and store average loss for the epoch
        avg_epoch_loss = epoch_loss / batches
        losses.append(avg_epoch_loss)
        print(f"Average Epoch Loss: {avg_epoch_loss:.4f}")
        
        # Step the scheduler
        scheduler.step()

        # Save a checkpoint of the model at the end of each epoch
        checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch}.pt')
        torch.save(net.state_dict(), checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")

    return {
        "net": net,
        "losses": losses
    }

# ---
# ### 6.3. Load Pre-trained Model (Optional)
# ---
# For convenience, we provide a function to load a pre-trained model.
# This allows skipping the time-consuming training step.

def load_model_from_checkpoint(path='checkpoints/model_epoch_99.pt'):
    """Loads a pre-trained model state from a checkpoint file."""
    # Ensure the checkpoint file exists
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint file not found at {path}. Please train the model first or download the pre-trained weights.")
        
    checkpoint = torch.load(path, map_location=device)
    model = Network().to(device)
    model.load_state_dict(checkpoint)
    model.eval()  # Set the model to evaluation mode
    print(f"Model loaded from {path}")
    return model

# ---
# ### 6.4. Execute Training or Load Model
# ---
# Set `train` to `True` to train the model from scratch.
# Set `train` to `False` to load the pre-trained weights.
# NOTE: Training can take a significant amount of time.

train = False

if train:
    training_result = train_model(epoch_count=10) # You can increase epoch_count for better results
    model = training_result["net"]
else:
    # Ensure you have the 'model_epoch_99.pt' file in the 'checkpoints/' directory
    model = load_model_from_checkpoint()

# ---
# ### 6.5. Visualize Loss Curve
# ---
from IPython.display import Image, display

if train:
    print("Displaying loss curve from the recent training session:")
    plt.figure(figsize=(10, 5))
    plt.plot(training_result["losses"])
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.grid(True)
    plt.show()
else:
    print("Displaying a pre-saved loss curve from the loaded model's training:")
    # Ensure you have the 'loss-curve.png' in the 'images/' directory
    if os.path.exists("images/loss-curve.png"):
        display(Image(filename="images/loss-curve.png", height=400))
    else:
        print("Pre-saved loss curve image not found.")

# =============================================================================
# # 7. Visualizing the Learned Embedding Space
# =============================================================================
# Now for the most exciting part! Let's see if our model has learned to create
# meaningful clusters in the 64-dimensional embedding space. Since we cannot
# visualize 64 dimensions directly, we will use dimensionality reduction
# techniques (PCA and UMAP) to project the data into 2D and 3D.

# ---
# ### 7.1. Generate Embeddings for the Training Set
# ---
# We will pass the entire training set through our trained model to get the
# 64D embeddings for each image.

print("Generating embeddings for the training dataset...")
encoded_data = []
labels = []
model.eval() # Set model to evaluation mode

with torch.no_grad(): # Disable gradient calculations for inference
    for anchor, _, _, label in tqdm(trainLoader):
        output = model(anchor.to(device))
        encoded_data.extend(output.cpu().numpy())
        labels.extend(label.cpu().numpy())

encoded_data = np.array(encoded_data)
labels = np.array(labels)
print(f"Generated {encoded_data.shape[0]} embeddings of dimension {encoded_data.shape[1]}.")

# ---
# ### 7.2. Dimensionality Reduction
# ---
# We apply PCA to reduce the embeddings from 64D to 3D.
print("Applying PCA to reduce dimensionality from 64D to 3D...")
pca = PCA(n_components=3)
encoded_data_3d = pca.fit_transform(encoded_data)

# ---
# ### 7.3. Interactive 3D Scatter Plot (with PCA)
# ---
# Visualize the 3D embeddings. If the training was successful, you should see
# distinct clusters of colors, where each color corresponds to a digit.
print("Generating interactive 3D scatter plot...")
scatter = go.Scatter3d(
    x=encoded_data_3d[:, 0],
    y=encoded_data_3d[:, 1],
    z=encoded_data_3d[:, 2],
    mode='markers',
    marker=dict(size=3, color=labels, colorscale='Viridis', opacity=0.8),
    text=labels,
    hoverinfo='text',
)

layout = go.Layout(
    title="3D Scatter Plot of MNIST Embeddings (PCA-reduced)",
    scene=dict(xaxis=dict(title="PC1"), yaxis=dict(title="PC2"), zaxis=dict(title="PC3")),
    width=900, height=700
)

fig = go.Figure(data=[scatter], layout=layout)
fig.show()


# ---
# ### 7.4. 2D Scatter Plot (with UMAP)
# ---
# UMAP is often better at preserving the local structure of the data than PCA.
# We first try it with the `cosine` metric, which aligns with our loss function's
# use of cosine similarity.
print("Applying UMAP (cosine metric) to reduce dimensionality to 2D...")
mapper_cosine = umap.UMAP(random_state=42, metric='cosine').fit(encoded_data)
umap.plot.points(mapper_cosine, labels=labels, theme='fire')
plt.title("2D UMAP Visualization (Cosine Metric)")
plt.show()

# Now we try UMAP with the default `euclidean` metric for comparison.
print("Applying UMAP (euclidean metric) to reduce dimensionality to 2D...")
mapper_euclidean = umap.UMAP(random_state=42, metric='euclidean').fit(encoded_data)
umap.plot.points(mapper_euclidean, labels=labels, theme='fire')
plt.title("2D UMAP Visualization (Euclidean Metric)")
plt.show()

# ---
# ### 7.5. Training Animation (Optional)
# ---
# The following cell displays a pre-recorded video showing how the UMAP
# embedding space evolves during a 100-epoch training run. It's a fantastic
# way to visualize the learning process.

from IPython.display import Video
# Ensure you have 'contrastive_Training_100.mp4' in your project directory
if os.path.exists("contrastive_Training_100.mp4"):
    print("Displaying training animation:")
    display(Video("contrastive_Training_100.mp4", height=500))
else:
    print("Training animation video not found.")