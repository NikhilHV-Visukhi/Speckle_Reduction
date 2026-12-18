import os
import torch

# =====================================================================
# PATHS AND DIRECTORY MANAGEMENT
# =====================================================================
# Corrected to point directly to the directory where 'dataset' resides
PROJECT_BASE_DIR = r"E:\Speckle_reduction_DL"

# Corrected checkpoint path to match your directory structure
CHECKPOINT_DIR = r"E:\Speckle_reduction_DL\checkpoints"

# Configure raw download directories for future sorting
RAW_SOURCE_DIRS = {
    'CAMUS': r"E:\Speckle_reduction_DL\original_downloads\CAMUS",
    'Nerve': r"E:\Speckle_reduction_DL\original_downloads\Nerve",
    'Thyroid': r"E:\Speckle_reduction_DL\original_downloads\Thyroid"
} 

# Ensure directories exist
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# =====================================================================
# HARDWARE CONFIGURATION
# =====================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================================
# PREPROCESSING PARAMETERS
# =====================================================================
IMAGE_SIZE = (256, 256)

# =====================================================================
# FINE-TUNING HYPERPARAMETERS
# =====================================================================
BATCH_SIZE = 16
EPOCHS = 30             # 20 to 30 epochs is the sweet spot for fine-tuning
LEARNING_RATE = 1e-5    # Micro learning rate to keep existing features while sharpening
WEIGHT_DECAY = 1e-5

# =====================================================================
# COMPOSITE LOSS WEIGHTS (ADJUSTED FOR AGGRESSIVE SHARP DENOISING)
# =====================================================================
W_CHARBONNIER = 1.0      # Baseline pixel intensity fidelity
W_SSIM = 1.2             # Increased to enforce strict structural preservation
W_EDGE = 1.8             # Highly increased to aggressively penalize blurred boundaries
W_REG = 0.001            # Decreased significantly to allow deep speckle extraction

CHARBONNIER_EPS = 1e-3