"""
Configuration file for Self-Pruning Network experiments.
Modify these parameters to customize the training process.
"""

# ============================================================================
# EXPERIMENT PARAMETERS
# ============================================================================

# Lambda values to test (sparsity regularization strength)
# - 0.0: No pruning (baseline)
# - 0.001: Mild pruning (~25% sparsity) - RECOMMENDED
# - 0.01: Aggressive pruning (~70% sparsity)
LAMBDA_VALUES = [0.0, 0.001, 0.01]

# Number of training epochs per experiment
NUM_EPOCHS = 20

# Early stopping patience (stop if no improvement for N epochs)
EARLY_STOPPING_PATIENCE = 5

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================

# Batch size for training
BATCH_SIZE = 128

# Batch size for evaluation/testing
EVAL_BATCH_SIZE = 128

# Learning rate for Adam optimizer
LEARNING_RATE = 0.001

# Gate threshold (below this, a weight is considered "pruned")
PRUNING_THRESHOLD = 1e-2

# ============================================================================
# NETWORK ARCHITECTURE
# ============================================================================

# Layer dimensions
# Input: 3x32x32 CIFAR-10 images (flattened to 3072)
NETWORK_ARCHITECTURE = {
    "input_features": 3072,
    "hidden_layers": [512, 256, 128],
    "output_features": 10,
}

# ============================================================================
# DATA PARAMETERS
# ============================================================================

# Path where CIFAR-10 will be cached
DATA_PATH = './data'

# Number of worker threads for data loading
NUM_WORKERS = 2

# ============================================================================
# DEVICE AND PRECISION
# ============================================================================

# Device: 'cpu', 'cuda', or 'auto' (auto-detect GPU)
DEVICE = 'auto'

# Data type: 'float32' or 'float64'
DTYPE = 'float32'

# ============================================================================
# OUTPUT AND VISUALIZATION
# ============================================================================

# Save plots after training?
SAVE_PLOTS = True

# Plot DPI (resolution)
PLOT_DPI = 150

# Number of bins for gate distribution histograms
HISTOGRAM_BINS = 100

# ============================================================================
# ADVANCED PARAMETERS
# ============================================================================

# Weight initialization scale
WEIGHT_INIT_SCALE = 1.0

# Gate scores initialization (all ones = start with all connections active)
GATE_INIT_VALUE = 1.0

# Clipping gradients to prevent explosion?
CLIP_GRADIENTS = False
MAX_GRADIENT_NORM = 1.0

# ============================================================================
# DATA NORMALIZATION (CIFAR-10 standard)
# ============================================================================

# Mean and std for CIFAR-10 dataset normalization
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# ============================================================================
# EXPERIMENTAL SETUP
# ============================================================================

# Random seed for reproducibility
RANDOM_SEED = 42

# Run multiple experiments with different seeds?
RUN_MULTIPLE_SEEDS = False
NUM_SEEDS = 3

# ============================================================================
# LOGGING AND DEBUGGING
# ============================================================================

# Verbose output?
VERBOSE = True

# Print metrics every N batches during training
PRINT_INTERVAL = 50

# Save detailed training logs?
SAVE_TRAINING_LOGS = True

# ============================================================================
# RECOMMENDED CONFIGURATIONS
# ============================================================================

"""
QUICK START (Fastest):
  NUM_EPOCHS = 10
  BATCH_SIZE = 256
  LAMBDA_VALUES = [0.0, 0.001]
  Expected time: 10-15 minutes on GPU

BALANCED (Recommended):
  NUM_EPOCHS = 20
  BATCH_SIZE = 128
  LAMBDA_VALUES = [0.0, 0.001, 0.01]
  Expected time: 30-45 minutes on GPU
  
COMPREHENSIVE (Thorough):
  NUM_EPOCHS = 30
  BATCH_SIZE = 64
  LAMBDA_VALUES = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01]
  Expected time: 2-3 hours on GPU

CPU-ONLY:
  BATCH_SIZE = 32
  NUM_EPOCHS = 15
  LAMBDA_VALUES = [0.0, 0.001]
  Expected time: 1-2 hours
"""

# ============================================================================
# HYPERPARAMETER TUNING GUIDE
# ============================================================================

"""
FINDING THE RIGHT LAMBDA:

  If model is too sparse (>80% pruning):
    - Decrease LAMBDA_VALUES to [0.0, 0.0001, 0.0005]
    
  If accuracy drops too much:
    - Use lower lambda: 0.0005 instead of 0.001
    
  If want more aggressive pruning:
    - Increase lambda: 0.01, 0.05, or 0.1
    
  For production deployment:
    - Use λ=0.001 for ~1-2% accuracy loss and ~25% speedup

ADJUSTING FOR YOUR HARDWARE:

  GPU with 4GB VRAM:
    BATCH_SIZE = 64
    
  GPU with 8GB+ VRAM:
    BATCH_SIZE = 256
    
  CPU only:
    BATCH_SIZE = 32
    NUM_EPOCHS = 10 (or fewer)
"""
