import os
import argparse
import yaml
import logging
import sys
import time
import pandas as pd
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.cuda.amp import GradScaler, autocast
import wandb
import copy
# Try to import cupy for checking availability
try:
    import cupy
    cupy_available = True
except ImportError:
    cupy_available = False

from dataset.dataloaders_rnn import get_dataset
from dataset.transforms import data_transform
from models.spiking_rnn_models import SpikingRNNModel_Custom
from utils.loss_rnn import C2Loss_RNN, gradient_centralization, MAE
# from utils.label_encoding import create_latin_square_label_encodings, compute_cosine_similarity_accuracy, compute_spatial_softmax_cross_entropy_loss

# Import SpikingJelly functional for reset_net
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'spikingjelly'))
from spikingjelly.activation_based import functional

# Set up logging with file output only (no terminal output for detailed logs)
log_dir = 'logs/spiking_mlp'
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f'spiking_bsd_mlp_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')

# File logger for detailed logs
file_logger = logging.getLogger('file_logger')
file_logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(log_file)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
file_logger.addHandler(file_handler)

# Console logger for important messages only
console_logger = logging.getLogger('console_logger')
console_logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter('%(message)s'))
console_logger.addHandler(console_handler)

logger = file_logger  # Use file logger for detailed logs
info = console_logger.info  # Use console logger for important info

# Argument Parser
parser = argparse.ArgumentParser(description='Spiking BSD Training')
parser.add_argument('--yaml', type=str, default="./yaml/spiking_rnn/spiking_rnn.yaml", help='Path to the YAML configuration file')

args, _ = parser.parse_known_args()

# Load YAML config if provided
if hasattr(args, 'yaml') and args.yaml:
    with open(args.yaml, 'r') as file:
        yaml_config = yaml.safe_load(file)
    
    # Set arguments from YAML configuration
    if 'method' in yaml_config:
        for key, value in yaml_config['method'].items():
            setattr(args, key, value)
    if 'dataset' in yaml_config:
        for key, value in yaml_config['dataset'].items():
            setattr(args, key, value)
    if 'training' in yaml_config:
        for key, value in yaml_config['training'].items():
            setattr(args, key, value)
    if 'scheduler' in yaml_config:
        for key, value in yaml_config['scheduler'].items():
            setattr(args, key, value)
    if 'early_stopping' in yaml_config:
        for key, value in yaml_config['early_stopping'].items():
            setattr(args, key, value)
    if 'spiking' in yaml_config:
        for key, value in yaml_config['spiking'].items():
            setattr(args, key, value)
    if 'wandb' in yaml_config:
        for key, value in yaml_config['wandb'].items():
            setattr(args, key, value)
    if 'architecture' in yaml_config:
        for key, value in yaml_config['architecture'].items():
            setattr(args, key, value)
    if 'augmentation' in yaml_config:
        for key, value in yaml_config['augmentation'].items():
            setattr(args, key, value)
    if 'label_encoding' in yaml_config:
        for key, value in yaml_config['label_encoding'].items():
            setattr(args, key, value)
    if 'three_term_loss' in yaml_config:
        for key, value in yaml_config['three_term_loss'].items():
            setattr(args, key, value)
    if 'label_encoding' in yaml_config:
        for key, value in yaml_config['label_encoding'].items():
            setattr(args, key, value)
logger.info(f"Spiking RNN Configuration: {args}")

def log_gradients(model, logger, step):
    """Log gradient magnitudes for forward and backward networks by layer"""
    return 
    if hasattr(model, 'layers'):
        # Log forward network gradients by layer
        logger.info(f"Step {step} - Forward Network Gradients by Layer:")
        for layer_idx, layer in enumerate(model.layers):
            layer_grads = {}
            
            # Forward layer gradients (Linear layer weights/bias)
            for param_name, param in layer.forward_layer.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.data.norm().item()
                    layer_grads[f'linear_{param_name}'] = {
                        'norm': grad_norm, 'shape': list(param.shape), 'mean': param.grad.data.mean().item()
                    }
                else:
                    layer_grads[f'linear_{param_name}'] = {'norm': 0.0, 'shape': list(param.shape), 'grad_is_none': True}
            
            # Forward LIF gradients (if any)
            for param_name, param in layer.forward_lif.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.data.norm().item()
                    layer_grads[f'lif_{param_name}'] = {
                        'norm': grad_norm, 'shape': list(param.shape), 'mean': param.grad.data.mean().item()
                    }
                else:
                    layer_grads[f'lif_{param_name}'] = {'norm': 0.0, 'shape': list(param.shape), 'grad_is_none': True}
            
            logger.info(f"  Layer {layer_idx} Forward ({layer.forward_layer.in_features}->{layer.forward_layer.out_features}): {layer_grads}")
        
        # Log backward network gradients by layer  
        logger.info(f"Step {step} - Backward Network Gradients by Layer:")
        for layer_idx, layer in enumerate(model.layers):
            layer_grads = {}
            
            # Backward layer gradients (Linear layer weights/bias)
            for param_name, param in layer.backward_layer.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.data.norm().item()
                    layer_grads[f'linear_{param_name}'] = {
                        'norm': grad_norm, 'shape': list(param.shape), 'mean': param.grad.data.mean().item()
                    }
                else:
                    layer_grads[f'linear_{param_name}'] = {'norm': 0.0, 'shape': list(param.shape), 'grad_is_none': True}
            
            # Backward LIF gradients (if any)
            for param_name, param in layer.backward_lif.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.data.norm().item()
                    layer_grads[f'lif_{param_name}'] = {
                        'norm': grad_norm, 'shape': list(param.shape), 'mean': param.grad.data.mean().item()
                    }
                else:
                    layer_grads[f'lif_{param_name}'] = {'norm': 0.0, 'shape': list(param.shape), 'grad_is_none': True}
            
            logger.info(f"  Layer {layer_idx} Backward ({layer.backward_layer.in_features}->{layer.backward_layer.out_features}): {layer_grads}")
    else:
        # Fallback for non-custom models
        logger.info(f"Step {step} - Forward Gradients: {[param.grad.norm().item() if param.grad is not None else 0.0 for param in model.forward_params]}")
        logger.info(f"Step {step} - Backward Gradients: {[param.grad.norm().item() if param.grad is not None else 0.0 for param in model.backward_params]}")
    
    return None, None

def calculate_accuracy(predictions, targets):
    """
    Calculate accuracy for text classification (character-level prediction)
    Args:
        predictions: [batch, seq_len, vocab_size] - model predictions (logits)
        targets: [batch, seq_len, vocab_size] - one-hot encoded targets
    Returns:
        accuracy: float - character-level accuracy
    """
    # Get predicted classes: argmax over vocab dimension
    pred_classes = torch.argmax(predictions, dim=-1)  # [batch, seq_len]
    
    # Get target classes from one-hot encoding
    target_classes = torch.argmax(targets, dim=-1)  # [batch, seq_len]
    
    # Calculate accuracy
    correct = (pred_classes == target_classes).float()
    accuracy = correct.mean().item()
    
    return accuracy

def compute_metrics(final_output, target, dataset_name):
    """
    Compute appropriate metrics based on dataset type
    Args:
        final_output: model predictions
        target: ground truth targets
        dataset_name: name of the dataset
    Returns:
        metric_value: computed metric value
        metric_name: name of the metric ("accuracy" for text, "mse" for numerical)
        is_text: boolean indicating if this is a text dataset
    """
    is_text = dataset_name.lower() == 'harry_potter'
    
    if is_text:
        # For text data: compute accuracy
        accuracy = calculate_accuracy(final_output, target.to(final_output.device))
        return accuracy, "accuracy", True
    else:
        # For numerical data: compute MSE (keep existing logic)
        mse = torch.mean((final_output - target.to(final_output.device)) ** 2)
        return mse.item(), "mse", False

def log_activations(activations, signals, logger, step):
    """Log activation statistics to check if they are in 0-1 range"""
    return
    logger.info(f"Step {step} - Activation Statistics:")
    
    # Log forward activations
    for i, act in enumerate(activations):
        if act is not None and isinstance(act, torch.Tensor):
            min_val = act.min().item()
            max_val = act.max().item() 
            mean_val = act.mean().item()
            std_val = act.std().item()
            sparsity = (act == 0).float().mean().item()  # Proportion of zeros
            firing_rate = (act > 0).float().mean().item()  # Firing rate for LIF neurons
            logger.info(f"  Forward Act[{i}] - Shape: {act.shape}, Min: {min_val:.4f}, Max: {max_val:.4f}, Mean: {mean_val:.4f}, Std: {std_val:.4f}")
            logger.info(f"    Sparsity: {sparsity:.4f}, Firing Rate: {firing_rate:.4f} ({firing_rate*100:.2f}%)")
    
    # Log backward signals
    for i, sig in enumerate(signals):
        if sig is not None and isinstance(sig, torch.Tensor):
            min_val = sig.min().item()
            max_val = sig.max().item()
            mean_val = sig.mean().item() 
            std_val = sig.std().item()
            sparsity = (sig == 0).float().mean().item()  # Proportion of zeros
            firing_rate = (sig > 0).float().mean().item()  # Firing rate for LIF neurons
            logger.info(f"  Backward Sig[{i}] - Shape: {sig.shape}, Min: {min_val:.4f}, Max: {max_val:.4f}, Mean: {mean_val:.4f}, Std: {std_val:.4f}")
            logger.info(f"    Sparsity: {sparsity:.4f}, Firing Rate: {firing_rate:.4f} ({firing_rate*100:.2f}%)")
    
    # Log detailed LIF firing rates for each layer
    logger.info(f"Step {step} - Detailed LIF Firing Rate Analysis:")
    for i, act in enumerate(activations):
        if act is not None and isinstance(act, torch.Tensor) and len(act.shape) >= 3:  # Has time dimension
            # Calculate firing rate per time step
            time_firing_rates = []
            for t in range(act.shape[0]):  # For each time step
                t_firing_rate = (act[t] > 0).float().mean().item()
                time_firing_rates.append(t_firing_rate)
            
            avg_time_firing = sum(time_firing_rates) / len(time_firing_rates)
            logger.info(f"  Forward Layer {i}: Per-timestep firing rates: {[f'{rate:.3f}' for rate in time_firing_rates]}")
            logger.info(f"  Forward Layer {i}: Average firing rate across time: {avg_time_firing:.4f} ({avg_time_firing*100:.2f}%)")
    
    for i, sig in enumerate(signals):
        if sig is not None and isinstance(sig, torch.Tensor) and len(sig.shape) >= 3:  # Has time dimension
            # Calculate firing rate per time step
            time_firing_rates = []
            for t in range(sig.shape[0]):  # For each time step
                t_firing_rate = (sig[t] > 0).float().mean().item()
                time_firing_rates.append(t_firing_rate)
            
            avg_time_firing = sum(time_firing_rates) / len(time_firing_rates)
            logger.info(f"  Backward Layer {i}: Per-timestep firing rates: {[f'{rate:.3f}' for rate in time_firing_rates]}")
            logger.info(f"  Backward Layer {i}: Average firing rate across time: {avg_time_firing:.4f} ({avg_time_firing*100:.2f}%)")

def print_progress(epoch, batch_idx, total_batches, loss, elapsed_time):
    """Print real-time training progress to terminal"""
    progress = (batch_idx + 1) / total_batches * 100
    eta = elapsed_time / (batch_idx + 1) * (total_batches - batch_idx - 1)
    
    # Create progress bar
    bar_length = 30
    filled_length = int(bar_length * (batch_idx + 1) // total_batches)
    bar = '█' * filled_length + '-' * (bar_length - filled_length)
    
    # Print with carriage return to overwrite line (no accuracy for speed optimization)
    print(f'\rEpoch {epoch}: [{bar}] {progress:.1f}% | Batch {batch_idx+1}/{total_batches} | Loss: {loss:.4f} | ETA: {eta:.0f}s', end='', flush=True)

# Set seed for reproducibility
torch.manual_seed(args.seed)
np.random.seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

# Set up device and data
args.device = device = torch.device("cpu") if not torch.cuda.is_available() else torch.device("cuda")

# Validate backend choice
if args.backend == 'cupy':
    if not torch.cuda.is_available():
        logger.warning("CUDA not available, switching to torch backend")
        args.backend = 'torch'
    elif not cupy_available:
        logger.warning("CuPy not installed, switching to torch backend")
        args.backend = 'torch'
    else:
        logger.info("Using CuPy backend for acceleration")

# Set up AMP scaler if using cupy backend with AMP
scaler = GradScaler() if (args.backend == 'cupy' and args.amp and torch.cuda.is_available()) else None
if scaler:
    logger.info("Using Automatic Mixed Precision")


# read data from csv
train_loader, val_loader = get_dataset(args)

# Get access to the dataset
train_dataset = train_loader.dataset

# Set input/output sizes based on dataset structure
input_size = train_dataset.dataset.num_features  # Number of input features
if args.dataset == "harry_potter":
    output_size = input_size
else:
    output_size = 1  # OT column (1D target)
hidden_size = args.hidden_size

model = SpikingRNNModel_Custom(args,input_size = input_size,hidden_size = hidden_size,output_size = output_size).to(args.device)

# Define optimizers based on config
optimizer_type = args.optimizer

if optimizer_type == 'AdamW':
    forward_optimizer = optim.AdamW(model.forward_params, lr=args.lr_F, weight_decay=args.wd_F)
    backward_optimizer = optim.AdamW(model.backward_params, lr=args.lr_B, weight_decay=args.wd_B)
elif optimizer_type == 'Adam':
    forward_optimizer = optim.Adam(model.forward_params, lr=args.lr_F, weight_decay=args.wd_F)
    backward_optimizer = optim.Adam(model.backward_params, lr=args.lr_B, weight_decay=args.wd_B)
else:  # Default to SGD
    forward_optimizer = optim.SGD(model.forward_params, lr=args.lr_F, momentum=args.mmt_F, weight_decay=args.wd_F)
    backward_optimizer = optim.SGD(model.backward_params, lr=args.lr_B, momentum=args.mmt_B, weight_decay=args.wd_B)

# Create learning rate schedulers
forward_scheduler = None
backward_scheduler = None

if args.lr_scheduler == 'step':
    forward_scheduler = StepLR(forward_optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)
    backward_scheduler = StepLR(backward_optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)
    logger.info(f"Using StepLR scheduler: step_size={args.lr_step_size}, gamma={args.lr_gamma}")
elif args.lr_scheduler == 'cosine' and args.tmax != 0:
    T_max = args.tmax if args.tmax != 0 else args.epochs
    forward_scheduler = CosineAnnealingLR(forward_optimizer, T_max=T_max, eta_min=args.eta_min)
    backward_scheduler = CosineAnnealingLR(backward_optimizer, T_max=T_max, eta_min=args.eta_min)
    logger.info(f"Using CosineAnnealingLR scheduler: T_max={T_max}, eta_min={args.eta_min}")
else:
    logger.info("No learning rate scheduler used")

# Define loss function
criterion = C2Loss_RNN(args)
CELoss = nn.CrossEntropyLoss()

# Set up wandb
if args.use_wandb:
    run_name = args.wandb_name if args.wandb_name else f"{args.dataset}_{args.method}_spiking_T{args.time_steps}_tau{args.tau}_vth{args.v_threshold_forward}"
    wandb.init(project=args.wandb_project, name=run_name, config=args, tags=args.wandb_tags if hasattr(args, 'wandb_tags') else [])
    wandb.config.update({
        'input_size': input_size,
        'output_size': output_size,
        'hidden_size': hidden_size,
        'total_samples': len(train_loader.dataset),
        'train_batches': len(train_loader),
        'val_batches': len(val_loader)
    })

# Training loop
best_val_loss = np.inf
args.train_steps = 0

# Early stopping setup
early_stopping_counter = 0
best_val_loss_for_patience = np.inf

logger.info(f"Starting Spiking BSD Training...")
logger.info(f"Model: {type(model).__name__}")
if hasattr(model, 'layer_sizes'):
    logger.info(f"Network architecture: {model.hidden_size}")
logger.info(f"Backend: {args.backend}")
logger.info(f"Time steps: {args.time_steps}, Tau: {args.tau}, V_threshold_forward: {args.v_threshold_forward}, V_threshold_backward: {args.v_threshold_backward}")
logger.info(f"Loss type: {args.loss_type}")
# All augmentation and label encoding settings are loaded from YAML

# Log weight initialization settings
if args.weight_init == 'normal':
    logger.info(f"Weight initialization: Normal distribution (mean={args.init_mean}, std={args.init_std})")
elif args.weight_init == 'xavier':
    logger.info("Weight initialization: Xavier/Glorot uniform")
elif args.weight_init == 'kaiming':
    logger.info("Weight initialization: Kaiming/He uniform (ReLU optimized)")
else:
    logger.info("Weight initialization: SpikingJelly default (typically Kaiming)")
label_encoding_status = f"Label encoding: {'Enabled' if args.use_label_encoding else 'Disabled (using one-hot)'}"
if args.use_label_encoding:
    label_encoding_status += f" (Dim: {args.encoding_dim}, Sparsity: {args.encoding_sparsity})"
logger.info(label_encoding_status)
if scaler:
    logger.info(f"Using AMP with {args.backend} backend")

def run(model,criterion,data_fw,data_bw):
    # Forward pass through spiking networks
    all_outputs, activations = model(data_fw.to(args.device), detach_grad=True,act=True)
    # Backward pass through spiking networks (use batch one-hot encoding)
    all_reconstructions, signals = model.reverse(data_bw.to(args.device), detach_grad=True,act=True)
    # Process tensors for BSD loss
    target = data_bw.permute(1,0,2)
    activations = torch.stack(activations,dim=0)
    activations = torch.mean(activations,dim=1)
    signals = torch.stack(signals,dim=0)
    signals = torch.mean(signals,dim=1)
    all_outputs = torch.stack(all_outputs,dim = 0)
    final_output = torch.mean(all_outputs, dim=1)
    loss, target_loss, mae = criterion(activations, signals,final_output,target,method="local", 
                                current_epoch=args.epoch, total_epochs=args.epochs)
    # Get final output for accuracy calculation
    final_output = final_output.permute(1,0,2)
    return loss,target_loss,final_output,activations,signals,mae


for args.epoch in range(args.epochs):
    
    # Training loop
    model.train()
    train_loss, train_counter = 0, 0
    train_mse = 0
    train_mae = 0
    epoch_start_time = time.time()
    total_batches = len(train_loader)
    epoch_activations, epoch_signals = None, None  # Initialize for logging
    
    for batch_idx, (data, target) in enumerate(train_loader):
        batch_start_time = time.time()
        # Use autocast for mixed precision if scaler is available
        with autocast(enabled=(scaler is not None)):
            if args.method == "BSD":
                loss,target_loss,final_output,activations,signals,mae = run(model,criterion,data,target)
        # del target_loss
        # del final_output
        # del activations
        # del signals
        # Apply warmup if specified
        if args.warmup > 0 and args.train_steps < args.warmup:
            loss *= (args.train_steps + 1) / args.warmup

        # Backward pass and optimization
        forward_optimizer.zero_grad()
        backward_optimizer.zero_grad()
        
        if scaler is not None:
            # Scaled backward pass for AMP
            scaler.scale(loss).backward()
            # Store activations for end-of-epoch logging (first batch)
            if batch_idx == 0:
                epoch_activations = activations.detach()
                epoch_signals = signals.detach()
            
            # Unscale for gradient processing
            scaler.unscale_(forward_optimizer)
            scaler.unscale_(backward_optimizer)
            
            # Log gradients at end of epoch (last batch)
            if batch_idx == len(train_loader) - 1:
                log_gradients(model, logger, args.epoch)
            
            if args.GradC == 1:
                gradient_centralization(model)
            if args.grad_clip_F != 0:
                torch.nn.utils.clip_grad_norm_(model.forward_params, args.grad_clip_F)
            if args.grad_clip_B != 0:
                torch.nn.utils.clip_grad_norm_(model.backward_params, args.grad_clip_B)
                
            scaler.step(forward_optimizer)
            scaler.step(backward_optimizer)
            scaler.update()
        else:
            # Normal backward pass
            loss.backward()
            
            # Store activations for end-of-epoch logging (first batch)
            if batch_idx == 0:
                epoch_activations = activations
                epoch_signals = signals
            
            # Log gradients at end of epoch (last batch)
            if batch_idx == len(train_loader) - 1:
                log_gradients(model, logger, args.epoch)
            
            if args.GradC == 1:
                gradient_centralization(model)
            if args.grad_clip_F != 0:
                torch.nn.utils.clip_grad_norm_(model.forward_params, args.grad_clip_F)
            if args.grad_clip_B != 0:
                torch.nn.utils.clip_grad_norm_(model.backward_params, args.grad_clip_B)
                
            forward_optimizer.step()
            backward_optimizer.step()
        
        train_loss += loss.item() # divide by sequence length
        train_counter += 1
        args.train_steps += 1
        
        # Calculate elapsed time for this batch and total elapsed time
        batch_time = time.time() - batch_start_time
        elapsed_time = time.time() - epoch_start_time
        
        # Print real-time progress (updates same line)
        print_progress(args.epoch, batch_idx, total_batches, target_loss, elapsed_time)
        
        # Reset network state after each batch (SpikingJelly best practice)
        functional.reset_net(model)

    # Compute training accuracy every epoch for complete tracking
    logger.info("Computing training accuracy (sampled)...")
    model.eval()
    train_mse = 0
    train_sample_count = 0
    
    with torch.no_grad():
        for data, target in train_loader:
            loss, target_loss, all_outputs,activations,signals,mae = run(model,criterion,data,target)
            
            # Calculate metrics based on dataset type
            metric_value, metric_name, is_text = compute_metrics(all_outputs, target, args.dataset)
            if is_text:
                train_mse += metric_value  # Store accuracy in train_mse for compatibility
                train_mae += 0  # No MAE for text data
            else:
                train_mse += target_loss.item()
                train_mae += mae
            train_sample_count += 1
            functional.reset_net(model)
            if(train_sample_count >= 1000): break

    train_mse_avg = train_mse / train_sample_count
    train_mae_avg = train_mae / train_sample_count
    model.train()
    
    # Update learning rate schedulers
    if forward_scheduler is not None:
        forward_scheduler.step()
    if backward_scheduler is not None:
        backward_scheduler.step()

    # Validation loop
    model.eval()
    val_loss, val_counter = 0, 0
    val_mse = 0
    val_mae = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            # BSD validation logic: same as training - use label encoding or one-hot
            # Create backward network input: label encoding or one-hot
            if args.method == "BSD":
                loss, target_loss, final_output,activations,signals,mae = run(model,criterion,data,target)
            val_counter += 1
            
            # Calculate metrics based on dataset type
            metric_value, metric_name, is_text = compute_metrics(final_output, target, args.dataset)
            if is_text:
                val_mse += metric_value  # Store accuracy in val_mse for compatibility
                val_mae += 0  # No MAE for text data
            else:
                val_mse += target_loss.item()
                val_mae += mae
            val_loss += loss.item()
            # Reset network state after each validation batch
            functional.reset_net(model)

    # Print newline after progress bar
    print()  # Move to next line after progress bar
    
    # Log activations at end of epoch
    if epoch_activations is not None and epoch_signals is not None:
        log_activations(epoch_activations, epoch_signals, logger, args.epoch)
    
    # Log detailed gradient statistics at end of epoch
    forward_grad_norms = []
    backward_grad_norms = []
    forward_zero_grad_count = 0
    backward_zero_grad_count = 0
    
    for i, param in enumerate(model.forward_params):
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            forward_grad_norms.append(grad_norm)
            if grad_norm == 0.0:
                forward_zero_grad_count += 1
        else:
            logger.info(f"  Forward param {i}: No gradient")
            forward_zero_grad_count += 1
    
    for i, param in enumerate(model.backward_params):
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            backward_grad_norms.append(grad_norm)
            if grad_norm == 0.0:
                backward_zero_grad_count += 1
        else:
            logger.info(f"  Backward param {i}: No gradient")
            backward_zero_grad_count += 1
    
    logger.info(f"Epoch {args.epoch} - Gradient Flow Analysis:")
    if forward_grad_norms:
        logger.info(f"  Forward gradients: {len(forward_grad_norms)} params, {forward_zero_grad_count} zero/None")
        if any(g > 0 for g in forward_grad_norms):
            non_zero_grads = [g for g in forward_grad_norms if g > 0]
            logger.info(f"    Non-zero: Mean={sum(non_zero_grads)/len(non_zero_grads):.6f}, Max={max(non_zero_grads):.6f}, Min={min(non_zero_grads):.6f}")
        else:
            logger.info(f"    ⚠️  ALL FORWARD GRADIENTS ARE ZERO!")
    
    if backward_grad_norms:
        logger.info(f"  Backward gradients: {len(backward_grad_norms)} params, {backward_zero_grad_count} zero/None")
        if any(g > 0 for g in backward_grad_norms):
            non_zero_grads = [g for g in backward_grad_norms if g > 0]
            logger.info(f"    Non-zero: Mean={sum(non_zero_grads)/len(non_zero_grads):.6f}, Max={max(non_zero_grads):.6f}, Min={min(non_zero_grads):.6f}")
        else:
            logger.info(f"    ⚠️  ALL BACKWARD GRADIENTS ARE ZERO!")
    
    # Calculate loss averages first
    train_loss_avg = train_loss / train_counter
    val_loss_avg = val_loss / val_counter
    val_mse_avg = val_mse / val_counter
    val_mae_avg = val_mae / val_counter
    # train_acc_avg already computed above
    
    # Check if loss is contributing to gradients
    logger.info(f"  Training loss this epoch: {train_loss_avg:.6f}")
    if train_loss_avg == 0.0:
        logger.info(f"    ⚠️  TRAINING LOSS IS ZERO - THIS MAY CAUSE GRADIENT ISSUES!")
    
    # Print epoch summary
    lr_info = ""
    if forward_scheduler is not None or backward_scheduler is not None:
        current_lr_F = forward_optimizer.param_groups[0]['lr']
        current_lr_B = backward_optimizer.param_groups[0]['lr']
        lr_info = f" | LR_F: {current_lr_F:.2e} | LR_B: {current_lr_B:.2e}"
    
    # Display epoch summary with all metrics (adapt based on dataset type)
    is_text_dataset = args.dataset.lower() == 'harry_potter'
    
    if is_text_dataset:
        # For text datasets: show accuracy
        info(f"Epoch {args.epoch} | Train Acc: {train_mse_avg:.4f} | Val Acc: {val_mse_avg:.4f} | Train Loss: {train_loss_avg:.4f} | Val Loss: {val_loss_avg:.4f}{lr_info}")
        logger.info(f"Epoch {args.epoch} | Train Loss: {train_loss_avg:.4f} | Train Acc: {train_mse_avg:.4f} | Val Loss: {val_loss_avg:.4f} | Val Acc: {val_mse_avg:.4f}{lr_info}")
    else:
        # For numerical datasets: show MSE and MAE
        info(f"Epoch {args.epoch} | Train MSE: {train_mse_avg:.4f} | Train MAE: {train_mae_avg:.4f} | Val MSE: {val_mse_avg:.4f} | Val MAE: {val_mae_avg:.4f} | Train Loss: {train_loss_avg:.4f} | Val Loss: {val_loss_avg:.4f}{lr_info}")
        logger.info(f"Epoch {args.epoch} | Train Loss: {train_loss_avg:.4f} | Train MSE: {train_mse_avg:.4f} | Train MAE: {train_mae_avg:.4f} | Val Loss: {val_loss_avg:.4f} | Val MSE: {val_mse_avg:.4f} | Val MAE: {val_mae_avg:.4f}{lr_info}")
    
    # Log to wandb with appropriate metric names
    if args.use_wandb:
        if is_text_dataset:
            # For text datasets: log accuracy
            wandb_log = {
                'epoch': args.epoch,
                'train/loss': train_loss_avg,
                'train/accuracy': train_mse_avg,
                'val/loss': val_loss_avg,
                'val/accuracy': val_mse_avg,
                'learning_rate/forward': forward_optimizer.param_groups[0]['lr'],
                'learning_rate/backward': backward_optimizer.param_groups[0]['lr'],
                'train_steps': args.train_steps,
            }
        else:
            # For numerical datasets: log MSE and MAE
            wandb_log = {
                'epoch': args.epoch,
                'train/loss': train_loss_avg,
                'train/mse': train_mse_avg,
                'train/mae': train_mae_avg,
                'val/loss': val_loss_avg,
                'val/mse': val_mse_avg,
                'val/mae': val_mae_avg,
                'learning_rate/forward': forward_optimizer.param_groups[0]['lr'],
                'learning_rate/backward': backward_optimizer.param_groups[0]['lr'],
                'train_steps': args.train_steps,
            }
        
        # Add gradient statistics if available
        if forward_grad_norms:
            wandb_log['gradients/forward_mean'] = sum(forward_grad_norms) / len(forward_grad_norms) if forward_grad_norms else 0
            wandb_log['gradients/forward_max'] = max(forward_grad_norms) if forward_grad_norms else 0
            wandb_log['gradients/forward_zero_count'] = forward_zero_grad_count
        
        if backward_grad_norms:
            wandb_log['gradients/backward_mean'] = sum(backward_grad_norms) / len(backward_grad_norms) if backward_grad_norms else 0
            wandb_log['gradients/backward_max'] = max(backward_grad_norms) if backward_grad_norms else 0
            wandb_log['gradients/backward_zero_count'] = backward_zero_grad_count
        
        # Add firing rate statistics if epoch_activations available
        if epoch_activations is not None:
            for i, act in enumerate(epoch_activations):
                if act is not None and isinstance(act, torch.Tensor):
                    firing_rate = (act > 0).float().mean().item()
                    sparsity = (act == 0).float().mean().item()
                    wandb_log[f'activations/forward_layer_{i}_firing_rate'] = firing_rate
                    wandb_log[f'activations/forward_layer_{i}_sparsity'] = sparsity
        
        if epoch_signals is not None:
            for i, sig in enumerate(epoch_signals):
                if sig is not None and isinstance(sig, torch.Tensor):
                    firing_rate = (sig > 0).float().mean().item()
                    sparsity = (sig == 0).float().mean().item()
                    wandb_log[f'activations/backward_layer_{i}_firing_rate'] = firing_rate
                    wandb_log[f'activations/backward_layer_{i}_sparsity'] = sparsity
        
        wandb.log(wandb_log, step=args.epoch)

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model = copy.deepcopy(model)
        args.best_epoch = args.epoch
    
    # Early stopping logic
    if args.early_stopping:
        if val_loss_avg < best_val_loss_for_patience:
            best_val_loss_for_patience = val_loss_avg
            early_stopping_counter = 0
            logger.info(f"Validation loss improved to {val_loss_avg:.4f}, resetting patience counter")
        else:
            early_stopping_counter += 1
            logger.info(f"Validation loss did not improve ({val_loss_avg:.4f} >= {best_val_loss_for_patience:.4f}), patience: {early_stopping_counter}/{args.patience}")
            
            if early_stopping_counter >= args.patience:
                info(f"Early stopping triggered! No improvement in validation loss for {args.patience} epochs.")
                logger.info(f"Early stopping at epoch {args.epoch}. Best validation loss: {best_val_loss_for_patience:.4f} at epoch {args.best_epoch}")
                break

# Training completed - use best model for final evaluation on validation set
model = best_model
model.eval()

logger.info("Training completed!")

# Print final training results
final_is_text_dataset = args.dataset.lower() == 'harry_potter'

info(f"=== FINAL RESULTS ===")
info(f"Best Epoch: {args.best_epoch}")
if final_is_text_dataset:
    info(f"Training completed - Best Validation Loss: {best_val_loss:.4f}")
    info(f"Note: For text classification, accuracy is tracked during training epochs")
else:
    info(f"Best Validation Loss: {best_val_loss:.4f}")

logger.info(f"=== FINAL RESULTS ===")
logger.info(f"Best Epoch: {args.best_epoch}")
logger.info(f"Best Validation Loss: {best_val_loss:.4f}")
if final_is_text_dataset:
    logger.info(f"Dataset Type: Text Classification (Harry Potter)")
    logger.info(f"Metrics: Accuracy computed during training epochs")
else:
    logger.info(f"Dataset Type: Numerical Regression")
    logger.info(f"Metrics: MSE and MAE computed during training epochs")
logger.info(f"Spiking Parameters - Time Steps: {args.time_steps}, Tau: {args.tau}, V_threshold_forward: {args.v_threshold_forward}, V_threshold_backward: {args.v_threshold_backward}")
logger.info(f"Loss Type: {args.loss_type}")

# Log final results to wandb
if args.use_wandb:
    wandb.log({
        'final/best_val_loss': best_val_loss,
        'final/best_epoch': args.best_epoch,
        'final/train_steps': args.train_steps
    })
    
    # Log hyperparameters summary
    wandb.config.update({
        'final_best_val_loss': best_val_loss,
        'best_epoch': args.best_epoch
    })
    
    # Finish wandb run
    wandb.finish()
