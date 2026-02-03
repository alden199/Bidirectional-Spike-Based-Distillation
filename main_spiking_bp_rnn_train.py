import os
import argparse
import yaml
import logging
import sys
import time
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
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
from models.spiking_rnn_bp_models import get_model_for_dataset
from utils.loss_rnn_bp import create_bp_loss, compute_metrics

# Import SpikingJelly functional for reset_net
sys.path.append(os.path.join(os.path.dirname(__file__), 'spikingjelly'))
from spikingjelly.activation_based import functional

# Set up logging
log_dir = 'logs/spiking_rnn_bp'
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f'spiking_rnn_bp_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')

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

logger = file_logger
info = console_logger.info

# Argument Parser
parser = argparse.ArgumentParser(description='Spiking RNN BP Training')
parser.add_argument('--yaml', type=str, default="./yaml/spiking_rnn_bp/spiking_rnn_bp.yaml", 
                    help='Path to the YAML configuration file')

args, _ = parser.parse_known_args()

# Load YAML config
if hasattr(args, 'yaml') and args.yaml:
    with open(args.yaml, 'r') as file:
        yaml_config = yaml.safe_load(file)
    
    # Set arguments from YAML configuration sections
    for section_name, section_config in yaml_config.items():
        if isinstance(section_config, dict):
            for key, value in section_config.items():
                setattr(args, key, value)

logger.info(f"Spiking RNN BP Configuration: {args}")

def print_progress(epoch, batch_idx, total_batches, loss, elapsed_time):
    """Print real-time training progress to terminal"""
    progress = (batch_idx + 1) / total_batches * 100
    eta = elapsed_time / (batch_idx + 1) * (total_batches - batch_idx - 1)
    
    # Create progress bar
    bar_length = 30
    filled_length = int(bar_length * (batch_idx + 1) // total_batches)
    bar = '█' * filled_length + '-' * (bar_length - filled_length)
    
    print(f'\rEpoch {epoch}: [{bar}] {progress:.1f}% | Batch {batch_idx+1}/{total_batches} | Loss: {loss:.4f} | ETA: {eta:.0f}s', end='', flush=True)

# Set seed for reproducibility
torch.manual_seed(args.seed)
np.random.seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

# Set up device
args.device = device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

# Load data
train_loader, val_loader = get_dataset(args)
train_dataset = train_loader.dataset

# Set input/output sizes based on dataset structure
input_size = train_dataset.dataset.num_features
if args.dataset == "harry_potter":
    output_size = input_size  # Vocabulary size
else:
    output_size = 1  # Single target value for regression

# Create model
model = get_model_for_dataset(args, input_size, args.hidden_size, output_size).to(device)

# Define optimizer
optimizer_type = args.optimizer

if optimizer_type == 'AdamW':
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
elif optimizer_type == 'Adam':
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
else:  # Default to SGD
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

# Create learning rate scheduler
scheduler = None
if args.lr_scheduler == 'step':
    scheduler = StepLR(optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)
    logger.info(f"Using StepLR scheduler: step_size={args.lr_step_size}, gamma={args.lr_gamma}")
elif args.lr_scheduler == 'cosine' and args.tmax != 0:
    T_max = args.tmax if args.tmax != 0 else args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=args.eta_min)
    logger.info(f"Using CosineAnnealingLR scheduler: T_max={T_max}, eta_min={args.eta_min}")
else:
    logger.info("No learning rate scheduler used")

# Define loss function
criterion = create_bp_loss(args)

# Set up wandb
if args.use_wandb:
    run_name = args.wandb_name if args.wandb_name else f"{args.dataset}_spiking_rnn_bp_T{args.time_steps}_tau{args.tau}"
    wandb.init(project=args.wandb_project, name=run_name, config=args, tags=args.wandb_tags if hasattr(args, 'wandb_tags') else [])
    wandb.config.update({
        'input_size': input_size,
        'output_size': output_size,
        'hidden_size': args.hidden_size,
        'total_samples': len(train_loader.dataset),
        'train_batches': len(train_loader),
        'val_batches': len(val_loader)
    })

# Training setup
best_val_loss = np.inf
best_val_metric = np.inf if criterion.task_type == 'regression' else 0.0
train_steps = 0

# Early stopping setup
early_stopping_counter = 0
best_val_loss_for_patience = np.inf

logger.info(f"Starting Spiking RNN BP Training...")
logger.info(f"Model: {type(model).__name__}")
logger.info(f"Dataset: {args.dataset}")
logger.info(f"Task Type: {criterion.task_type}")
logger.info(f"Backend: {args.backend}")
logger.info(f"Time steps: {args.time_steps}, Tau: {args.tau}, V_threshold: {args.v_threshold}")

# Training loop
for epoch in range(args.epochs):
    
    # Training phase
    model.train()
    train_loss = 0.0
    train_metrics = {}
    train_counter = 0
    epoch_start_time = time.time()
    total_batches = len(train_loader)
    
    for batch_idx, (data, target) in enumerate(train_loader):
        batch_start_time = time.time()
        
        # Move data to device
        data = data.to(device)
        target = target.to(device)
        
        # Use autocast for mixed precision if scaler is available
        with autocast(enabled=(scaler is not None)):
            # Forward pass
            predictions = model(data)
            # print(predictions.shape)
            # print(target.shape)
            # Compute loss
            loss, primary_loss, batch_metrics = criterion(predictions, target, model)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        
        if scaler is not None:
            # Scaled backward pass for AMP
            scaler.scale(loss).backward()
            
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            
            scaler.step(optimizer)
            scaler.update()
        else:
            # Normal backward pass
            loss.backward()
            
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            
            optimizer.step()
        
        # Accumulate metrics
        train_loss += loss.item()
        for key, value in batch_metrics.items():
            if key not in train_metrics:
                train_metrics[key] = 0.0
            train_metrics[key] += value
        
        train_counter += 1
        train_steps += 1
        
        # Calculate elapsed time
        elapsed_time = time.time() - epoch_start_time
        
        # Print real-time progress
        print_progress(epoch, batch_idx, total_batches, loss.item(), elapsed_time)
        
        # Reset network state after each batch
        functional.reset_net(model)

    # Update learning rate scheduler
    if scheduler is not None:
        scheduler.step()

    # Validation phase
    model.eval()
    val_loss = 0.0
    val_metrics = {}
    val_counter = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            data = data.to(device)
            target = target.to(device)
            
            # Forward pass
            predictions = model(data)
            
            # Compute loss and metrics
            loss, primary_loss, batch_metrics = criterion(predictions, target, model)
            
            # Accumulate metrics
            val_loss += loss.item()
            for key, value in batch_metrics.items():
                if key not in val_metrics:
                    val_metrics[key] = 0.0
                val_metrics[key] += value
            
            val_counter += 1
            
            # Reset network state
            functional.reset_net(model)

    # Calculate averages
    train_loss_avg = train_loss / train_counter
    val_loss_avg = val_loss / val_counter
    
    for key in train_metrics:
        train_metrics[key] /= train_counter
    for key in val_metrics:
        val_metrics[key] /= val_counter

    # Print newline after progress bar
    print()
    
    # Print epoch summary
    lr_info = f" | LR: {optimizer.param_groups[0]['lr']:.2e}" if scheduler else ""
    
    if criterion.task_type == 'classification':
        # For text datasets: show accuracy
        info(f"Epoch {epoch} | Train Acc: {train_metrics.get('accuracy', 0):.4f} | Val Acc: {val_metrics.get('accuracy', 0):.4f} | Train Loss: {train_loss_avg:.4f} | Val Loss: {val_loss_avg:.4f}{lr_info}")
        logger.info(f"Epoch {epoch} | Train Loss: {train_loss_avg:.4f} | Train Acc: {train_metrics.get('accuracy', 0):.4f} | Val Loss: {val_loss_avg:.4f} | Val Acc: {val_metrics.get('accuracy', 0):.4f}{lr_info}")
    else:
        # For numerical datasets: show MSE and MAE
        info(f"Epoch {epoch} | Train MSE: {train_metrics.get('mse', 0):.4f} | Train MAE: {train_metrics.get('mae', 0):.4f} | Val MSE: {val_metrics.get('mse', 0):.4f} | Val MAE: {val_metrics.get('mae', 0):.4f} | Train Loss: {train_loss_avg:.4f} | Val Loss: {val_loss_avg:.4f}{lr_info}")
        logger.info(f"Epoch {epoch} | Train Loss: {train_loss_avg:.4f} | Train MSE: {train_metrics.get('mse', 0):.4f} | Train MAE: {train_metrics.get('mae', 0):.4f} | Val Loss: {val_loss_avg:.4f} | Val MSE: {val_metrics.get('mse', 0):.4f} | Val MAE: {val_metrics.get('mae', 0):.4f}{lr_info}")
    
    # Log to wandb
    if args.use_wandb:
        wandb_log = {
            'epoch': epoch,
            'train/loss': train_loss_avg,
            'val/loss': val_loss_avg,
            'learning_rate': optimizer.param_groups[0]['lr'],
            'train_steps': train_steps,
        }
        
        # Add dataset-specific metrics
        if criterion.task_type == 'classification':
            wandb_log.update({
                'train/accuracy': train_metrics.get('accuracy', 0),
                'val/accuracy': val_metrics.get('accuracy', 0),
            })
        else:
            wandb_log.update({
                'train/mse': train_metrics.get('mse', 0),
                'train/mae': train_metrics.get('mae', 0),
                'train/rmse': train_metrics.get('rmse', 0),
                'val/mse': val_metrics.get('mse', 0),
                'val/mae': val_metrics.get('mae', 0),
                'val/rmse': val_metrics.get('rmse', 0),
            })
        
        # Add regularization losses if present
        for loss_type in ['l1_loss', 'l2_loss', 'firing_rate_loss']:
            if loss_type in train_metrics:
                wandb_log[f'train/{loss_type}'] = train_metrics[loss_type]
            if loss_type in val_metrics:
                wandb_log[f'val/{loss_type}'] = val_metrics[loss_type]
        
        wandb.log(wandb_log, step=epoch)

    # Save best model based on validation loss
    if val_loss_avg < best_val_loss:
        best_val_loss = val_loss_avg
        best_model = copy.deepcopy(model)
        best_epoch = epoch
        
        # Also track best metric for display
        if criterion.task_type == 'classification':
            best_val_metric = val_metrics.get('accuracy', 0)
        else:
            best_val_metric = val_metrics.get('mse', 0)
    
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
                logger.info(f"Early stopping at epoch {epoch}. Best validation loss: {best_val_loss_for_patience:.4f} at epoch {best_epoch}")
                break

# Training completed
model = best_model
model.eval()

logger.info("Training completed!")

# Print final results
info(f"=== FINAL RESULTS ===")
info(f"Best Epoch: {best_epoch}")
info(f"Best Validation Loss: {best_val_loss:.4f}")

if criterion.task_type == 'classification':
    info(f"Best Validation Accuracy: {best_val_metric:.4f}")
    logger.info(f"Dataset Type: Text Classification ({args.dataset})")
else:
    info(f"Best Validation MSE: {best_val_metric:.4f}")
    logger.info(f"Dataset Type: Numerical Regression ({args.dataset})")

logger.info(f"=== FINAL RESULTS ===")
logger.info(f"Best Epoch: {best_epoch}")
logger.info(f"Best Validation Loss: {best_val_loss:.4f}")
logger.info(f"Spiking Parameters - Time Steps: {args.time_steps}, Tau: {args.tau}, V_threshold: {args.v_threshold}")

# Log final results to wandb
if args.use_wandb:
    final_log = {
        'final/best_val_loss': best_val_loss,
        'final/best_epoch': best_epoch,
        'final/train_steps': train_steps
    }
    
    if criterion.task_type == 'classification':
        final_log['final/best_val_accuracy'] = best_val_metric
    else:
        final_log['final/best_val_mse'] = best_val_metric
    
    wandb.log(final_log)
    
    # Update config with final results
    wandb.config.update({
        'final_best_val_loss': best_val_loss,
        'best_epoch': best_epoch
    })
    
    wandb.finish()

# Save model if requested
if hasattr(args, 'save_model') and args.save_model:
    model_save_path = f"checkpoints/spiking_rnn_bp_{args.dataset}_epoch{best_epoch}.pth"
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save({
        'model_state_dict': best_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': best_epoch,
        'val_loss': best_val_loss,
        'args': args
    }, model_save_path)
    logger.info(f"Model saved to: {model_save_path}")