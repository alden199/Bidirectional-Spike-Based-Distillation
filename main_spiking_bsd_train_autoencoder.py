import os
import argparse
import yaml
import logging
import sys
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import torchvision
from torchvision.utils import save_image, make_grid
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import copy
from tqdm import tqdm
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# Add spikingjelly to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'spikingjelly'))
from spikingjelly.activation_based import functional

from dataset.dataloaders import get_dataset
from dataset.transforms import data_transform
from models.spiking_cnn_autoencoder import SpikingCNNModel_ConvAutoEncoder, SpikingCNNModel_ConvAutoEncoder_CIFAR10, SpikingCNNModel_ConvAutoEncoder_MNIST28
from utils.loss import C2Loss_ConvAutoEncoder_Test, gradient_centralization
from models.models_cnn_ae_legacy import C2Loss_ConvAutoEncoder_Legacy
from utils.fid_score import accumulate_images_for_fid, compute_fid_from_buffer

# Argument Parser
parser = argparse.ArgumentParser(description='Spiking CNN Autoencoder BSD Training')
parser.add_argument('--yaml', type=str, default="./yaml/spiking_ae_bsd.yaml", help='Path to the YAML configuration file')


class SpikingToANNLossAdapter(nn.Module):
    """Adapter to use ANN loss function with Spiking network outputs"""
    def __init__(self, ann_loss_fn, args):
        super(SpikingToANNLossAdapter, self).__init__()
        self.ann_loss_fn = ann_loss_fn
        self.args = args
        
    def forward(self, activations, signals, target, method="local", args=None):
        # Convert Spiking activations to ANN format
        # Handle time dimension by averaging if present
        converted_activations = []
        converted_signals = []
        
        for act in activations:
            if isinstance(act, torch.Tensor) and len(act.shape) == 5:  # [T, N, C, H, W]
                act = act.mean(dim=0)  # Average over time dimension -> [N, C, H, W]
            converted_activations.append(act)
            
        for sig in signals:
            if isinstance(sig, torch.Tensor) and len(sig.shape) == 5:  # [T, N, C, H, W]
                sig = sig.mean(dim=0)  # Average over time dimension -> [N, C, H, W]
            converted_signals.append(sig)
        
        # Call the original ANN loss function
        total_loss, last_loss_item = self.ann_loss_fn(converted_activations, converted_signals, target, method=method)
        
        # Convert ANN return format to SNN expected format
        # ANN returns: (sum_loss, last_layer_loss_scalar)
        # SNN expects: (total_loss, [layer_loss_tensors...])
        
        # Manually compute layer losses using ANN's local criteria (more accurate than averaging)
        layer_losses = []
        
        # Compute intermediate layer losses (like ANN does)
        for idx, (act, sig) in enumerate(zip(converted_activations[1:-1], converted_signals[1:-1])):
            # Handle shape mismatches
            if len(act.shape) == 4 and len(sig.shape) == 2:
                sig = sig.view(sig.shape[0], sig.shape[1], act.shape[2], act.shape[3])
            if len(act.shape) == 2 and len(sig.shape) == 4:
                act = act.view(act.shape[0], act.shape[1], sig.shape[2], sig.shape[3])
            
            layer_loss = self.ann_loss_fn.local_criteria(self.args, act, sig)
            layer_losses.append(layer_loss)
        
        # Add boundary layer losses
        first_loss = self.ann_loss_fn.local_criteria(self.args, converted_activations[0], converted_signals[0], layer="end")
        last_loss = self.ann_loss_fn.local_criteria(self.args, converted_activations[-1], converted_signals[-1], layer="end")
        
        # Reconstruct the full layer loss list to match ANN structure
        full_layer_losses = [first_loss] + layer_losses + [last_loss]
        
        return total_loss, full_layer_losses


def initialize_model_weights(model, weight_init='orthogonal', init_mean=0.0, init_std=0.02, logger=None):
    """Initialize model weights for autoencoder with ANN-aligned asymmetric scaling"""
    
    # Detect available layers dynamically
    encoder_layers = []
    decoder_layers = []
    
    # Check for encoder layers
    for i in range(1, 5):  # enc1, enc2, enc3, enc4
        layer_name = f'enc{i}'
        if hasattr(model, layer_name):
            encoder_layers.append(layer_name)
    
    # Check for decoder layers  
    for i in range(1, 5):  # dec1, dec2, dec3, dec4
        layer_name = f'dec{i}'
        if hasattr(model, layer_name):
            decoder_layers.append(layer_name)
    
    if logger:
        logger.info(f"Initializing weights for encoder layers: {encoder_layers}")
        logger.info(f"Initializing weights for decoder layers: {decoder_layers}")
    
    # Step 1: Initialize all weights with the chosen method
    for layer_name in encoder_layers + decoder_layers:
        layer = getattr(model, layer_name)
        
        # Forward weights
        if weight_init == 'normal':
            nn.init.normal_(layer.forward_layer.weight, mean=init_mean, std=init_std)
        elif weight_init == 'orthogonal':
            nn.init.orthogonal_(layer.forward_layer.weight)
        elif weight_init == 'xavier':
            nn.init.xavier_uniform_(layer.forward_layer.weight)
        elif weight_init == 'kaiming':
            nn.init.kaiming_uniform_(layer.forward_layer.weight, nonlinearity='relu')
        
        # Backward weights
        if weight_init == 'normal':
            nn.init.normal_(layer.backward_layer.weight, mean=init_mean, std=init_std)
        elif weight_init == 'orthogonal':
            nn.init.orthogonal_(layer.backward_layer.weight)
        elif weight_init == 'xavier':
            nn.init.xavier_uniform_(layer.backward_layer.weight)
        elif weight_init == 'kaiming':
            nn.init.kaiming_uniform_(layer.backward_layer.weight, nonlinearity='relu')
        
        # Bias
        if layer.forward_layer.bias is not None:
            nn.init.constant_(layer.forward_layer.bias, 0)
        if layer.backward_layer.bias is not None:
            nn.init.constant_(layer.backward_layer.bias, 0)
    
    # Step 2: Apply ANN-aligned asymmetric scaling (following ANN autoencoder strategy)
    
    # Scale decoder weights (like ANN)
    for layer_name in decoder_layers:
        layer = getattr(model, layer_name)
        layer.forward_layer.weight.data *= 0.001  # Decoder forward weights very small
        layer.backward_layer.weight.data *= 1     # Decoder backward weights normal
    
    # Scale encoder weights (like ANN)  
    for layer_name in encoder_layers:
        layer = getattr(model, layer_name)
        layer.backward_layer.weight.data *= 0.001  # Encoder backward weights very small
        layer.forward_layer.weight.data *= 1       # Encoder forward weights normal
    
    if logger:
        logger.info(f"🔧 Model weights initialized using {weight_init} method")
        if weight_init == 'normal':
            logger.info(f"   Gaussian distribution: mean={init_mean}, std={init_std}")
        logger.info(f"   ANN-aligned asymmetric scaling applied:")
        logger.info(f"     - Encoder forward weights: ×1.0 (normal)")
        logger.info(f"     - Encoder backward weights: ×0.001 (small)")
        logger.info(f"     - Decoder forward weights: ×0.001 (small)")  
        logger.info(f"     - Decoder backward weights: ×1.0 (normal)")


def compute_gradient_norm(parameters):
    """Compute L2 norm of gradients for given parameters"""
    total_norm = 0.0
    param_count = 0
    for p in parameters:
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
            param_count += 1
    
    if param_count == 0:
        return 0.0, 0
    
    return total_norm ** 0.5, param_count


def log_gradient_statistics(model, logger, epoch):
    """Log detailed gradient statistics for each layer"""
    logger.info(f"=== Epoch {epoch} - Gradient Statistics ===")
    
    # Check each layer in the autoencoder
    layer_names = ['enc1', 'enc2', 'enc3', 'dec3', 'dec2', 'dec1']
    
    for layer_name in layer_names:
        if hasattr(model, layer_name):
            layer = getattr(model, layer_name)
            logger.info(f"  {layer_name}:")
            
            # Forward parameters
            if hasattr(layer, 'forward_layer') and layer.forward_layer.weight.grad is not None:
                fw_grad = layer.forward_layer.weight.grad
                logger.info(f"    forward_weight: norm={fw_grad.norm():.6f}, mean={fw_grad.mean():.6f}, std={fw_grad.std():.6f}")
            else:
                logger.info(f"    forward_weight: No gradient")
            
            # Backward parameters  
            if hasattr(layer, 'backward_layer') and layer.backward_layer.weight.grad is not None:
                bw_grad = layer.backward_layer.weight.grad
                logger.info(f"    backward_weight: norm={bw_grad.norm():.6f}, mean={bw_grad.mean():.6f}, std={bw_grad.std():.6f}")
            else:
                logger.info(f"    backward_weight: No gradient")


def log_activation_statistics(spike_activations, spike_signals, logger, epoch):
    """Log detailed SPIKE activation statistics for each layer (sparsity of LIF neurons)"""
    logger.info(f"=== Epoch {epoch} - SPIKE Activation Statistics (LIF Sparsity) ===")
    
    # Forward spike activations: [x, a1, a2, a3, b3, b2, b1]
    logger.info(f"  Forward Spike Activations (LIF outputs):")
    forward_lif_indices = [1, 2, 4, 5]  # a1, a2, b3, b2 are LIF outputs (a3 is now prelif)
    
    for i, act in enumerate(spike_activations):
        if isinstance(act, torch.Tensor) and i in forward_lif_indices:
            # These are LIF spike outputs (binary 0/1 values)
            min_val = act.min().item()
            max_val = act.max().item()
            mean_val = act.mean().item()  # This is the firing rate
            std_val = act.std().item()
            sparsity = (act == 0).float().mean().item()  # Fraction of silent neurons
            
            logger.info(f"    Spike[{i}] - Shape: {list(act.shape)}, Min: {min_val:.1f}, Max: {max_val:.1f}")
            logger.info(f"               Firing Rate: {mean_val:.4f}, Std: {std_val:.4f}, Sparsity: {sparsity:.4f}")
        elif isinstance(act, torch.Tensor):
            if i == 0:
                logger.info(f"    Layer[{i}] - Shape: {list(act.shape)} (input, not LIF)")
            elif i == 3:
                logger.info(f"    Layer[{i}] - Shape: {list(act.shape)} (bottleneck enc3, prelif)")
            elif i == len(spike_activations) - 1:
                logger.info(f"    Layer[{i}] - Shape: {list(act.shape)} (output, not LIF)")
            else:
                logger.info(f"    Layer[{i}] - Shape: {list(act.shape)} (unknown type)")
        else:
            logger.info(f"    Layer[{i}]: Non-tensor ({type(act)})")
    
    # Backward spike signals: [d0_prelif, d1_spike, d2_spike, c3_prelif, c2_spike, c1_spike, target]
    if spike_signals:
        logger.info(f"  Backward Spike Signals:")
        backward_lif_indices = [1, 2, 4, 5]  # d1_spike, d2_spike, c2_spike, c1_spike are LIF outputs (c3 is prelif)
        
        for i, sig in enumerate(spike_signals):
            if isinstance(sig, torch.Tensor) and i in backward_lif_indices:
                # These are LIF spike outputs (binary 0/1 values)
                min_val = sig.min().item()
                max_val = sig.max().item()
                mean_val = sig.mean().item()
                std_val = sig.std().item()
                sparsity = (sig == 0).float().mean().item()
                
                logger.info(f"    Spike[{i}] - Shape: {list(sig.shape)}, Min: {min_val:.1f}, Max: {max_val:.1f}")
                logger.info(f"               Firing Rate: {mean_val:.4f}, Std: {std_val:.4f}, Sparsity: {sparsity:.4f}")
            elif isinstance(sig, torch.Tensor):
                if i == 0:
                    logger.info(f"    Signal[{i}] - Shape: {list(sig.shape)} (input reconstruction, prelif)")
                elif i == 2:
                    logger.info(f"    Signal[{i}] - Shape: {list(sig.shape)} (enc3.reverse, prelif)")
                elif i == 3:
                    logger.info(f"    Signal[{i}] - Shape: {list(sig.shape)} (bottleneck dec3.reverse, prelif)")
                elif i == 5:
                    logger.info(f"    Signal[{i}] - Shape: {list(sig.shape)} (dec1.reverse, spike)")
                elif i == 6:
                    logger.info(f"    Signal[{i}] - Shape: {list(sig.shape)} (target)")
                else:
                    logger.info(f"    Signal[{i}] - Shape: {list(sig.shape)} (unknown type)")
            else:
                logger.info(f"    Signal[{i}]: Non-tensor ({type(sig)})")
    
    logger.info(f"===========================================================")


def train_epoch(model, criterion, train_loader, optimizer_F, optimizer_B, device, args, metrics, epoch):
    """Train for one epoch"""
    model.train()
    
    train_loss = 0.0
    train_loss_layer = defaultdict(float)
    
    # Initialize metrics
    metrics['train_grad_norm_F'] = []
    metrics['train_grad_norm_B'] = []
    
    # Get gradient accumulation steps
    accumulation_steps = getattr(args, 'gradient_accumulation_steps', 1)
    
    pbar = tqdm(train_loader, desc=f'Training Epoch {epoch}', leave=False)
    
    # Zero gradients at the start
    optimizer_F.zero_grad()
    if args.method == 'BSD':
        optimizer_B.zero_grad()
    
    # Variables to store first batch activations for logging
    first_batch_activations = None
    first_batch_signals = None
    
    for batch_idx, (data, _) in enumerate(pbar):
        data = data.to(device)
        
        # Apply data transformation (if any)
        data_fw, data_bw = data_transform(args, data)
        
        # Forward pass with gradient detachment
        if batch_idx == 0:
            # For first batch, get both features (for loss) and spike features (for statistics)
            use_readout = getattr(args, 'use_spike_readout', False)
            if use_readout:
                # Readout mode: model decides internally
                forward_features, forward_spikes = model(data_fw, detach_grad=True, return_spikes_for_stats=True, use_prelif_for_loss=False)
                first_batch_activations = forward_spikes
            elif args.use_prelif_for_loss:
                forward_features, forward_spikes = model(data_fw, detach_grad=True, return_spikes_for_stats=True, use_prelif_for_loss=True)
                first_batch_activations = forward_spikes
            else:
                forward_features, forward_spikes = model(data_fw, detach_grad=True, return_spikes_for_stats=True, use_prelif_for_loss=False)
                first_batch_activations = forward_spikes
        else:
            use_readout = getattr(args, 'use_spike_readout', False)
            if use_readout:
                forward_features = model(data_fw, detach_grad=True, use_prelif_for_loss=False)
            else:
                forward_features = model(data_fw, detach_grad=True, use_prelif_for_loss=args.use_prelif_for_loss)
        
        # Backward pass with gradient detachment
        if batch_idx == 0:
            # For first batch, get both features (for loss) and spike features (for statistics)
            use_readout = getattr(args, 'use_spike_readout', False)
            if use_readout:
                # Readout mode: model decides internally
                backward_features, backward_spikes = model.reverse(data_bw, detach_grad=True, return_spikes_for_stats=True, use_prelif_for_loss=False)
                first_batch_signals = backward_spikes
            elif args.use_prelif_for_loss:
                backward_features, backward_spikes = model.reverse(data_bw, detach_grad=True, return_spikes_for_stats=True, use_prelif_for_loss=True)
                first_batch_signals = backward_spikes
            else:
                backward_features, backward_spikes = model.reverse(data_bw, detach_grad=True, return_spikes_for_stats=True, use_prelif_for_loss=False)
                first_batch_signals = backward_spikes
        else:
            use_readout = getattr(args, 'use_spike_readout', False)
            if use_readout:
                backward_features = model.reverse(data_bw, detach_grad=True, use_prelif_for_loss=False)
            else:
                backward_features = model.reverse(data_bw, detach_grad=True, use_prelif_for_loss=args.use_prelif_for_loss)
        
        # Compute loss
        args.current_epoch = epoch - 1  # 0-indexed for loss computation
        args.total_epochs = args.epochs  # Ensure total_epochs is available for lambda scheduling
        loss, layer_losses = criterion(forward_features, backward_features, data_bw, method="local", args=args)
        
        # Scale loss by accumulation steps
        loss = loss / accumulation_steps
        
        # Store layer-wise losses
        for i, l in enumerate(layer_losses):
            train_loss_layer[f'layer_{i}'] += l.item()
        
        train_loss += loss.item() * accumulation_steps  # Scale back for logging
        
        # Backward pass for forward network
        loss.backward(retain_graph=True)
        
        # Update backward network gradients if using BSD
        if args.method == 'BSD':
            # Recalculate backward features and loss (epoch info already set above)
            use_readout = getattr(args, 'use_spike_readout', False)
            if use_readout:
                backward_features = model.reverse(data_bw, detach_grad=False, use_prelif_for_loss=False)
            else:
                backward_features = model.reverse(data_bw, detach_grad=False, use_prelif_for_loss=args.use_prelif_for_loss)
            loss_backward, _ = criterion(forward_features, backward_features, data_bw, method="local", args=args)
            loss_backward = loss_backward / accumulation_steps
            loss_backward.backward()
            
            # Log detailed gradient statistics for first batch
            if batch_idx == 0:
                logger = logging.getLogger('file_logger')
                log_gradient_statistics(model, logger, epoch)
        
        # Perform optimizer step every accumulation_steps batches
        if (batch_idx + 1) % accumulation_steps == 0:
            # Gradient centralization
            if args.GradC:
                gradient_centralization(model)
            
            # Compute gradient norm before clipping
            grad_norm_F, _ = compute_gradient_norm(model.forward_params)
            metrics['train_grad_norm_F'].append(grad_norm_F)
            
            # Gradient clipping
            if args.grad_clip_F > 0:
                torch.nn.utils.clip_grad_norm_(model.forward_params, args.grad_clip_F)
            
            # Step forward optimizer
            optimizer_F.step()
            optimizer_F.zero_grad()
            
            # Update backward network
            if args.method == 'BSD':
                # Compute gradient norm before clipping
                grad_norm_B, _ = compute_gradient_norm(model.backward_params)
                metrics['train_grad_norm_B'].append(grad_norm_B)
                
                # Gradient clipping
                if args.grad_clip_B > 0:
                    torch.nn.utils.clip_grad_norm_(model.backward_params, args.grad_clip_B)
                
                # Step backward optimizer
                optimizer_B.step()
                optimizer_B.zero_grad()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item() * accumulation_steps:.4f}',
            'accum': f'{(batch_idx % accumulation_steps) + 1}/{accumulation_steps}'
        })
        
        # Reset neuron states
        functional.reset_net(model)
    
    # Handle final accumulated gradients if not divisible by accumulation_steps
    if len(train_loader) % accumulation_steps != 0:
        # We have leftover gradients that need to be applied
        # Apply final accumulated gradients
        
        # Gradient centralization
        if args.GradC:
            gradient_centralization(model)
        
        # Compute gradient norm before clipping
        grad_norm_F, _ = compute_gradient_norm(model.forward_params)
        metrics['train_grad_norm_F'].append(grad_norm_F)
        
        # Gradient clipping
        if args.grad_clip_F > 0:
            torch.nn.utils.clip_grad_norm_(model.forward_params, args.grad_clip_F)
        
        # Step forward optimizer
        optimizer_F.step()
        optimizer_F.zero_grad()
        
        # Update backward network
        if args.method == 'BSD':
            # Compute gradient norm before clipping
            grad_norm_B, _ = compute_gradient_norm(model.backward_params)
            metrics['train_grad_norm_B'].append(grad_norm_B)
            
            # Gradient clipping
            if args.grad_clip_B > 0:
                torch.nn.utils.clip_grad_norm_(model.backward_params, args.grad_clip_B)
            
            # Step backward optimizer
            optimizer_B.step()
            optimizer_B.zero_grad()
    
    # Calculate averages
    train_loss /= len(train_loader)
    for key in train_loss_layer:
        train_loss_layer[key] /= len(train_loader)
    
    # Log activation statistics for first batch
    if first_batch_activations is not None and first_batch_signals is not None:
        logger = logging.getLogger('file_logger')
        log_activation_statistics(first_batch_activations, first_batch_signals, logger, epoch)
    
    return train_loss, train_loss_layer


def generate_reconstruction_images(model, data_loader, device, args, epoch, log_dir, is_final=False, num_samples=10):
    """Generate and save reconstruction images comparing GT and BSD"""
    model.eval()
    
    # Get logger
    logger = logging.getLogger('file_logger')
    logger.info(f"Starting image generation for epoch {epoch}, is_final={is_final}")
    
    with torch.no_grad():
        # Get a batch of data
        data_iter = iter(data_loader)
        data, _ = next(data_iter)
        data = data.to(device)
        
        # Select num_samples images
        data = data[:num_samples]
        
        # Forward pass through model
        use_readout = getattr(args, 'use_spike_readout', False)
        if use_readout:
            features = model(data, detach_grad=False, use_prelif_for_loss=False)
        else:
            features = model(data, detach_grad=False, use_prelif_for_loss=args.use_prelif_for_loss)
        
        # Get reconstruction (last feature)
        reconstruction = features[-1]
        
        # Average over time dimension if needed
        if len(reconstruction.shape) == 5:  # [T, N, C, H, W]
            reconstruction = reconstruction.mean(dim=0)  # [N, C, H, W]
        
        # Ensure data has same shape
        if len(data.shape) == 5:
            data = data.mean(dim=0)
        
        # Log reconstruction statistics
        logger.info(f"  Reconstruction stats - Min: {reconstruction.min().item():.3f}, Max: {reconstruction.max().item():.3f}")
        logger.info(f"  Data stats - Min: {data.min().item():.3f}, Max: {data.max().item():.3f}")
        
        # Normalize to [0, 1] for visualization (美化版本)
        data_norm = (data - data.min()) / (data.max() - data.min() + 1e-8)
        recon_norm = (reconstruction - reconstruction.min()) / (reconstruction.max() - reconstruction.min() + 1e-8)
        
        # Create individual comparisons for better visualization
        fig, axes = plt.subplots(2, num_samples, figsize=(num_samples * 2, 4))
        
        # Add labels
        axes[0, 0].set_ylabel('GT Target', fontsize=12)
        axes[1, 0].set_ylabel('BSD', fontsize=12)
        
        for i in range(num_samples):
            # GT image (use normalized version)
            img_gt = data_norm[i].cpu().permute(1, 2, 0)
            if img_gt.shape[2] == 1:  # Grayscale
                axes[0, i].imshow(img_gt.squeeze(), cmap='gray')
            else:  # RGB
                axes[0, i].imshow(img_gt)
            axes[0, i].axis('off')
            
            # BSD reconstruction (use normalized version)
            img_bsd = recon_norm[i].cpu().permute(1, 2, 0)
            if img_bsd.shape[2] == 1:  # Grayscale
                axes[1, i].imshow(img_bsd.squeeze(), cmap='gray')
            else:  # RGB
                axes[1, i].imshow(img_bsd)
            axes[1, i].axis('off')
        
        plt.tight_layout()
        if is_final:
            plt.savefig(f"{log_dir}/images/final_comparison.png", dpi=150, bbox_inches='tight')
        else:
            plt.savefig(f"{log_dir}/images/comparison_epoch_{epoch:04d}.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        # Reset neuron states
        functional.reset_net(model)
    
    logger.info(f"Image generation completed for epoch {epoch}")
    model.train()


def validate(model, criterion, val_loader, device, args):
    """Validate the model"""
    model.eval()
    val_loss = 0.0
    val_mse = 0.0
    
    # Get logger
    logger = logging.getLogger('file_logger')
    
    with torch.no_grad():
        for batch_idx, (data, _) in enumerate(val_loader):
            data = data.to(device)
            
            # For validation, use same input/output (standard reconstruction)
            data_fw, data_bw = data, data
            
            # Forward pass
            use_readout = getattr(args, 'use_spike_readout', False)
            if use_readout:
                forward_features = model(data_fw, detach_grad=False, use_prelif_for_loss=False)
            else:
                forward_features = model(data_fw, detach_grad=False, use_prelif_for_loss=args.use_prelif_for_loss)
            
            # Get reconstruction (last feature)
            reconstruction = forward_features[-1]
            
            # Average over time dimension if needed
            if len(reconstruction.shape) == 5:  # [T, N, C, H, W]
                reconstruction = reconstruction.mean(dim=0)  # [N, C, H, W]
            
            # Compute MSE loss between reconstruction and original input
            # First clamp reconstruction to valid range [0, 1] for fair comparison
            reconstruction_clamped = torch.clamp(reconstruction, 0, 1)
            mse_clamped = F.mse_loss(reconstruction_clamped, data_bw).item()
            mse_raw = F.mse_loss(reconstruction, data_bw).item()
            
            val_mse += mse_clamped  # Use clamped version for validation
            
            # Log range information for first batch
            if batch_idx == 0:
                logger.info(f"  Reconstruction range: [{reconstruction.min().item():.3f}, {reconstruction.max().item():.3f}]")
                logger.info(f"  Original data range: [{data_bw.min().item():.3f}, {data_bw.max().item():.3f}]")
                logger.info(f"  MSE (raw): {mse_raw:.6f}, MSE (clamped): {mse_clamped:.6f}")
            
            # Backward pass for BSD validation
            if args.method == 'BSD':
                use_readout = getattr(args, 'use_spike_readout', False)
                if use_readout:
                    backward_features = model.reverse(data_bw, detach_grad=False, use_prelif_for_loss=False)
                else:
                    backward_features = model.reverse(data_bw, detach_grad=False, use_prelif_for_loss=args.use_prelif_for_loss)
                loss, _ = criterion(forward_features, backward_features, data_bw, method="local", args=args)
                val_loss += loss.item()
            
            # Reset neuron states
            functional.reset_net(model)
    
    val_loss /= len(val_loader)
    val_mse /= len(val_loader)
    
    return val_loss, val_mse


def main():
    # Parse arguments
    args = parser.parse_args()
    
    # Load YAML configuration
    with open(args.yaml, 'r') as file:
        config = yaml.safe_load(file)
    
    # Convert config to argparse namespace
    for key, value in config.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                setattr(args, sub_key, sub_value)
        else:
            setattr(args, key, value)
    
    # Setup logging and directories
    current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = f'logs/spiking_ae_{args.dataset.lower()}/{current_datetime}'
    checkpoint_dir = f'checkpoints/spiking_ae_{args.dataset.lower()}/{current_datetime}'
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(f"{log_dir}/images", exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f'spiking_ae_{args.dataset}_{current_datetime.replace("-", "").replace(":", "")}.log')
    
    # Disable root logger's default console handler to prevent debug info in terminal
    logging.getLogger().handlers.clear()
    logging.getLogger().setLevel(logging.WARNING)  # Only show warnings/errors from root logger
    
    # File logger for detailed logs
    file_logger = logging.getLogger('file_logger')
    file_logger.setLevel(logging.INFO)
    file_logger.propagate = False  # Don't propagate to root logger
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    file_logger.addHandler(file_handler)
    
    # Console logger for important messages only
    console_logger = logging.getLogger('console_logger')
    console_logger.setLevel(logging.INFO)
    console_logger.propagate = False  # Don't propagate to root logger
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    console_logger.addHandler(console_handler)
    
    logger = file_logger  # Use file logger for detailed logs
    info = console_logger.info  # Use console logger for important info
    
    # Log configuration
    logger.info(f"Configuration loaded from: {args.yaml}")
    logger.info(f"Method: {args.method}")
    logger.info(f"Architecture: {args.architecture}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Log directory: {log_dir}")
    logger.info(f"Checkpoint directory: {checkpoint_dir}")
    
    # Log lambda scheduling configuration
    if getattr(args, 'use_lambda_schedule', False):
        lambda_start = getattr(args, 'lambda_start', 0.01)
        lambda_end = getattr(args, 'lambda_end', 0.1)
        logger.info(f"🔄 Dynamic Lambda Scheduling ENABLED:")
        logger.info(f"   Lambda progression: {lambda_start:.3f} → {lambda_end:.3f} (cosine annealing)")
        logger.info(f"   Training epochs: {args.epochs}")
    else:
        reco_lambda = getattr(args, 'reco_lambda', 0.6)
        logger.info(f"📍 Static Lambda: {reco_lambda:.3f}")
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Initialize wandb if available
    if WANDB_AVAILABLE and getattr(args, 'use_wandb', False):
        wandb.init(
            project=f"spiking-ae-{args.dataset}",
            config=args,
            name=f"{args.method}_{args.architecture}_{current_datetime}"
        )
    
    # Load dataset
    dataset_output = get_dataset(args)
    if len(dataset_output) == 2:
        train_loader, test_loader = dataset_output
        val_loader = test_loader  # Use test loader for validation
        num_classes = 10  # Default for most datasets
    else:
        train_loader, val_loader, test_loader, num_classes = dataset_output
    
    logger.info(f"Dataset loaded. Train: {len(train_loader.dataset)}, Test: {len(test_loader.dataset)}")
    
    # Initialize model
    if args.architecture == 'spiking_cnn_autoencoder':
        # Select model based on dataset
        if args.dataset == "CIFAR10":
            model = SpikingCNNModel_ConvAutoEncoder_CIFAR10(args)
            logger.info("Using 3-layer SNN autoencoder for CIFAR10 (aligned with original CNN)")
        elif args.dataset in ["MNIST", "FashionMNIST"]:
            model = SpikingCNNModel_ConvAutoEncoder_MNIST28(args)
            logger.info(f"Using 28x28-optimized SNN autoencoder for {args.dataset}")
        else:
            model = SpikingCNNModel_ConvAutoEncoder(args)
            logger.info("Using 4-layer SNN autoencoder for larger images")
    else:
        raise ValueError(f"Unknown architecture: {args.architecture}")
    
    model = model.to(device)
    logger.info(f"Model initialized: {args.architecture}")
    
    # Initialize weights
    weight_init = getattr(args, 'weight_init', 'orthogonal')
    init_mean = getattr(args, 'init_mean', 0.0)
    init_std = getattr(args, 'init_std', 0.02)
    initialize_model_weights(model, weight_init, init_mean, init_std, logger)
    
    # Setup loss function based on configuration
    use_ann_loss = getattr(args, 'use_ann_loss', False)
    if use_ann_loss:
        logger.info("🔄 Using ANN autoencoder loss function (C2Loss_ConvAutoEncoder_Legacy)")
        ann_criterion = C2Loss_ConvAutoEncoder_Legacy(args)
        criterion = SpikingToANNLossAdapter(ann_criterion, args)
        logger.info("   Loss function adapter created to handle SNN->ANN format conversion")
    else:
        logger.info("🧠 Using SNN-specific loss function (C2Loss_ConvAutoEncoder_Test)")
        criterion = C2Loss_ConvAutoEncoder_Test()
    
    # Setup optimizers
    if args.optimizer == 'SGD':
        optimizer_F = optim.SGD(model.forward_params, lr=args.lr_F, momentum=args.mmt_F, weight_decay=args.wd_F)
        optimizer_B = optim.SGD(model.backward_params, lr=args.lr_B, momentum=args.mmt_B, weight_decay=args.wd_B)
    elif args.optimizer == 'Adam':
        optimizer_F = optim.Adam(model.forward_params, lr=args.lr_F, weight_decay=args.wd_F)
        optimizer_B = optim.Adam(model.backward_params, lr=args.lr_B, weight_decay=args.wd_B)
    elif args.optimizer == 'AdamW':
        optimizer_F = optim.AdamW(model.forward_params, lr=args.lr_F, weight_decay=args.wd_F)
        optimizer_B = optim.AdamW(model.backward_params, lr=args.lr_B, weight_decay=args.wd_B)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")
    
    # Setup schedulers
    scheduler_F = CosineAnnealingLR(optimizer_F, T_max=args.tmax, eta_min=args.eta_min)
    scheduler_B = CosineAnnealingLR(optimizer_B, T_max=args.tmax, eta_min=args.eta_min)
    
    # Training metrics
    metrics = defaultdict(list)
    best_val_mse = float('inf')  # Keep for logging
    best_fid = float('inf')      # Use FID for best model selection
    
    # FID calculation setup
    image_buffer_for_fid = {'real': [], 'recon': []}
    logger.info(f"Best model selection: Based on FID score (lower is better)")
    
    # Training loop
    logger.info("Starting training...")
    
    # Log image save interval
    save_interval = getattr(args, 'save_image_interval', 10)
    logger.info(f"Image save interval: {save_interval} epochs")
    
    # Log gradient accumulation settings
    accumulation_steps = getattr(args, 'gradient_accumulation_steps', 1)
    if accumulation_steps > 1:
        effective_batch_size = args.batchsize * accumulation_steps
        logger.info(f"Gradient accumulation enabled: {accumulation_steps} steps")
        logger.info(f"Effective batch size: {args.batchsize} × {accumulation_steps} = {effective_batch_size}")
        logger.info(f"Batches per epoch: {len(train_loader)} (will accumulate every {accumulation_steps} batches)")
    else:
        logger.info(f"Gradient accumulation disabled (accumulation_steps=1)")
        logger.info(f"Batch size: {args.batchsize}")
    
    # Terminal start message
    info(f"\n🚀 Starting {args.method} Autoencoder training on {args.dataset}")
    info(f"📊 Architecture: {args.architecture}")
    info(f"🔍 Dataset: {args.dataset} ({args.input_size}×{args.input_size})")
    info(f"⏰ Training started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    info("-" * 60)
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_loss_layer = train_epoch(
            model, criterion, train_loader, optimizer_F, optimizer_B, 
            device, args, metrics, epoch
        )
        
        # Validate
        val_loss, val_mse = validate(model, criterion, val_loader, device, args)
        
        # Step schedulers
        scheduler_F.step()
        scheduler_B.step()
        
        # Store metrics
        metrics['train_loss'].append(train_loss)
        metrics['val_loss'].append(val_loss)
        metrics['val_mse'].append(val_mse)
        
        # Calculate FID for best model evaluation
        current_fid = None
        # Calculate FID: first few epochs + regular intervals + when MSE improves
        fid_interval = getattr(args, 'fid_interval', 10)
        should_calculate_fid = (epoch <= 5) or (epoch % fid_interval == 0) or (val_mse < best_val_mse)
        
        if should_calculate_fid:
            logger.info(f"Accumulating images for FID calculation at epoch {epoch}")
            model.eval()
            with torch.no_grad():
                # Get a batch for FID calculation
                data_iter = iter(val_loader)
                fid_data, _ = next(data_iter)
                fid_data = fid_data.to(device)
                
                # Get reconstruction
                use_readout = getattr(args, 'use_spike_readout', False)
                if use_readout:
                    fid_features = model(fid_data, detach_grad=False, use_prelif_for_loss=False)
                else:
                    fid_features = model(fid_data, detach_grad=False, use_prelif_for_loss=args.use_prelif_for_loss)
                
                fid_reconstruction = fid_features[-1]
                
                # Average over time dimension if needed
                if len(fid_reconstruction.shape) == 5:
                    fid_reconstruction = fid_reconstruction.mean(dim=0)
                if len(fid_data.shape) == 5:
                    fid_data = fid_data.mean(dim=0)
                
                # Clamp to [0, 1] for fair comparison
                fid_reconstruction = torch.clamp(fid_reconstruction, 0, 1)
                fid_data = torch.clamp(fid_data, 0, 1)
                
                # Accumulate images
                image_buffer_for_fid = accumulate_images_for_fid(
                    fid_data, fid_reconstruction, image_buffer_for_fid, max_images=500
                )
                
                # Compute FID if we have enough images  
                if len(image_buffer_for_fid['real']) >= 1:  # At least 1 batch (after accumulation)
                    try:
                        fid_score = compute_fid_from_buffer(image_buffer_for_fid, device)
                        if not np.isnan(fid_score):
                            current_fid = fid_score
                            metrics['fid_score'] = metrics.get('fid_score', []) + [fid_score]
                            logger.info(f"  📊 FID Score: {fid_score:.2f} (lower is better)")
                            info(f"     📊 FID Score: {fid_score:.2f}")
                            
                            # Log to wandb if available
                            if WANDB_AVAILABLE and getattr(args, 'use_wandb', False):
                                wandb.log({'fid_score': fid_score, 'epoch': epoch})
                        else:
                            logger.info(f"  ⚠️  FID calculation failed (numerical issues)")
                    except Exception as e:
                        logger.info(f"  ⚠️  FID calculation error: {str(e)}")
                
                # Reset neuron states
                functional.reset_net(model)
            
            model.train()
        
        # Terminal output (clean and concise) 
        fid_info = f" | FID: {current_fid:.2f}" if current_fid is not None else ""
        print(f"Epoch {epoch:3d}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val MSE: {val_mse:.4f}{fid_info}")
        
        # Detailed logging to file
        logger.info(f"Epoch {epoch} Summary:")
        logger.info(f"  Train Loss: {train_loss:.6f}")
        logger.info(f"  Val Loss: {val_loss:.6f}")
        logger.info(f"  Val MSE: {val_mse:.6f}")
        
        # Log current lambda value if using dynamic scheduling
        if getattr(args, 'use_lambda_schedule', False):
            from utils.loss import compute_dynamic_lambda
            current_lambda = compute_dynamic_lambda(epoch - 1, args.epochs, 
                                                  getattr(args, 'lambda_start', 0.01),
                                                  getattr(args, 'lambda_end', 0.1))
            logger.info(f"  Current Lambda: {current_lambda:.4f}")
        
        # Log layer-wise losses
        layer_loss_str = ", ".join([f"{k}: {v:.4f}" for k, v in train_loss_layer.items()])
        logger.info(f"  Layer losses: {layer_loss_str}")
        
        # Log gradient norms
        if metrics['train_grad_norm_F']:
            avg_grad_norm_F = np.mean(metrics['train_grad_norm_F'])
            logger.info(f"  Avg gradient norm F: {avg_grad_norm_F:.4f}")
        if metrics['train_grad_norm_B']:
            avg_grad_norm_B = np.mean(metrics['train_grad_norm_B'])
            logger.info(f"  Avg gradient norm B: {avg_grad_norm_B:.4f}")
        
        # Log to wandb
        if WANDB_AVAILABLE and getattr(args, 'use_wandb', False):
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_mse': val_mse,
                'lr_F': scheduler_F.get_last_lr()[0],
                'lr_B': scheduler_B.get_last_lr()[0],
                **train_loss_layer
            })
        
        # Update best MSE for logging
        if val_mse < best_val_mse:
            best_val_mse = val_mse
        
        # Save best model based on FID score
        if current_fid is not None and current_fid < best_fid:
            best_fid = current_fid
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_F_state_dict': optimizer_F.state_dict(),
                'optimizer_B_state_dict': optimizer_B.state_dict(),
                'val_mse': val_mse,
                'fid_score': current_fid,
                'args': args
            }
            checkpoint_path = os.path.join(checkpoint_dir, f'best_model_epoch_{epoch}_fid_{current_fid:.2f}.pth')
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"  🎉 NEW BEST! FID improved to {current_fid:.2f} (MSE: {val_mse:.4f})")
            logger.info(f"  💾 Checkpoint saved: {checkpoint_path}")
            info(f"     🎉 New best FID: {current_fid:.2f} - Model saved!")
            
            # Generate and save sample reconstructions when achieving best model
            generate_reconstruction_images(model, val_loader, device, args, epoch, log_dir)
        
        # Also generate images at regular intervals (remove elif to ensure it runs)
        if epoch % args.save_image_interval == 0:
            logger.info(f"  Generating reconstruction images for epoch {epoch} (interval={args.save_image_interval})")
            generate_reconstruction_images(model, val_loader, device, args, epoch, log_dir)
    
    # Final test
    info("\n" + "="*60)
    info("Training completed. Running final test...")
    test_loss, test_mse = validate(model, criterion, test_loader, device, args)
    logger.info(f"Final Test Loss: {test_loss:.4f}, Test MSE: {test_mse:.4f}")
    
    # Save final model
    final_checkpoint = {
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_F_state_dict': optimizer_F.state_dict(),
        'optimizer_B_state_dict': optimizer_B.state_dict(),
        'test_mse': test_mse,
        'args': args
    }
    final_checkpoint_path = os.path.join(checkpoint_dir, f'final_model_epoch_{args.epochs}_mse_{test_mse:.4f}.pth')
    torch.save(final_checkpoint, final_checkpoint_path)
    logger.info(f"Final model checkpoint saved to {final_checkpoint_path}")
    
    # Generate final reconstruction images
    logger.info("Generating final reconstruction images...")
    generate_reconstruction_images(model, test_loader, device, args, args.epochs, log_dir, is_final=True)
    
    # Terminal output (prominent display)
    print("\n" + "="*60)
    print("🎯 FINAL RESULTS")
    print("="*60)
    print(f"Best Val MSE: {best_val_mse:.4f}")
    print(f"Final Test MSE: {test_mse:.4f}")
    if best_fid != float('inf'):
        print(f"Best FID Score: {best_fid:.2f} (model selection criterion)")
    if 'fid_score' in metrics and metrics['fid_score']:
        final_fid = metrics['fid_score'][-1]
        print(f"Final FID Score: {final_fid:.2f}")
    print(f"Checkpoint saved to: {checkpoint_dir}")
    print(f"Logs saved to: {log_dir}")
    print("="*60)
    
    # Close wandb
    if WANDB_AVAILABLE and getattr(args, 'use_wandb', False):
        wandb.finish()


if __name__ == "__main__":
    main()