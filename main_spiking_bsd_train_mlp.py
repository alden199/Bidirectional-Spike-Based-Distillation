import os
import argparse
import yaml
import logging
import sys
import time
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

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

from dataset.dataloaders_mlp import get_dataset
from dataset.transforms import data_transform
from models.spiking_models import SpikingLinearModel_MNIST, SpikingLinearModel_CIFAR10, SpikingLinearModel_CIFAR100, SpikingLinearModel_Custom
from utils.loss import C2Loss_Classification, C2Loss_Classification_CNN_Test, gradient_centralization
# from utils.label_encoding import create_latin_square_label_encodings, compute_cosine_similarity_accuracy, compute_spatial_softmax_cross_entropy_loss

# Import SpikingJelly functional for reset_net
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'spikingjelly'))
from spikingjelly.activation_based import functional

# Argument Parser (define first)
parser = argparse.ArgumentParser(description='Spiking BSD Training')
parser.add_argument('--yaml', type=str, default="./yaml/spiking_mlp_bsd.yaml", help='Path to the YAML configuration file')

# Basic parameters
parser.add_argument('--dataset', type=str, default='MNIST', choices=['MNIST', 'FashionMNIST', 'CIFAR10', 'CIFAR100'], help='Dataset name')
parser.add_argument('--architecture', type=str, default='simple_linear', help='Model architecture')
parser.add_argument('--method', type=str, default='BSD', choices=['BSD', 'BP'], help='Training method')
parser.add_argument('--act_F', type=str, default='relu', help='Forward activation function')
parser.add_argument('--act_B', type=str, default='relu', help='Backward activation function')
parser.add_argument('--bias_init', type=str, default='zero', help='Bias initialization')
parser.add_argument('--weight_init', type=str, default='default', choices=['default', 'normal', 'xavier', 'kaiming'], help='Weight initialization method')
parser.add_argument('--init_std', type=float, default=0.02, help='Standard deviation for normal initialization')
parser.add_argument('--init_mean', type=float, default=0.0, help='Mean for normal initialization')
parser.add_argument('--GradC', type=int, default=1, help='Gradient centralization')

# Training parameters
parser.add_argument('--batchsize', type=int, default=256, help='Batch size')
parser.add_argument('--lr_F', type=float, default=1.0, help='Forward learning rate')
parser.add_argument('--lr_B', type=float, default=1.0, help='Backward learning rate')
parser.add_argument('--wd_F', type=float, default=0.0, help='Forward weight decay')
parser.add_argument('--wd_B', type=float, default=0.0, help='Backward weight decay')
parser.add_argument('--mmt_F', type=float, default=0.9, help='Forward momentum')
parser.add_argument('--mmt_B', type=float, default=0.9, help='Backward momentum')
parser.add_argument('--fw_bn', type=int, default=0, help='Forward batch normalization')
parser.add_argument('--bw_bn', type=int, default=0, help='Backward batch normalization')
parser.add_argument('--grad_clip_F', type=float, default=1, help='Gradient clipping for forward pass')
parser.add_argument('--grad_clip_B', type=float, default=1, help='Gradient clipping for backward pass')
parser.add_argument('--warmup', type=int, default=0, help='Warmup steps')
parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
parser.add_argument('--seed', type=int, default=42, help='Random seed')
parser.add_argument('--filter_target', type=float, default=0, help='Filter target')
parser.add_argument('--loss_scale_C', type=float, default=0.5, help='Loss scale for BSD')
parser.add_argument('--loss_scale_ssl', type=float, default=0.5, help='SSL loss scale')
parser.add_argument('--tmax', type=int, default=0, help='Cosine annealing T_max')
parser.add_argument('--eta_min', type=float, default=0.0, help='Cosine annealing eta_min')

# Three-Term Loss Configuration 
parser.add_argument('--use_three_term_loss', type=bool, default=False, help='Use three-term loss instead of original BSD matrix constraint')
parser.add_argument('--three_term_inv_weight', type=float, default=2.0, help='Three-term invariance (alignment) weight')
parser.add_argument('--three_term_var_weight', type=float, default=2.0, help='Three-term variance regularization weight')
parser.add_argument('--three_term_cov_weight', type=float, default=1.0, help='Three-term covariance regularization weight')
parser.add_argument('--three_term_gamma', type=float, default=1.0, help='Three-term variance threshold')
parser.add_argument('--three_term_infonce_temperature', type=float, default=0.1, help='InfoNCE temperature parameter')
parser.add_argument('--three_term_mse_start_ratio', type=float, default=1.0, help='Initial MSE ratio in MSE/InfoNCE mixing (1.0 = 100% MSE)')
parser.add_argument('--three_term_mse_end_ratio', type=float, default=0.0, help='Final MSE ratio in MSE/InfoNCE mixing (0.0 = 0% MSE)')

# ReCo (Relaxed Contrastive) Loss Configuration (点积版本InfoNCE替代，无归一化)
parser.add_argument('--three_term_use_relaxed_contrastive', action='store_true', help='Use ReCo loss instead of InfoNCE for contrastive loss')
parser.add_argument('--three_term_reco_lambda', type=float, default=0.6, help='Lambda parameter for ReCo loss balancing positive/negative terms')

# WandB Configuration
parser.add_argument('--wandb_tags', type=str, nargs='*', default=[], help='WandB tags for the run')
parser.add_argument('--wandb_notes', type=str, default='', help='WandB run notes')

# Learning rate scheduler parameters
parser.add_argument('--lr_scheduler', type=str, default='none', choices=['none', 'step', 'cosine'], help='Learning rate scheduler type')
parser.add_argument('--lr_step_size', type=int, default=5, help='Step size for StepLR scheduler (every N epochs)')
parser.add_argument('--lr_gamma', type=float, default=0.7, help='Multiplicative factor for learning rate decay in StepLR')

# Early stopping parameters
parser.add_argument('--early_stopping', action='store_true', help='Enable early stopping based on validation accuracy')
parser.add_argument('--patience', type=int, default=10, help='Number of epochs to wait for validation improvement before early stopping')

# Data augmentation parameters
parser.add_argument('--use_augment', action='store_true', help='Enable RandAugment data augmentation for training')
parser.add_argument('--augment_magnitude', type=int, default=4, help='Magnitude for RandAugment data augmentation (0-30, default: 4)')

# Label encoding parameters
parser.add_argument('--use_label_encoding', action='store_true', help='Enable Latin Square based label encoding instead of one-hot')
parser.add_argument('--encoding_dim', type=int, default=128, help='Dimension of Latin Square label encoding (L)')
parser.add_argument('--encoding_sparsity', type=float, default=0.3, help='Sparsity level for label encoding (0.0-1.0)')
# Removed use_spatial_loss and final_layer_weight - not used in three-term loss implementation

# Spiking-specific parameters
parser.add_argument('--tau', type=float, default=2.0, help='LIF neuron time constant')
parser.add_argument('--time_steps', type=int, default=4, help='Number of time steps for spiking simulation')
parser.add_argument('--v_threshold_forward', type=float, default=1.0, help='Forward network LIF neuron threshold voltage')
parser.add_argument('--v_threshold_backward', type=float, default=1.0, help='Backward network LIF neuron threshold voltage')
parser.add_argument('--atan_alpha', type=float, default=2.0, help='ATan surrogate function alpha parameter')
parser.add_argument('--loss_type', type=str, default='default', choices=['default', 'mse', 'cosine', 'l1', 'smooth_l1', 'bce', 'kl'], help='Loss function type: default (BSD similarity matrix), mse (element-wise MSE), cosine (cosine similarity), l1 (L1 loss), smooth_l1 (Huber loss), bce (Binary Cross Entropy), kl (KL Divergence)')
parser.add_argument('--backend', type=str, default='cupy', choices=['torch', 'cupy'], help='Backend for spiking neurons (torch or cupy)')
parser.add_argument('--amp', action='store_true', help='Use automatic mixed precision with cupy backend')

# Network architecture parameters
parser.add_argument('--architecture_layers', type=str, default=None, help='Custom network architecture as comma-separated list, e.g., "784,1024,512,10"')

# Wandb parameters
parser.add_argument('--use_wandb', action='store_true', help='Use wandb for logging')
parser.add_argument('--wandb_project', type=str, default='spiking-bsd', help='Wandb project name')
parser.add_argument('--wandb_name', type=str, default=None, help='Wandb run name')

args, _ = parser.parse_known_args()

# Load YAML config if provided
if hasattr(args, 'yaml') and args.yaml:
    with open(args.yaml, 'r') as file:
        yaml_config = yaml.safe_load(file)
    
    # Set default arguments from YAML (safely handle missing keys)
    if 'method' in yaml_config:
        parser.set_defaults(**yaml_config['method'])
    if 'dataset' in yaml_config:
        parser.set_defaults(**yaml_config['dataset'])
    if 'training' in yaml_config:
        parser.set_defaults(**yaml_config['training'])
    if 'spiking' in yaml_config:
        parser.set_defaults(**yaml_config['spiking'])
    if 'wandb' in yaml_config:
        parser.set_defaults(**yaml_config['wandb'])
    if 'architecture' in yaml_config:
        parser.set_defaults(**yaml_config['architecture'])
    if 'augmentation' in yaml_config:
        parser.set_defaults(**yaml_config['augmentation'])
    if 'label_encoding' in yaml_config:
        parser.set_defaults(**yaml_config['label_encoding'])
    
    # Re-parse arguments with YAML defaults
    args, _ = parser.parse_known_args()

# Set up logging with dataset-specific directory structure (after args are parsed)
current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
log_dir = f'logs/spiking_mlp_{args.dataset.lower()}/{current_datetime}'
checkpoint_dir = f'checkpoints/spiking_mlp_{args.dataset.lower()}/{current_datetime}'
os.makedirs(log_dir, exist_ok=True)
os.makedirs(checkpoint_dir, exist_ok=True)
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

# Weight alignment and spike alignment tracking
weight_alignment_data = defaultdict(list)  # {layer_name: [alignment_values]}
spike_alignment_data = defaultdict(list)  # {layer_name: [alignment_values]}
epoch_list = []
spike_epoch_list = []

logger.info(f"Spiking BSD Configuration: {args}")

def log_gradients(model, logger, step):
    """Log gradient magnitudes for forward and backward networks by layer"""
    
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

def log_activations(spike_activations, spike_signals, logger, step):
    """Log spike activation statistics (should be 0-1 spikes)"""
    logger.info(f"Step {step} - Spike Activation Statistics (LIF Sparsity):")
    
    # Log forward spike activations
    for i, act in enumerate(spike_activations):
        if act is not None and isinstance(act, torch.Tensor):
            min_val = act.min().item()
            max_val = act.max().item() 
            mean_val = act.mean().item()  # This is the firing rate for 0-1 spikes
            std_val = act.std().item()
            sparsity = (act == 0).float().mean().item()  # Proportion of zeros
            firing_rate = mean_val  # For 0-1 spikes, firing rate = mean
            logger.info(f"  Forward Spike[{i}] - Shape: {act.shape}, Min: {min_val:.1f}, Max: {max_val:.1f}")
            logger.info(f"                    Firing Rate: {firing_rate:.4f}, Std: {std_val:.4f}, Sparsity: {sparsity:.4f}")
    
    # Log backward spike signals (only for BSD mode)
    if spike_signals is not None:
        for i, sig in enumerate(spike_signals):
            if sig is not None and isinstance(sig, torch.Tensor):
                min_val = sig.min().item()
                max_val = sig.max().item()
                mean_val = sig.mean().item()  # This is the firing rate for 0-1 spikes
                std_val = sig.std().item()
                sparsity = (sig == 0).float().mean().item()  # Proportion of zeros
                firing_rate = mean_val  # For 0-1 spikes, firing rate = mean
                logger.info(f"  Backward Spike[{i}] - Shape: {sig.shape}, Min: {min_val:.1f}, Max: {max_val:.1f}")
                logger.info(f"                     Firing Rate: {firing_rate:.4f}, Std: {std_val:.4f}, Sparsity: {sparsity:.4f}")
    
    # Log detailed LIF firing rates for each layer
    logger.info(f"Step {step} - Detailed LIF Firing Rate Analysis:")
    for i, act in enumerate(spike_activations):
        if act is not None and isinstance(act, torch.Tensor) and len(act.shape) >= 3:  # Has time dimension
            # Calculate firing rate per time step (for 0-1 spikes, mean = firing rate)
            time_firing_rates = []
            for t in range(act.shape[0]):  # For each time step
                t_firing_rate = act[t].mean().item()  # For 0-1 spikes, mean = firing rate
                time_firing_rates.append(t_firing_rate)
            
            avg_time_firing = sum(time_firing_rates) / len(time_firing_rates)
            logger.info(f"  Forward Layer {i}: Per-timestep firing rates: {[f'{rate:.3f}' for rate in time_firing_rates]}")
            logger.info(f"  Forward Layer {i}: Average firing rate across time: {avg_time_firing:.4f} ({avg_time_firing*100:.2f}%)")
    
    for i, sig in enumerate(spike_signals):
        if sig is not None and isinstance(sig, torch.Tensor) and len(sig.shape) >= 3:  # Has time dimension
            # Calculate firing rate per time step (for 0-1 spikes, mean = firing rate)
            time_firing_rates = []
            for t in range(sig.shape[0]):  # For each time step
                t_firing_rate = sig[t].mean().item()  # For 0-1 spikes, mean = firing rate
                time_firing_rates.append(t_firing_rate)
            
            avg_time_firing = sum(time_firing_rates) / len(time_firing_rates)
            logger.info(f"  Backward Layer {i}: Per-timestep firing rates: {[f'{rate:.3f}' for rate in time_firing_rates]}")
            logger.info(f"  Backward Layer {i}: Average firing rate across time: {avg_time_firing:.4f} ({avg_time_firing*100:.2f}%)")

def compute_weight_alignment(model):
    """计算前向反向网络权重的cosine similarity"""
    alignments = {}
    
    if hasattr(model, 'layers'):
        # For SpikingLinearModel_Custom
        for i, layer in enumerate(model.layers):
            # 前向权重: [out_features, in_features]
            # 反向权重: [in_features, out_features] 
            fw_weight = layer.forward_layer.weight.data.flatten()  # [out*in]
            bw_weight = layer.backward_layer.weight.data.T.flatten()  # [out*in] (transpose后flatten)
            
            # 计算cosine similarity
            cos_sim = F.cosine_similarity(fw_weight.unsqueeze(0), bw_weight.unsqueeze(0))
            alignments[f'layer_{i}'] = cos_sim.item()
    else:
        # For SpikingLinearModel_MNIST, CIFAR10, etc.
        layers = [model.enc1, model.enc2, model.enc3, model.enc4, model.enc5, model.output]
        layer_names = ['enc1', 'enc2', 'enc3', 'enc4', 'enc5', 'output']
        
        for layer, name in zip(layers, layer_names):
            fw_weight = layer.forward_layer.weight.data.flatten()
            bw_weight = layer.backward_layer.weight.data.T.flatten()
            
            cos_sim = F.cosine_similarity(fw_weight.unsqueeze(0), bw_weight.unsqueeze(0))
            alignments[name] = cos_sim.item()
    
    return alignments

def compute_spike_alignment(activations_spikes, signals_spikes):
    """计算LIF输出脉冲的Hamming相似度"""
    alignments = {}
    
    # 只处理中间层（跳过第一层input和最后一层output，因为它们不经过LIF）
    for i, (act, sig) in enumerate(zip(activations_spikes, signals_spikes)):
        if (act is not None and sig is not None and 
            isinstance(act, torch.Tensor) and isinstance(sig, torch.Tensor) and
            len(act.shape) >= 3 and len(sig.shape) >= 3):
            
            # 跳过第一层(input)和最后一层(output)，只处理中间的LIF层
            if i == 0 or i == len(activations_spikes) - 1:
                continue
                
            # 验证LIF输出是否为0-1脉冲，如果不是则报错
            act_unique = torch.unique(act)
            sig_unique = torch.unique(sig)
            
            if not (torch.all((act_unique == 0) | (act_unique == 1)) and torch.all((sig_unique == 0) | (sig_unique == 1))):
                raise ValueError(f"Layer {i}: LIF outputs are not 0-1 spikes! Act values: {act_unique.tolist()}, Sig values: {sig_unique.tolist()}")
            
            # 计算Hamming相似度 (相同位置的匹配比例)
            matches = (act == sig).float()
            hamming_similarity = matches.mean().item()
            
            alignments[f'hidden_layer_{i}'] = hamming_similarity
    
    return alignments

def plot_weight_alignment(weight_data, save_path):
    """绘制weight alignment折线图"""
    plt.figure(figsize=(12, 8))
    
    for layer_name, values in weight_data.items():
        plt.plot(epoch_list, values, marker='o', linewidth=2, label=layer_name)
    
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Cosine Similarity', fontsize=14)
    plt.title('Weight Alignment Between Forward and Backward Networks', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Weight alignment plot saved to {save_path}")

def plot_spike_alignment(spike_data, save_path):
    """绘制spike alignment热力图"""
    if not spike_data or not spike_epoch_list:
        logger.warning("No spike alignment data to plot")
        return
    
    # 准备数据矩阵
    layer_names = list(spike_data.keys())
    data_matrix = np.array([spike_data[layer] for layer in layer_names])
    
    # 动态调整颜色范围以增强对比度
    data_min = np.min(data_matrix)
    data_max = np.max(data_matrix)
    data_range = data_max - data_min
    
    # 如果数据范围很小，扩展颜色范围以增强对比
    if data_range < 0.3:
        center = (data_min + data_max) / 2
        vmin = max(0, center - 0.2)
        vmax = min(1, center + 0.2)
    else:
        vmin = max(0, data_min - 0.05)
        vmax = min(1, data_max + 0.05)
    
    plt.figure(figsize=(14, 8))
    
    # 使用更高对比度的颜色映射
    sns.heatmap(data_matrix, 
                xticklabels=spike_epoch_list,
                yticklabels=layer_names,
                annot=True, 
                fmt='.3f',
                cmap='RdYlBu_r',  # 保持原色彩方案但调整范围
                vmin=vmin, vmax=vmax,
                cbar_kws={'label': 'Hamming Similarity'})
    
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Layer', fontsize=14)
    plt.title('Spike Alignment Between Forward and Backward Networks\n(Hamming Similarity)', 
              fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Spike alignment plot saved to {save_path}")
    logger.info(f"Spike alignment color range: [{vmin:.3f}, {vmax:.3f}] (data range: [{data_min:.3f}, {data_max:.3f}])")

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

# Set up wandb
if args.use_wandb:
    run_name = args.wandb_name if args.wandb_name else f"{args.dataset}_{args.method}_spiking_T{args.time_steps}_tau{args.tau}_vth{args.v_threshold_forward}"
    wandb.init(project=args.wandb_project, name=run_name, config=args)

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

train_loader, test_loader = get_dataset(args)

# Determine number of classes based on dataset (not architecture)
if args.dataset in ["MNIST", "FashionMNIST"]:
    num_classes = 10
elif args.dataset == "CIFAR10":
    num_classes = 10  
elif args.dataset == "SVHN":
    num_classes = 10
elif args.dataset == "CIFAR100":
    num_classes = 100
else:
    raise ValueError(f"Unsupported dataset: {args.dataset}")

# Set base architecture
if hasattr(args, 'architecture_layers') and args.architecture_layers is not None:
    base_architecture = args.architecture_layers
else:
    # Use predefined architectures
    if args.dataset in ["MNIST", "FashionMNIST"]:
        base_architecture = "784,256,256,256,256,256,10"
    elif args.dataset == "CIFAR10":
        base_architecture = "3072,1024,1024,1024,10"
    elif args.dataset == "SVHN":
        base_architecture = "3072,1024,1024,1024,10"  # Same as CIFAR10
    elif args.dataset == "CIFAR100":
        base_architecture = "3072,1024,1024,1024,100"
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

# Handle label encoding
label_encodings = None
encoding_output_dim = num_classes  # Default output dimension

if getattr(args, 'use_label_encoding', False):
    logger.info("Creating Latin Square label encodings...")
    
    # Create label encodings
    label_encodings, position_owner = create_latin_square_label_encodings(
        num_classes=num_classes,
        timesteps=args.time_steps, 
        encoding_dim=args.encoding_dim,
        sparsity=args.encoding_sparsity,
        device=args.device
    )
    
    # Update output dimension to match encoding
    encoding_output_dim = args.encoding_dim
    
    # Log encoding statistics
    logger.info(f"Label encodings shape: {label_encodings.shape}")
    logger.info(f"Encoding dimension: {args.encoding_dim}, Sparsity: {args.encoding_sparsity}")
    
    # Verify orthogonality
    total_overlaps = 0
    for i in range(num_classes):
        for j in range(i+1, num_classes):
            overlap = torch.sum(label_encodings[i] * label_encodings[j]).item()
            total_overlaps += overlap
    logger.info(f"Label encoding orthogonality check - Total overlaps: {total_overlaps} (should be 0)")
    
    # Store label encodings in args for later use
    args.label_encodings = label_encodings
    
    # Print detailed label encodings for debugging
    logger.info("=" * 80)
    logger.info("DETAILED LABEL ENCODINGS (Latin Square Method)")
    logger.info("=" * 80)
    
    for class_id in range(num_classes):
        # Calculate actual sparsity for this class (aligned with LIF neuron definition)
        num_active = int(torch.sum(label_encodings[class_id]).item())
        total_elements = args.time_steps * args.encoding_dim  
        actual_activation_rate = num_active / total_elements
        actual_sparsity = 1 - actual_activation_rate  # Sparsity = 1 - activation_rate
        
        # Expected activation rate and activations
        expected_activation_rate = 1 - args.encoding_sparsity 
        expected_activations = int(expected_activation_rate * total_elements)
        
        logger.info(f"\n📋 CLASS {class_id} ENCODING MATRIX ({args.time_steps}×{args.encoding_dim}):")
        logger.info(f"   Target sparsity: {args.encoding_sparsity:.3f} (expected {expected_activations} activations)")
        logger.info(f"   Actual sparsity: {actual_sparsity:.3f} ({num_active}/{total_elements} activations)")
        if abs(actual_sparsity - args.encoding_sparsity) > 0.01:  # Threshold for warning
            logger.info(f"   ⚠️  Sparsity deviation: {actual_sparsity - args.encoding_sparsity:+.3f}")
        
        class_encoding = label_encodings[class_id].cpu().numpy()  # [T, L]
        
        # Print column headers (encoding dimension indices)
        header = "    Time "
        for d in range(min(args.encoding_dim, 50)):  # Limit to first 50 dimensions for readability
            header += f"{d:3d}"
        if args.encoding_dim > 50:
            header += "..."
        logger.info(header)
        
        # Print each time step as a row
        for t in range(args.time_steps):
            row_str = f"    T{t:2d}:  "
            for d in range(min(args.encoding_dim, 50)):  # Limit to first 50 dimensions
                if class_encoding[t, d] == 1.0:
                    row_str += " ●"  # Filled circle for activated positions
                else:
                    row_str += " ·"  # Dot for inactive positions
            if args.encoding_dim > 50:
                row_str += "..."
            logger.info(row_str)
            
        # Print activation positions for this class
        activated_positions = []
        for t in range(args.time_steps):
            for d in range(args.encoding_dim):
                if class_encoding[t, d] == 1.0:
                    activated_positions.append(f"({t},{d})")
        
        logger.info(f"    Activated positions: {', '.join(activated_positions[:20])}")  # Show first 20
        if len(activated_positions) > 20:
            logger.info(f"    ... and {len(activated_positions)-20} more positions")
    
    # Print position ownership matrix
    logger.info(f"\n🗺️  POSITION OWNERSHIP MATRIX ({args.time_steps}×{args.encoding_dim}):")
    logger.info("   (Shows which class owns each time-space position)")
    
    ownership_matrix = position_owner.cpu().numpy()
    
    # Print column headers
    header = "    Time "
    for d in range(min(args.encoding_dim, 50)):
        header += f"{d:3d}"
    if args.encoding_dim > 50:
        header += "..."
    logger.info(header)
    
    # Print each time step
    for t in range(args.time_steps):
        row_str = f"    T{t:2d}:  "
        for d in range(min(args.encoding_dim, 50)):
            row_str += f"{ownership_matrix[t, d]:3d}"
        if args.encoding_dim > 50:
            row_str += "..."
        logger.info(row_str)
    
    # Verify orthogonality with detailed statistics
    logger.info(f"\n🔍 ORTHOGONALITY VERIFICATION:")
    overlap_matrix = torch.zeros(num_classes, num_classes)
    for i in range(num_classes):
        for j in range(num_classes):
            overlap = torch.sum(label_encodings[i] * label_encodings[j]).item()
            overlap_matrix[i, j] = overlap
            if i != j and overlap > 0:
                logger.info(f"   ⚠️  Classes {i} and {j} overlap at {int(overlap)} positions")
    
    if torch.sum(overlap_matrix - torch.diag(torch.diag(overlap_matrix))).item() == 0:
        logger.info("   ✅ Perfect orthogonality: No overlaps between different classes")
    else:
        logger.info("   ❌ Orthogonality violated: Some classes have overlapping positions")
    
    # Overall sparsity statistics
    logger.info(f"\n📊 OVERALL SPARSITY STATISTICS:")
    all_sparsities = []
    total_activations = 0
    for class_id in range(num_classes):
        num_active = int(torch.sum(label_encodings[class_id]).item())
        total_elements = args.time_steps * args.encoding_dim
        class_sparsity = num_active / total_elements
        all_sparsities.append(class_sparsity)
        total_activations += num_active
    
    mean_sparsity = sum(all_sparsities) / len(all_sparsities)
    min_sparsity = min(all_sparsities)
    max_sparsity = max(all_sparsities)
    total_possible = num_classes * args.time_steps * args.encoding_dim
    overall_usage = total_activations / total_possible
    
    logger.info(f"   Target sparsity per class: {args.encoding_sparsity:.3f}")
    logger.info(f"   Actual sparsity range: {min_sparsity:.3f} - {max_sparsity:.3f}")
    logger.info(f"   Mean actual sparsity: {mean_sparsity:.3f}")
    logger.info(f"   Total space usage: {overall_usage:.3f} ({total_activations}/{total_possible})")
    logger.info(f"   Sparsity variance: {sum((s - mean_sparsity)**2 for s in all_sparsities)/len(all_sparsities):.6f}")
    
    logger.info("=" * 80)

# Modify architecture for label encoding if needed
if getattr(args, 'use_label_encoding', False):
    if hasattr(args, 'architecture_layers') and args.architecture_layers is not None:
        # Replace the last layer dimension with encoding_dim
        layer_sizes = [int(x.strip()) for x in args.architecture_layers.split(',')]
        layer_sizes[-1] = encoding_output_dim
        modified_architecture = ','.join(map(str, layer_sizes))
        args.architecture_layers = modified_architecture
        logger.info(f"Modified architecture for label encoding: {modified_architecture}")

# Define the spiking model
if hasattr(args, 'architecture_layers') and args.architecture_layers is not None:
    # Use custom architecture
    model = SpikingLinearModel_Custom(args).to(args.device)
    # Get updated layer sizes
    layer_sizes = [int(x.strip()) for x in args.architecture_layers.split(',')]
else:
    # Use predefined architectures
    if getattr(args, 'use_label_encoding', False):
        raise ValueError("Label encoding is only supported with custom architectures. Please use --architecture_layers.")
    
    if args.architecture == "simple_linear" and args.dataset == "MNIST":
        model = SpikingLinearModel_MNIST(args).to(args.device)
        num_classes = 10
    elif args.architecture == "simple_linear" and args.dataset == "FashionMNIST":
        model = SpikingLinearModel_MNIST(args).to(args.device)
        num_classes = 10
    elif args.architecture == "simple_linear" and args.dataset == "CIFAR10":
        model = SpikingLinearModel_CIFAR10(args).to(args.device)
        num_classes = 10
    elif args.architecture == "simple_linear" and args.dataset == "SVHN":
        model = SpikingLinearModel_CIFAR10(args).to(args.device)  # Use same model as CIFAR10
        num_classes = 10
    elif args.architecture == "simple_linear" and args.dataset == "CIFAR100":
        model = SpikingLinearModel_CIFAR100(args).to(args.device)
        num_classes = 100
    else:
        raise ValueError(f"Unsupported combination: {args.architecture} + {args.dataset}")

# Update args with number of classes for loss computation
args.num_classes = num_classes

# Read pre-LIF configuration
args.use_prelif_for_loss = getattr(args, 'use_prelif_for_loss', False)

# Define loss functions
criterion = C2Loss_Classification(args)  # For BSD mode
CELoss = nn.CrossEntropyLoss()           # For BP mode

# Define optimizers based on config
optimizer_type = getattr(args, 'optimizer', 'SGD')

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
elif args.lr_scheduler == 'cosine' or (hasattr(args, 'tmax') and args.tmax != 0):
    T_max = args.tmax if hasattr(args, 'tmax') and args.tmax != 0 else args.epochs
    forward_scheduler = CosineAnnealingLR(forward_optimizer, T_max=T_max, eta_min=args.eta_min)
    backward_scheduler = CosineAnnealingLR(backward_optimizer, T_max=T_max, eta_min=args.eta_min)
    logger.info(f"Using CosineAnnealingLR scheduler: T_max={T_max}, eta_min={args.eta_min}")
else:
    logger.info("No learning rate scheduler used")

# Define loss function
criterion = C2Loss_Classification_CNN_Test(args)
CELoss = nn.CrossEntropyLoss()

# Define fixed target classes based on the model's output size
T10 = torch.Tensor([i for i in range(num_classes)]).long().to(device)
args.T10 = T10

# Helper function to create batch one-hot encoding
def create_batch_onehot(targets, num_classes, device):
    """
    Create one-hot encoding for the current batch targets.
    Args:
        targets: batch targets [n]
        num_classes: number of classes
        device: target device
    Returns:
        one-hot matrix [n, num_classes]
    """
    batch_size = len(targets)
    # Ensure targets are on the correct device
    targets = targets.to(device)
    one_hot = torch.zeros(batch_size, num_classes, dtype=torch.float32, device=device)
    one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
    return one_hot

# Training loop
best_test_loss = np.inf
best_test_acc = 0.0
args.train_steps = 0

# Early stopping setup
early_stopping_counter = 0
best_test_acc_for_patience = 0.0

logger.info(f"Starting Spiking BSD Training...")
logger.info(f"Model: {type(model).__name__}")
if hasattr(model, 'layer_sizes'):
    logger.info(f"Network architecture: {' -> '.join(map(str, model.layer_sizes))}")
logger.info(f"Number of classes: {num_classes}")
logger.info(f"Backend: {args.backend}")
logger.info(f"Time steps: {args.time_steps}, Tau: {args.tau}, V_threshold_forward: {args.v_threshold_forward}, V_threshold_backward: {args.v_threshold_backward}")
logger.info(f"Loss type: {args.loss_type}")
# Log data augmentation settings
augment_status = f"Data augmentation: {'Enabled' if getattr(args, 'use_augment', False) else 'Disabled'}"
if getattr(args, 'use_augment', False):
    augment_status += f" (RandAugment magnitude: {getattr(args, 'augment_magnitude', 4)})"
logger.info(augment_status)

# Log label encoding settings  
if getattr(args, 'use_label_encoding', False):
    logger.info(f"Label encoding enabled: dimension={args.encoding_dim}, sparsity={args.encoding_sparsity}")
    logger.info("Loss mode: Three-term loss for all layers + MSE final layer matching")

# Log weight initialization settings
weight_init = getattr(args, 'weight_init', 'default')
if weight_init == 'normal':
    init_mean = getattr(args, 'init_mean', 0.0)
    init_std = getattr(args, 'init_std', 0.02)
    logger.info(f"Weight initialization: Normal distribution (mean={init_mean}, std={init_std})")
elif weight_init == 'xavier':
    logger.info("Weight initialization: Xavier/Glorot uniform")
elif weight_init == 'kaiming':
    logger.info("Weight initialization: Kaiming/He uniform (ReLU optimized)")
else:
    logger.info("Weight initialization: SpikingJelly default (typically Kaiming)")
label_encoding_status = f"Label encoding: {'Enabled' if getattr(args, 'use_label_encoding', False) else 'Disabled (using one-hot)'}"
if getattr(args, 'use_label_encoding', False):
    label_encoding_status += f" (Dim: {args.encoding_dim}, Sparsity: {args.encoding_sparsity})"
logger.info(label_encoding_status)
if scaler:
    logger.info(f"Using AMP with {args.backend} backend")

for args.epoch in range(args.epochs):
    
    # Training loop
    model.train()
    train_loss, train_counter = 0, 0
    train_acc = 0
    epoch_start_time = time.time()
    total_batches = len(train_loader)
    epoch_activations, epoch_signals = None, None  # Initialize for logging
    epoch_activations_spikes, epoch_signals_spikes = None, None  # Initialize for spike alignment
    
    for batch_idx, (data, target) in enumerate(train_loader):
        batch_start_time = time.time()
        # BSD training logic: Forward processes samples, Backward processes current batch one-hot labels  
        # Forward: sample data, Backward: batch one-hot encoding
        data_fw = data.view(len(data), -1)
        
        # Create backward network input: label encoding or one-hot
        if getattr(args, 'use_label_encoding', False):
            # Use label encoding: select encodings for batch targets
            batch_label_encodings = args.label_encodings[target]  # [N, T, L]
            # Convert from [N, T, L] to [T, N, L] for time-first format
            data_bw = batch_label_encodings.permute(1, 0, 2).to(args.device)
        else:
            # Create one-hot encoding for current batch targets
            data_bw = create_batch_onehot(target, num_classes, args.device)
        
        # Use autocast for mixed precision if scaler is available
        with autocast(enabled=(scaler is not None)):
            if args.method == "BSD":
                # Forward pass through spiking networks
                if args.use_prelif_for_loss:
                    activations, activations_spikes = model(data_fw.to(args.device), detach_grad=True, use_prelif_for_loss=True)
                else:
                    activations = model(data_fw.to(args.device), detach_grad=True, use_prelif_for_loss=False)
                    activations_spikes = None
                
                # Backward pass through spiking networks (use batch one-hot encoding)
                if args.use_prelif_for_loss:
                    signals, signals_spikes = model.reverse(data_bw.to(args.device), detach_grad=True, use_prelif_for_loss=True)
                else:
                    signals = model.reverse(data_bw.to(args.device), detach_grad=True, use_prelif_for_loss=False)
                    signals_spikes = None
                
                # Process tensors for BSD loss
                activations_for_loss = []
                for i, act in enumerate(activations):
                    if isinstance(act, torch.Tensor) and len(act.shape) >= 3:  # Has time dimension
                        if getattr(args, 'use_label_encoding', False):
                            # For label encoding: [T, N, ...] → [N, T, ...] (keep time dimension)
                            act_processed = act.permute(1, 0, *range(2, len(act.shape)))
                        else:
                            # For one-hot: Time average [T, N, ...] → [N, ...]
                            act_processed = act.mean(dim=0)
                        activations_for_loss.append(act_processed)
                    else:
                        activations_for_loss.append(act)
                
                signals_for_loss = []
                for i, sig in enumerate(signals):
                    if isinstance(sig, torch.Tensor) and len(sig.shape) >= 3:  # Has time dimension
                        if getattr(args, 'use_label_encoding', False):
                            # For label encoding: [T, N, ...] → [N, T, ...] (keep time dimension)
                            sig_processed = sig.permute(1, 0, *range(2, len(sig.shape)))
                        else:
                            # For one-hot: Time average [T, N, ...] → [N, ...]
                            sig_processed = sig.mean(dim=0)
                        signals_for_loss.append(sig_processed)
                    else:
                        signals_for_loss.append(sig)

                # Use Three-Term Loss (time-averaged activations and signals)
                loss, loss_item = criterion(activations_for_loss, signals_for_loss, target.to(args.device), method="local", 
                                           current_epoch=args.epoch, total_epochs=args.epochs)
                # Get final output for accuracy calculation
                final_output = torch.mean(activations[-1], dim=0)  # [N, num_classes]
                
            elif args.method == "BP":
                # BP mode: only forward pass (MLP models don't support return_spikes_for_stats)
                if args.use_prelif_for_loss:
                    activations = model(data_fw.to(args.device), detach_grad=False, use_prelif_for_loss=True)
                else:
                    activations = model(data_fw.to(args.device), detach_grad=False, use_prelif_for_loss=False)
                
                # For BP mode, we can't get separate spike statistics from MLP models
                activations_spikes = None  # MLP models don't support return_spikes_for_stats
                
                # Average over time dimension for classification
                final_output = torch.mean(activations[-1], dim=0)
                loss = CELoss(final_output, target.to(args.device))
                loss_item = loss.item()
        
        # Skip batch accuracy calculation during training for speed
        batch_accuracy = 0.0  # Placeholder, will be computed only during validation
        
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
                epoch_activations = activations
                epoch_signals = signals if args.method == "BSD" else None
            
            # Store activations for end-of-epoch logging (first batch)
            if batch_idx == 0:
                epoch_activations = activations
                epoch_signals = signals if args.method == "BSD" else None
                # For BP mode, activations_spikes is None, so use activations for sparsity logging
                epoch_activations_spikes = activations_spikes if (activations_spikes is not None) else activations
                epoch_signals_spikes = signals_spikes if (args.method == "BSD" and args.use_prelif_for_loss) else (signals if args.method == "BSD" else None)
            
            # Unscale for gradient processing
            scaler.unscale_(forward_optimizer)
            scaler.unscale_(backward_optimizer)
            
            # Log gradients at end of epoch (last batch)
            if batch_idx == len(train_loader) - 1:
                log_gradients(model, logger, args.epoch)
            
            if hasattr(args, 'GradC') and args.GradC == 1:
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
                epoch_signals = signals if args.method == "BSD" else None
                # For BP mode, activations_spikes is None, so use activations for sparsity logging
                epoch_activations_spikes = activations_spikes if (activations_spikes is not None) else activations
                epoch_signals_spikes = signals_spikes if (args.method == "BSD" and args.use_prelif_for_loss) else (signals if args.method == "BSD" else None)
            
            # Log gradients at end of epoch (last batch)
            if batch_idx == len(train_loader) - 1:
                log_gradients(model, logger, args.epoch)
            
            if hasattr(args, 'GradC') and args.GradC == 1:
                gradient_centralization(model)
            if args.grad_clip_F != 0:
                torch.nn.utils.clip_grad_norm_(model.forward_params, args.grad_clip_F)
            if args.grad_clip_B != 0:
                torch.nn.utils.clip_grad_norm_(model.backward_params, args.grad_clip_B)
                
            forward_optimizer.step()
            backward_optimizer.step()
        
        train_loss += loss_item * len(data)
        train_counter += len(data)
        args.train_steps += 1
        
        # Calculate elapsed time for this batch and total elapsed time
        batch_time = time.time() - batch_start_time
        elapsed_time = time.time() - epoch_start_time
        
        # Print real-time progress (updates same line)
        print_progress(args.epoch, batch_idx, total_batches, loss_item, elapsed_time)
        
        # Reset network state after each batch (SpikingJelly best practice)
        functional.reset_net(model)
        
        # Batch logging removed per user request - no batch-level progress logging
    
    # Compute training accuracy every epoch for complete tracking
    logger.info("Computing training accuracy (sampled)...")
    model.eval()
    train_acc = 0
    train_acc_samples = 0
    
    with torch.no_grad():
        for data, target in train_loader:
            data_fw = data.view(len(data), -1)
            if args.use_prelif_for_loss:
                activations, _ = model(data_fw.to(args.device), detach_grad=True, use_prelif_for_loss=True)
            else:
                activations = model(data_fw.to(args.device), detach_grad=True, use_prelif_for_loss=False)
            
            if getattr(args, 'use_label_encoding', False):
                # Use cosine similarity for label encoding
                final_output_raw = activations[-1]  # [T, N, L]
                predictions_input = final_output_raw.permute(1, 0, 2)  # [N, T, L]
                batch_accuracy_tensor, predictions = compute_cosine_similarity_accuracy(
                    predictions_input,
                    target.to(args.device),
                    args.label_encodings
                )
                train_acc += (predictions == target.to(args.device)).sum().item()
            else:
                final_output = torch.mean(activations[-1], dim=0)  # [N, num_classes]
                predictions = torch.argmax(final_output, dim=1)
                train_acc += (predictions == target.to(args.device)).sum().item()
            
            train_acc_samples += len(data)
            functional.reset_net(model)
            
            # Only compute on a subset for speed (increased to 3000 for better estimate)
            if train_acc_samples >= 3000:
                break
    
    train_acc_avg = (train_acc / train_acc_samples) * 100
    model.train()
    
    # Update learning rate schedulers
    if forward_scheduler is not None:
        forward_scheduler.step()
    if backward_scheduler is not None:
        backward_scheduler.step()

    # Test evaluation after each epoch
    model.eval()
    test_loss, test_counter = 0, 0
    test_acc = 0
    
    logger.info(f"Evaluating on test set after epoch {args.epoch}...")
    
    with torch.no_grad():
        for data, target in test_loader:
            # BSD test logic: same as training - use label encoding or one-hot
            data_fw = data.view(len(data), -1)
            
            # Create backward network input: label encoding or one-hot
            if getattr(args, 'use_label_encoding', False):
                # Use label encoding: select encodings for batch targets
                batch_label_encodings = args.label_encodings[target]  # [N, T, L]
                # Convert from [N, T, L] to [T, N, L] for time-first format
                data_bw = batch_label_encodings.permute(1, 0, 2).to(args.device)
            else:
                # Create one-hot encoding for current batch targets
                data_bw = create_batch_onehot(target, num_classes, args.device)
            
            if args.method == "BSD":
                # Forward pass through spiking networks
                if args.use_prelif_for_loss:
                    activations, _ = model(data_fw.to(args.device), detach_grad=True, use_prelif_for_loss=True)
                else:
                    activations = model(data_fw.to(args.device), detach_grad=True, use_prelif_for_loss=False)
                
                # Backward pass through spiking networks
                if args.use_prelif_for_loss:
                    signals, _ = model.reverse(data_bw.to(args.device), detach_grad=True, use_prelif_for_loss=True)
                else:
                    signals = model.reverse(data_bw.to(args.device), detach_grad=True, use_prelif_for_loss=False)
                final_output = torch.mean(activations[-1], dim=0)  # [N, num_classes]
                
                # Process tensors for BSD loss (same as training)
                activations_for_loss = []
                for i, act in enumerate(activations):
                    if isinstance(act, torch.Tensor) and len(act.shape) >= 3:  # Has time dimension
                        if getattr(args, 'use_label_encoding', False):
                            # For label encoding: [T, N, ...] → [N, T, ...] (keep time dimension)
                            act_processed = act.permute(1, 0, *range(2, len(act.shape)))
                        else:
                            # For one-hot: Time average [T, N, ...] → [N, ...]
                            act_processed = act.mean(dim=0)
                        activations_for_loss.append(act_processed)
                    else:
                        activations_for_loss.append(act)
                
                signals_for_loss = []
                for i, sig in enumerate(signals):
                    if isinstance(sig, torch.Tensor) and len(sig.shape) >= 3:  # Has time dimension
                        if getattr(args, 'use_label_encoding', False):
                            # For label encoding: [T, N, ...] → [N, T, ...] (keep time dimension)
                            sig_processed = sig.permute(1, 0, *range(2, len(sig.shape)))
                        else:
                            # For one-hot: Time average [T, N, ...] → [N, ...]
                            sig_processed = sig.mean(dim=0)
                        signals_for_loss.append(sig_processed)
                    else:
                        signals_for_loss.append(sig)

                # Use Three-Term Loss (time-averaged activations and signals)
                loss, loss_item = criterion(activations_for_loss, signals_for_loss, target.to(args.device), method="local", 
                                           current_epoch=args.epoch, total_epochs=args.epochs)
                
                # Get final output for accuracy calculation
                if getattr(args, 'use_label_encoding', False):
                    # For label encoding, keep time dimension for cosine similarity calculation
                    final_output_raw = activations[-1]  # [T, N, L]
                    final_output = final_output_raw  # Will be used for cosine similarity
                else:
                    final_output = torch.mean(activations[-1], dim=0)  # [N, num_classes]
            elif args.method == "BP":
                if args.use_prelif_for_loss:
                    activations, _ = model(data_fw.to(args.device), detach_grad=True, use_prelif_for_loss=True)
                else:
                    activations = model(data_fw.to(args.device), detach_grad=True, use_prelif_for_loss=False)
                if getattr(args, 'use_label_encoding', False):
                    final_output = activations[-1]  # [T, N, L]
                else:
                    final_output = torch.mean(activations[-1], dim=0)  # [N, num_classes]
                loss_item = CELoss(final_output, target.to(args.device)).item()
                
            test_counter += len(data)
            
            # Calculate test accuracy
            if getattr(args, 'use_label_encoding', False):
                # Use cosine similarity for label encoding
                final_output_for_acc = final_output.permute(1, 0, 2)  # [N, T, L]
                batch_accuracy_tensor, predictions = compute_cosine_similarity_accuracy(
                    final_output_for_acc,
                    target.to(args.device),
                    args.label_encodings
                )
                test_acc += (predictions == target.to(args.device)).sum().item()
            else:
                # Standard argmax for one-hot encoding
                test_acc += (torch.argmax(final_output, dim=1) == target.to(args.device)).sum().item()
            
            test_loss += loss_item * len(data)
            
            # Reset network state after each test batch
            functional.reset_net(model)

    # Print newline after progress bar
    print()  # Move to next line after progress bar
    
    # Log activations at end of epoch - use spike data for firing rate analysis
    if epoch_activations_spikes is not None:
        # For BP mode, epoch_signals_spikes might be None
        log_activations(epoch_activations_spikes, epoch_signals_spikes, logger, args.epoch)
    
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
    test_loss_avg = test_loss / test_counter
    test_acc_avg = (test_acc / test_counter) * 100  # Convert to percentage like train_acc
    # train_acc_avg already computed above
    
    # Check if loss is contributing to gradients
    logger.info(f"  Training loss this epoch: {train_loss_avg:.6f}")
    if train_loss_avg == 0.0:
        logger.info(f"    ⚠️  TRAINING LOSS IS ZERO - THIS MAY CAUSE GRADIENT ISSUES!")
    
    # Record weight alignment every epoch
    logger.info(f"Computing weight alignment for epoch {args.epoch}...")
    weight_alignments = compute_weight_alignment(model)
    epoch_list.append(args.epoch)
    for layer_name, alignment in weight_alignments.items():
        weight_alignment_data[layer_name].append(alignment)
    
    logger.info(f"Weight alignments: {weight_alignments}")
    
    # Record spike alignment every 20 epochs (starting from epoch 20, skip epoch 0)
    if args.epoch % 20 == 0 and args.epoch > 0:
        logger.info(f"Computing spike alignment for epoch {args.epoch}...")
        if epoch_activations_spikes is not None and epoch_signals_spikes is not None:
            spike_alignments = compute_spike_alignment(epoch_activations_spikes, epoch_signals_spikes)
            spike_epoch_list.append(args.epoch)
            for layer_name, alignment in spike_alignments.items():
                spike_alignment_data[layer_name].append(alignment)
            logger.info(f"Spike alignments: {spike_alignments}")
        elif epoch_activations_spikes is not None and args.method == "BP":
            # For BP mode, we only have activations, no signals to compare
            logger.info(f"Spike alignment skipped for BP mode (no backward signals to compare)")
        else:
            logger.warning(f"No spike activation/signal data available for spike alignment at epoch {args.epoch}")
    
    # Print epoch summary
    lr_info = ""
    if forward_scheduler is not None or backward_scheduler is not None:
        current_lr_F = forward_optimizer.param_groups[0]['lr']
        current_lr_B = backward_optimizer.param_groups[0]['lr']
        lr_info = f" | LR_F: {current_lr_F:.2e} | LR_B: {current_lr_B:.2e}"
    
    # Display epoch summary with all metrics
    info(f"Epoch {args.epoch} | Train Acc: {train_acc_avg:.2f}% | Test Acc: {test_acc_avg:.2f}% | Train Loss: {train_loss_avg:.4f} | Test Loss: {test_loss_avg:.4f}{lr_info}")
    logger.info(f"Epoch {args.epoch} | Train Loss: {train_loss_avg:.4f} | Train Acc: {train_acc_avg:.2f}% | Test Loss: {test_loss_avg:.4f} | Test Acc: {test_acc_avg:.2f}%{lr_info}")
    
    # Log to wandb (check if wandb is actually initialized)
    if args.use_wandb:
        try:
            log_dict = {
                "epoch": args.epoch,
                "train/loss": train_loss_avg,
                "train/accuracy": train_acc_avg,
                "test/loss": test_loss_avg,
                "test/accuracy": test_acc_avg
            }
            # Always log learning rates if scheduler is used
            if forward_scheduler is not None or backward_scheduler is not None:
                log_dict["train/lr_forward"] = forward_optimizer.param_groups[0]['lr']
                log_dict["train/lr_backward"] = backward_optimizer.param_groups[0]['lr']
            wandb.log(log_dict)
        except Exception as e:
            logger.warning(f"Failed to log to wandb: {e}")

    # Save best model based on test accuracy
    if test_acc_avg > best_test_acc:
        best_test_acc = test_acc_avg
        best_test_loss = test_loss_avg  # Also save corresponding loss
        best_model = copy.deepcopy(model)
        args.best_epoch = args.epoch
    
    # Early stopping logic based on test accuracy
    if args.early_stopping:
        if test_acc_avg > best_test_acc_for_patience:
            best_test_acc_for_patience = test_acc_avg
            early_stopping_counter = 0
            logger.info(f"Test accuracy improved to {test_acc_avg:.4f}, resetting patience counter")
        else:
            early_stopping_counter += 1
            logger.info(f"Test accuracy did not improve ({test_acc_avg:.4f} <= {best_test_acc_for_patience:.4f}), patience: {early_stopping_counter}/{args.patience}")
            
            if early_stopping_counter >= args.patience:
                info(f"Early stopping triggered! No improvement in test accuracy for {args.patience} epochs.")
                logger.info(f"Early stopping at epoch {args.epoch}. Best test accuracy: {best_test_acc_for_patience:.4f} at epoch {args.best_epoch}")
                break

# Load best model for final results
model = best_model
model.eval()


# Final results are already stored in best_test_acc and best_test_loss

# Save best model checkpoint
checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
torch.save({
    'epoch': args.best_epoch,
    'model_state_dict': best_model.state_dict(),
    'test_accuracy': test_acc_avg,
    'test_loss': test_loss_avg,
    'args': args
}, checkpoint_path)
logger.info(f"Best model checkpoint saved to {checkpoint_path}")

# Generate visualization plots
logger.info("Generating visualization plots...")

# Plot weight alignment
weight_plot_path = os.path.join(log_dir, 'weight_alignment.png')
if weight_alignment_data and epoch_list:
    plot_weight_alignment(weight_alignment_data, weight_plot_path)
else:
    logger.warning("No weight alignment data to plot")

# Plot spike alignment
spike_plot_path = os.path.join(log_dir, 'spike_alignment.png')
if spike_alignment_data and spike_epoch_list:
    plot_spike_alignment(spike_alignment_data, spike_plot_path)
else:
    logger.warning("No spike alignment data to plot")

# Print final test results to terminal and log
info(f"=== FINAL RESULTS ===")
info(f"Best Epoch: {args.best_epoch}")
info(f"Best Test Acc: {best_test_acc:.4f}% (achieved at epoch {args.best_epoch})")
info(f"Best Test Loss: {best_test_loss:.4f}")
info(f"Checkpoint saved to: {checkpoint_path}")
info(f"Plots saved to: {log_dir}")

logger.info(f"=== FINAL RESULTS ===")
logger.info(f"Best Epoch: {args.best_epoch}")
logger.info(f"Best Test Accuracy: {best_test_acc:.4f}% (achieved at epoch {args.best_epoch})")
logger.info(f"Best Test Loss: {best_test_loss:.4f}")
logger.info(f"Spiking Parameters - Time Steps: {args.time_steps}, Tau: {args.tau}, V_threshold_forward: {args.v_threshold_forward}, V_threshold_backward: {args.v_threshold_backward}")
logger.info(f"Loss Type: {args.loss_type}")
logger.info(f"Model checkpoint saved to: {checkpoint_path}")
logger.info(f"Weight alignment plot saved to: {weight_plot_path}")
logger.info(f"Spike alignment plot saved to: {spike_plot_path}")
logger.info(f"Training completed successfully!")

# Close wandb if used
if args.use_wandb:
    wandb.finish()