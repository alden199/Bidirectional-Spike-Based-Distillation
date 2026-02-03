import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def flatten_feat(x):
    """
    Flatten feature tensor from [n, c, h, w] to [n, d] where d = c*h*w
    """
    return x.reshape(x.size(0), -1)  # Use reshape instead of view to handle non-contiguous tensors

def relaxed_contrastive_loss(A, B, lambda_weight=0.6):
    """
    Relaxed Contrastive (ReCo) Loss - 论文"Relaxing Contrastiveness in Multimodal Representation Learning"中的LRC损失
    
    标准余弦相似度实现，按照论文原始公式
    数学公式: LRC = Σi (1 - Cii)² + λ Σi Σj≠i max(0, Cij)²
    
    Args:
        A: forward branch features [n, d]
        B: backward branch features [n, d] 
        lambda_weight: λ参数，平衡正负样本项的权重 (default: 0.6)
    
    Returns:
        Relaxed contrastive loss
    """
    # Flatten and L2 normalize features (标准余弦相似度计算)
    A_flat = flatten_feat(A)  # [n, d]
    B_flat = flatten_feat(B)  # [n, d]
    
    A_norm = F.normalize(A_flat, p=2, dim=1)  # [n, d] L2 normalized
    B_norm = F.normalize(B_flat, p=2, dim=1)  # [n, d] L2 normalized
    
    # Compute cosine similarity matrix: A_norm @ B_norm.T
    sim_matrix = torch.mm(A_norm, B_norm.T)  # [n, n] cosine similarity matrix
    
    # ReCo Loss: LRC = Σi (1 - Cii)² + λ Σi Σj≠i max(0, Cij)²
    
    # Positive term: Σi (1 - Cii)² - encourages diagonal elements to be close to 1
    diagonal = torch.diag(sim_matrix)  # [n]
    positive_term = ((1.0 - diagonal) ** 2).sum()
    
    # Negative term: λ Σi Σj≠i max(0, Cij)² - only penalizes positive off-diagonal elements
    n = sim_matrix.size(0)
    # Create mask for off-diagonal elements
    off_diagonal_mask = ~torch.eye(n, dtype=torch.bool, device=sim_matrix.device)
    off_diagonal = sim_matrix[off_diagonal_mask]  # [n*(n-1)]
    
    # Only penalize positive off-diagonal elements (max(0, Cij))
    positive_off_diagonal = torch.clamp(off_diagonal, min=0.0)
    negative_term = (positive_off_diagonal ** 2).sum()
    
    # Combine terms with lambda weighting
    total_loss = positive_term + lambda_weight * negative_term
    
    return total_loss / (n * n)  # Normalize by matrix size

def three_term_loss(A, B, inv_w=2.0, var_w=2.0, cov_w=1.0, gamma=1.0, 
                   current_epoch=0, total_epochs=100, infonce_temperature=0.1,
                   mse_start_ratio=1.0, mse_end_ratio=0.0, 
                   use_relaxed_contrastive=False, reco_lambda=0.6):
    """
    Three-term loss with configurable MSE + contrastive mixing for better alignment
    
    Uses configurable start/end ratios for MSE to contrastive loss transition during training.
    Supports both InfoNCE and Relaxed Contrastive (ReCo) loss options.
    
    Args:
        A: forward branch features [n, c, h, w] 
        B: backward branch features [n, c, h, w]
        inv_w: total invariance weight (MSE + contrastive combined)
        var_w: variance regularization weight
        cov_w: covariance regularization weight
        gamma: variance threshold
        current_epoch: current training epoch (0-indexed)
        total_epochs: total number of training epochs
        infonce_temperature: temperature parameter for InfoNCE softmax
        mse_start_ratio: initial MSE ratio (1.0 = 100% MSE at start)
        mse_end_ratio: final MSE ratio (0.0 = 0% MSE at end)
        use_relaxed_contrastive: whether to use ReCo loss instead of InfoNCE (default: False)
        reco_lambda: λ parameter for ReCo loss balancing positive/negative terms (default: 0.6)
        
    Returns:
        total three-term loss with dynamic MSE/contrastive mixing
    """
    
    # Dynamic weight scheduling: Configurable MSE → InfoNCE transition
    # Linear interpolation between start and end ratios
    progress = current_epoch / max(total_epochs - 1, 1)  # 0.0 to 1.0
    mse_ratio = mse_start_ratio + (mse_end_ratio - mse_start_ratio) * progress
    infonce_ratio = (1.0 - mse_start_ratio) + (mse_start_ratio - mse_end_ratio) * progress
    
    w_mse = inv_w * mse_ratio
    w_infonce = inv_w * infonce_ratio
    
    # Flatten features for loss computation
    ZA = flatten_feat(A)  # [n, d]
    ZB = flatten_feat(B)  # [n, d]
    
    # 1. Invariance: Dynamic MSE + Contrastive mixing
    # Handle shape mismatch: only compute MSE if shapes match
    if ZA.shape == ZB.shape:
        mse_loss = F.mse_loss(ZA, ZB)
    else:
        # Skip MSE for mismatched shapes, use contrastive only
        mse_loss = torch.tensor(0.0, device=ZA.device, requires_grad=True)
        # Increase contrastive weight to compensate
        w_infonce = inv_w  # Use full invariance weight for contrastive
        w_mse = 0.0
    
    # Choose contrastive loss based on configuration
    if use_relaxed_contrastive:
        contrastive_loss = relaxed_contrastive_loss(A, B, lambda_weight=reco_lambda)
    else:
        contrastive_loss = info_nce_loss(A, B, temperature=infonce_temperature)
    
    inv_loss = w_mse * mse_loss + w_infonce * contrastive_loss
    
    # 2. Variance: prevent feature collapse (unchanged)
    var_loss = variance_loss(ZA, gamma) + variance_loss(ZB, gamma)
    
    # 3. Covariance: sample decorrelation (unchanged)  
    cov_loss = covariance_loss(ZA) + covariance_loss(ZB)
    
    return inv_loss + var_w * var_loss + cov_w * cov_loss

def info_nce_loss(A, B, temperature=0.1):
    """
    InfoNCE (Info Noise-Contrastive Estimation) loss for contrastive alignment
    
    This loss maximizes similarity between positive pairs (A_i, B_i) while
    minimizing similarity between negative pairs (A_i, B_j) where j != i.
    
    Args:
        A: forward branch features [n, c, h, w]
        B: backward branch features [n, c, h, w] 
        temperature: temperature parameter for softmax sharpening
    
    Returns:
        InfoNCE contrastive loss
    """
    # Flatten and L2 normalize features
    A_flat = flatten_feat(A)  # [n, d]
    B_flat = flatten_feat(B)  # [n, d]
    
    A_norm = F.normalize(A_flat, dim=1)  # [n, d] normalized
    B_norm = F.normalize(B_flat, dim=1)  # [n, d] normalized
    
    # Compute similarity matrix: A @ B.T
    logits = torch.mm(A_norm, B_norm.T) / temperature  # [n, n]
    
    # Labels: positive pairs are on the diagonal (i, i)
    labels = torch.arange(A.size(0), device=A.device)  # [0, 1, 2, ..., n-1]
    
    # InfoNCE loss: cross-entropy with diagonal as positive class
    return F.cross_entropy(logits, labels)

def variance_loss(z, gamma=1.0):
    """
    Variance regularization to prevent feature collapse
    Args:
        z: [n, d] feature tensor
        gamma: minimum allowed standard deviation
    Returns:
        variance loss (higher when features collapse)
    """
    std = torch.sqrt(z.var(dim=0) + 1e-04)  # [d] std for each feature dim
    return torch.mean(F.relu(gamma - std))  # penalize when std < gamma

def covariance_loss(z):
    """
    Sample-wise covariance regularization (consistent with BSD's A @ B.T approach)
    Args:
        z: [n, d] feature tensor  
    Returns:
        covariance loss (sum of squared off-diagonal sample correlations)
    """
    n, d = z.shape
    
    # Center features
    z = z - z.mean(dim=0, keepdim=True)  # [n, d]
    
    # L2 normalize each sample
    z_norm = F.normalize(z, p=2, dim=1)  # [n, d] each row has unit norm
    
    # Compute sample correlation matrix: z @ z.T = [n, n] (NOT z.T @ z!)
    corr = torch.mm(z_norm, z_norm.T)  # [n, n] sample correlation matrix
    
    # Extract off-diagonal elements (we want samples to be decorrelated)
    eye = torch.eye(n, device=z.device)
    off_diag_corr = corr * (1 - eye)  # zero out diagonal
    
    return (off_diag_corr ** 2).sum() / n

def gradient_centralization(model):
    with torch.no_grad():
        for p1, p2 in model.named_parameters():
            if "bias" in p1 or p2.grad is None: continue
            if len(p2.shape) == 2: p2.grad -= p2.grad.mean(dim=1,keepdim=True)
            elif len(p2.shape) == 4: p2.grad -= p2.grad.mean(dim=[1,2,3],keepdim=True) 

def MAE(pred, true):
    return torch.mean(torch.abs(pred - true))

def bsd_loss(args, A, B):
        
    # Apply mask to A
    if len(A.shape) == 2:
        A = A * mask.unsqueeze(1)
    elif len(A.shape) == 3:
        A = A * mask.view(mask.shape[0], 1, 1)
    elif len(A.shape) == 4:
        A = A * mask.view(mask.shape[0], 1, 1, 1)
    elif len(A.shape) == 5:
        A = A * mask.view(mask.shape[0], 1, 1, 1, 1)
    else:
        raise ValueError(f"Unsupported shape for A: {A.shape}")
        
    d = A.shape[1]
    A = normalize_along_axis(A)
    B = normalize_along_axis(B)
    
    C = A@B.T

    # With new architecture, A and B have the same batch size [n, features]
    # So C is [n, n] and identity should be [n, n] identity matrix
    batch_size = A.shape[0]
    identity = torch.eye(batch_size, dtype=torch.float32, device=A.device)
    loss1 = F.mse_loss(C, identity) * args.loss_scale_C

    identity = torch.eye(A.shape[0]).to(A.device)
    D = torch.matmul(A, A.T)
    loss2 = F.mse_loss(D, identity) * args.loss_scale_ssl

    identity = torch.eye(B.shape[0]).to(B.device)
    E = torch.matmul(B, B.T)
    loss3 = F.mse_loss(E, identity) * args.loss_scale_ssl

#     if torch.rand(1).item() < 0.01:
#         print(loss1.item(), loss2.item(), loss3.item(), )
        
    return loss1 + loss2 + loss3
       

class C2Loss_RNN(nn.Module):
    def __init__(self, args):
        super(C2Loss_RNN, self).__init__()
        self.args = args
        self.final_criteria = nn.CrossEntropyLoss()
        self.local_criteria = bsd_loss
        self.method = args.method
        
        # Three-term loss configuration
        self.use_three_term = getattr(args, 'use_three_term_loss', False)
        if self.use_three_term:
            self.three_term_inv_w = getattr(args, 'three_term_inv_weight', 2.0)
            self.three_term_var_w = getattr(args, 'three_term_var_weight', 2.0) 
            self.three_term_cov_w = getattr(args, 'three_term_cov_weight', 1.0)
            self.three_term_gamma = getattr(args, 'three_term_gamma', 1.0)
            self.three_term_temperature = getattr(args, 'three_term_infonce_temperature', 0.1)
            self.three_term_mse_start_ratio = getattr(args, 'three_term_mse_start_ratio', 1.0)
            self.three_term_mse_end_ratio = getattr(args, 'three_term_mse_end_ratio', 0.0)
            self.target_loss_ratio = getattr(args,'target_loss_ratio', 1)
            
            # ReCo Loss configuration
            self.use_relaxed_contrastive = getattr(args, 'three_term_use_relaxed_contrastive', False)
            self.reco_lambda = getattr(args, 'three_term_reco_lambda', 0.6)
            
            contrastive_type = "ReCo (Relaxed Contrastive)" if self.use_relaxed_contrastive else "InfoNCE"
            print(f"🔥 Using Three-Term Loss: inv_w={self.three_term_inv_w}, var_w={self.three_term_var_w}, cov_w={self.three_term_cov_w}, gamma={self.three_term_gamma}")
            if self.use_relaxed_contrastive:
                print(f"   Contrastive: {contrastive_type} (λ={self.reco_lambda})")
            else:
                print(f"   Contrastive: {contrastive_type} (temp={self.three_term_temperature})")
            print(f"   MSE/Contrastive Scheduling: {self.three_term_mse_start_ratio:.1f}→{self.three_term_mse_end_ratio:.1f} (MSE ratio)")
        else:
            print("🔹 Using Original BSD Loss (matrix orthogonal constraint)")
    
    def compute_label_encoding_final_loss(self, final_output, target):
        """
        Compute final loss for label encoding mode.
        
        Args:
            final_output: [N, T, L] - Network final output
            target: [N] - Target class indices
            
        Returns:
            loss: Time-series matching loss
        """
        # Import here to avoid circular imports
        from utils.label_encoding import compute_cosine_similarity_accuracy
        
        batch_size, T, L = final_output.shape
        total_loss = 0.0
        
        # Get label encodings from args (should be pre-computed)
        if not hasattr(self.args, 'label_encodings') or self.args.label_encodings is None:
            # Fallback: use MSE with one-hot if label encodings not available
            target_one_hot = F.one_hot(target, num_classes=L).float()
            target_expanded = target_one_hot.unsqueeze(1).repeat(1, T, 1)  # [N, T, L]
            return F.mse_loss(final_output, target_expanded)
        
        label_encodings = self.args.label_encodings  # [num_classes, T, L]
        
        # For each sample, compute MSE loss with corresponding label encoding
        for i in range(batch_size):
            sample_output = final_output[i]  # [T, L]
            sample_target_class = target[i].item()  # scalar
            target_encoding = label_encodings[sample_target_class]  # [T, L]
            
            # Compute MSE loss for time-series matching
            sample_loss = F.mse_loss(sample_output, target_encoding)
            total_loss += sample_loss
        
        return total_loss / batch_size

    def forward(self, activations, signals, final_output, target, method="local", current_epoch=0, total_epochs=100):
        if method == "local":
            loss = list()
            for idx, (act, sig) in enumerate(zip(activations[:-1], signals[:-1])):
                # Original shape alignment
                if len(act.shape) == 4 and len(sig.shape) == 2: 
                    sig = sig.view(sig.shape[0], sig.shape[1], act.shape[2], act.shape[3]) 
                if len(act.shape) == 2 and len(sig.shape) == 4: 
                    act = act.view(act.shape[0], act.shape[1], sig.shape[2], sig.shape[3])
                
                # New shape alignment for label encoding mode (5D act, 3D sig)
                if len(act.shape) == 5 and len(sig.shape) == 3:
                    # act: [N, T, C, H, W], sig: [num_classes, T, len]
                    # Expand sig to: [num_classes, T, len, H, W]
                    sig = sig.view(sig.shape[0], sig.shape[1], sig.shape[2], act.shape[3], act.shape[4])
                
                # Choose between Three-term and Original BSD loss
                if self.use_three_term:
                    # Use three-term loss for better alignment (sample-wise, no hard orthogonal constraint)
                    layer_loss = three_term_loss(act, sig, 
                                           inv_w=self.three_term_inv_w,
                                           var_w=self.three_term_var_w, 
                                           cov_w=self.three_term_cov_w,
                                           gamma=self.three_term_gamma,
                                           current_epoch=current_epoch,
                                           total_epochs=total_epochs,
                                           infonce_temperature=self.three_term_temperature,
                                           mse_start_ratio=self.three_term_mse_start_ratio,
                                           mse_end_ratio=self.three_term_mse_end_ratio,
                                           use_relaxed_contrastive=self.use_relaxed_contrastive,
                                           reco_lambda=self.reco_lambda)
                else:
                    # Use original BSD loss (batch-wise orthogonal matrix constraint)
                    layer_loss = self.local_criteria(self.args, act, sig)
                
                loss += [layer_loss]
            total_layer_loss = sum(loss)
            target = target.to(self.args.device)
            
            # Choose loss function based on dataset type
            if hasattr(self.args, 'dataset') and self.args.dataset.lower() == 'harry_potter':
                # For text data: use cross-entropy loss
                # final_output: [batch, seq_len, vocab_size], target: [batch, seq_len, vocab_size] (one-hot)
                batch_size, seq_len, vocab_size = final_output.shape
                
                # Reshape for cross-entropy: [batch*seq_len, vocab_size] and [batch*seq_len, vocab_size]
                final_output_flat = final_output.reshape(-1, vocab_size)  # [batch*seq_len, vocab_size]
                target_flat = target.reshape(-1, vocab_size)  # [batch*seq_len, vocab_size]
                
                # Convert one-hot target to class indices
                target_indices = torch.argmax(target_flat, dim=1)  # [batch*seq_len]
                
                # Cross-entropy loss
                target_loss = F.cross_entropy(final_output_flat, target_indices)
                del final_output_flat
                del target_flat
                mae = 0
            else:
                # For numerical data: use MSE loss
                target_loss = F.mse_loss(final_output, target)
                mae = MAE(final_output,target)
            
            loss = target_loss * self.target_loss_ratio + total_layer_loss
            return loss, target_loss, mae
        

