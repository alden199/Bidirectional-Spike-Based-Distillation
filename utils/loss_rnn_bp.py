import torch
import torch.nn as nn
import torch.nn.functional as F

def MAE(pred, true):
    """Mean Absolute Error"""
    return torch.mean(torch.abs(pred - true))

def RMSE(pred, true):
    """Root Mean Square Error"""
    return torch.sqrt(torch.mean((pred - true) ** 2))

def accuracy(predictions, targets):
    """
    Calculate accuracy for classification tasks
    Args:
        predictions: [batch, seq_len, num_classes] or [batch, num_classes] - model predictions (logits)
        targets: [batch, seq_len, num_classes] or [batch, num_classes] - one-hot encoded targets
    Returns:
        accuracy: float - accuracy percentage
    """
    # Handle both sequence and non-sequence predictions
    if len(predictions.shape) == 3:
        # Sequence output: [batch, seq_len, num_classes]
        batch_size, seq_len, num_classes = predictions.shape
        pred_flat = predictions.reshape(-1, num_classes)  # [batch*seq_len, num_classes]
        target_flat = targets.reshape(-1, num_classes)    # [batch*seq_len, num_classes]
    else:
        # Single output: [batch, num_classes]
        pred_flat = predictions
        target_flat = targets
    
    # Get predicted and target classes
    pred_classes = torch.argmax(pred_flat, dim=-1)
    target_classes = torch.argmax(target_flat, dim=-1)
    
    # Calculate accuracy
    correct = (pred_classes == target_classes).float()
    return correct.mean().item()

class SpikingRNNBPLoss(nn.Module):
    """
    Standard backpropagation loss for Spiking RNN
    Supports all datasets with appropriate loss functions
    """
    def __init__(self, args):
        super(SpikingRNNBPLoss, self).__init__()
        self.args = args
        
        # Loss function setup based on dataset
        dataset_name = getattr(args, 'dataset', '').lower()
        
        if dataset_name == 'harry_potter':
            # Text classification: use cross-entropy
            self.loss_fn = nn.CrossEntropyLoss()
            self.task_type = 'classification'
        else:
            # Numerical regression: use MSE
            self.loss_fn = nn.MSELoss()
            self.task_type = 'regression'
        
        # Additional loss weights
        self.l1_weight = getattr(args, 'l1_weight', 0.0)        # L1 regularization
        self.l2_weight = getattr(args, 'l2_weight', 0.0)        # L2 regularization
        self.firing_rate_weight = getattr(args, 'firing_rate_weight', 0.0)  # Firing rate regularization
        self.target_firing_rate = getattr(args, 'target_firing_rate', 0.1)   # Target firing rate
        
    def forward(self, predictions, targets, model=None):
        """
        Compute loss based on dataset type
        Args:
            predictions: model output tensor [batch, seq_len, output_size]
            targets: ground truth targets 
            model: optional model for regularization
        Returns:
            loss: total loss
            primary_loss: main task loss (MSE or cross-entropy)
            metrics: dict of evaluation metrics
        """
        device = predictions.device
        targets = targets.to(device)
        
        # Handle sequence-to-sequence output from SimpleSpikingRNN
        if self.task_type == 'classification':
            # For text classification (harry_potter): use all sequence steps
            primary_loss = self._compute_classification_loss(predictions, targets)
            
            # Compute accuracy
            acc = accuracy(predictions, targets)
            metrics = {
                'accuracy': acc,
                'primary_loss': primary_loss.item()
            }
            
        else:
            # For regression (electricity, metr-la, pems-bay): use only last timestep
            # predictions: [batch, seq_len, output_size], targets: [batch, seq_len, output_size]
            # Extract last timestep for regression
            pred_last = predictions[:, -1, :]  # [batch, output_size]
            target_last = targets[:, -1, :]    # [batch, output_size]
            
            primary_loss = self.loss_fn(pred_last, target_last)
            
            # Compute regression metrics
            with torch.no_grad():
                mae = MAE(pred_last, target_last)
                rmse = RMSE(pred_last, target_last)
            
            metrics = {
                'mse': primary_loss.item(),
                'mae': mae,
                'rmse': rmse,
                'primary_loss': primary_loss.item()
            }
        
        # Start with primary loss
        total_loss = primary_loss
        
        # Add regularization terms if specified
        if model is not None:
            # L1 regularization
            if self.l1_weight > 0:
                l1_loss = self._compute_l1_loss(model)
                total_loss += self.l1_weight * l1_loss
                metrics['l1_loss'] = l1_loss.item()
            
            # L2 regularization
            if self.l2_weight > 0:
                l2_loss = self._compute_l2_loss(model)
                total_loss += self.l2_weight * l2_loss
                metrics['l2_loss'] = l2_loss.item()
            
            # Firing rate regularization
            if self.firing_rate_weight > 0:
                firing_rate_loss = self._compute_firing_rate_loss(model)
                total_loss += self.firing_rate_weight * firing_rate_loss
                metrics['firing_rate_loss'] = firing_rate_loss.item()
        
        metrics['total_loss'] = total_loss.item()
        
        return total_loss, primary_loss, metrics
    
    def _compute_classification_loss(self, predictions, targets):
        """Compute cross-entropy loss for classification"""
        if len(predictions.shape) == 3:
            # Sequence classification: [batch, seq_len, num_classes]
            batch_size, seq_len, num_classes = predictions.shape
            pred_flat = predictions.reshape(-1, num_classes)
            target_flat = targets.reshape(-1, num_classes)
            
            # Convert one-hot to class indices
            target_indices = torch.argmax(target_flat, dim=1)
            loss = F.cross_entropy(pred_flat, target_indices)
        else:
            # Single prediction: [batch, num_classes]
            target_indices = torch.argmax(targets, dim=1)
            loss = F.cross_entropy(predictions, target_indices)
            
        return loss
    
    def _compute_l1_loss(self, model):
        """Compute L1 regularization loss"""
        l1_loss = torch.tensor(0.0, device=next(model.parameters()).device)
        for param in model.parameters():
            l1_loss += torch.sum(torch.abs(param))
        return l1_loss
    
    def _compute_l2_loss(self, model):
        """Compute L2 regularization loss"""
        l2_loss = torch.tensor(0.0, device=next(model.parameters()).device)
        for param in model.parameters():
            l2_loss += torch.sum(param ** 2)
        return l2_loss
    
    def _compute_firing_rate_loss(self, model):
        """
        Compute firing rate regularization loss
        Encourages neurons to maintain target firing rate
        """
        firing_rate_loss = torch.tensor(0.0, device=next(model.parameters()).device)
        
        # This is a placeholder - in practice, you'd need to track
        # the actual firing rates during forward pass
        # For now, return zero to avoid errors
        return firing_rate_loss

# Convenience functions for easy import
def create_bp_loss(args):
    """Create appropriate BP loss function"""
    return SpikingRNNBPLoss(args)

def compute_metrics(predictions, targets, dataset_name):
    """
    Compute appropriate metrics based on dataset type
    Args:
        predictions: model predictions [batch, seq_len, output_size]
        targets: ground truth targets
        dataset_name: name of the dataset
    Returns:
        metrics: dict of computed metrics
    """
    is_text = dataset_name.lower() == 'harry_potter'
    
    if is_text:
        # Text classification metrics - use all sequence steps
        acc = accuracy(predictions, targets)
        return {
            'accuracy': acc,
            'is_text': True,
            'primary_metric': acc,
            'primary_metric_name': 'accuracy'
        }
    else:
        # Numerical regression metrics - use only last timestep
        pred_last = predictions[:, -1, :]  # [batch, output_size]
        target_last = targets[:, -1, :]    # [batch, output_size]
        
        with torch.no_grad():
            mse = F.mse_loss(pred_last, target_last).item()
            mae = MAE(pred_last, target_last)
            rmse = RMSE(pred_last, target_last)
        
        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'is_text': False,
            'primary_metric': mse,
            'primary_metric_name': 'mse'
        }