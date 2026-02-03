import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import torch
import sys
import os

# Add spikingjelly to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'spikingjelly'))

from spikingjelly.activation_based import neuron, surrogate, functional, layer


class SpikingC2Linear(nn.Module):
    def __init__(self, args, in_features, out_features, fw_bias=False, bw_bias=False, 
                 v_threshold_forward=1.0, v_threshold_backward=1.0):
        super(SpikingC2Linear, self).__init__()

        # Get backend from args, default to torch
        backend = args.backend if hasattr(args, 'backend') else 'torch'
        
        # Use SpikingJelly's native Linear layers with multi-step mode
        self.forward_layer = layer.Linear(in_features, out_features, bias=fw_bias, step_mode='m')
        self.backward_layer = layer.Linear(out_features, in_features, bias=bw_bias, step_mode='m')
        
        # LIF neurons for forward and backward paths with different thresholds
        self.forward_lif = neuron.LIFNode(
            tau=args.tau if hasattr(args, 'tau') else 2.0,
            v_threshold=v_threshold_forward,
            surrogate_function=surrogate.ATan(alpha=args.atan_alpha if hasattr(args, 'atan_alpha') else 2.0),
            step_mode='m',  # multi-step mode for time series
            backend=backend
        )
        
        # Backward LIF neurons with potentially different threshold
        self.backward_lif = neuron.LIFNode(
            tau=args.tau if hasattr(args, 'tau') else 2.0,
            v_threshold=v_threshold_backward,
            surrogate_function=surrogate.ATan(alpha=args.atan_alpha if hasattr(args, 'atan_alpha') else 2.0),
            step_mode='m',
            backend=backend
        )
        
        # Store time steps
        self.time_steps = args.time_steps if hasattr(args, 'time_steps') else 10
        
        # Use SpikingJelly's BatchNorm layers with multi-step mode
        self.fw_bn = args.fw_bn
        self.bw_bn = args.bw_bn
        if self.fw_bn == 1: 
            self.forward_bn = layer.BatchNorm1d(in_features, step_mode='m')
        elif self.fw_bn == 2: 
            self.forward_bn = layer.BatchNorm1d(out_features, step_mode='m')
        if self.bw_bn == 1: 
            self.backward_bn = layer.BatchNorm1d(out_features, step_mode='m')
        elif self.bw_bn == 2: 
            self.backward_bn = layer.BatchNorm1d(in_features, step_mode='m')

        # Weight and bias initialization
        self._initialize_weights(args)
        
        # Bias initialization
        if args.bias_init == "zero" and self.forward_layer.bias is not None: 
            self.forward_layer.bias.data.zero_()
        if args.bias_init == "zero" and self.backward_layer.bias is not None: 
            self.backward_layer.bias.data.zero_()
    
    def _initialize_weights(self, args):
        """Initialize weights based on the specified method"""
        weight_init = getattr(args, 'weight_init', 'default')
        
        if weight_init == 'normal':
            # Normal (Gaussian) initialization
            init_mean = getattr(args, 'init_mean', 0.0)
            init_std = getattr(args, 'init_std', 0.02)
            
            init.normal_(self.forward_layer.weight, mean=init_mean, std=init_std)
            init.normal_(self.backward_layer.weight, mean=init_mean, std=init_std)
            
        elif weight_init == 'xavier':
            # Xavier/Glorot initialization (good for tanh, sigmoid)
            init.xavier_uniform_(self.forward_layer.weight)
            init.xavier_uniform_(self.backward_layer.weight)
            
        elif weight_init == 'kaiming':
            # Kaiming/He initialization (good for ReLU, LIF)
            init.kaiming_uniform_(self.forward_layer.weight, nonlinearity='relu')
            init.kaiming_uniform_(self.backward_layer.weight, nonlinearity='relu')
            
        # 'default' uses SpikingJelly's native initialization (typically Kaiming)

    def get_parameters(self):
        forward_params = list(self.forward_layer.parameters()) + list(self.forward_lif.parameters())
        backward_params = list(self.backward_layer.parameters()) + list(self.backward_lif.parameters())
        
        # Add BatchNorm parameters
        if hasattr(self, 'forward_bn'):
            forward_params += list(self.forward_bn.parameters())
        if hasattr(self, 'backward_bn'):
            backward_params += list(self.backward_bn.parameters())
            
        return forward_params, backward_params
    
    def forward(self, x, detach_grad=False, act=True, return_prelif=False):
        """
        Forward pass with SpikingJelly native layers
        x: [T, N, in_features] or [N, in_features]
        returns: 
            - if return_prelif=False: [T, N, out_features] (spikes)
            - if return_prelif=True: ([T, N, out_features] spikes, [T, N, out_features] pre_lif)
        """
        # Convert [N, features] to [T, N, features] if needed
        if len(x.shape) == 2:
            x = x.unsqueeze(0).repeat(self.time_steps, 1, 1)  # [T, N, features]
        
        # Gradient detachment
        if detach_grad: 
            x = x.detach()

        # Apply batch norm if needed (before linear layer)
        if self.fw_bn == 1:
            x = self.forward_bn(x)  # SpikingJelly BatchNorm handles [T, N, features] natively
            
        # Apply linear transformation (SpikingJelly Linear handles [T, N, features] natively)
        x = self.forward_layer(x)
        
        # Apply batch norm if needed (after linear layer)
        if self.fw_bn == 2:
            x = self.forward_bn(x)
        
        # If no activation, return linear output
        if not act:
            if return_prelif:
                return x, x  # Both are the same when no activation
            return x
        
        # Store pre-LIF value for potential return
        pre_lif = x.clone() if return_prelif else None
        
        # Apply LIF activation (don't reset here - should be reset at model level)
        spikes = self.forward_lif(x)  # [T, N, out_features]
        
        if return_prelif:
            return spikes, pre_lif
        return spikes
    
    def reverse(self, x, detach_grad=False, act=True, return_prelif=False):
        """
        Reverse pass with SpikingJelly native layers
        x: [T, N, out_features] or [N, out_features]
        returns:
            - if return_prelif=False: [T, N, in_features] (spikes)
            - if return_prelif=True: ([T, N, in_features] spikes, [T, N, in_features] pre_lif)
        """
        # Convert [N, features] to [T, N, features] if needed
        if len(x.shape) == 2:
            x = x.unsqueeze(0).repeat(self.time_steps, 1, 1)  # [T, N, features]
        
        # Gradient detachment
        if detach_grad: 
            x = x.detach()

        # Apply batch norm if needed (before linear layer)
        if self.bw_bn == 1:
            x = self.backward_bn(x)  # SpikingJelly BatchNorm handles [T, N, features] natively
            
        # Apply linear transformation (SpikingJelly Linear handles [T, N, features] natively)
        x = self.backward_layer(x)
        
        # Apply batch norm if needed (after linear layer) 
        if self.bw_bn == 2:
            x = self.backward_bn(x)
        
        # If no activation, return linear output (for input reconstruction)
        if not act:
            if return_prelif:
                return x, x  # Both are the same when no activation
            return x
        
        # Store pre-LIF value for potential return
        pre_lif = x.clone() if return_prelif else None
        
        # Apply LIF activation (don't reset here - should be reset at model level)
        spikes = self.backward_lif(x)  # [T, N, in_features]
        
        if return_prelif:
            return spikes, pre_lif
        return spikes