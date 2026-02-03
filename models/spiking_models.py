from .spiking_layers import SpikingC2Linear
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# Add spikingjelly to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'spikingjelly'))

from spikingjelly.activation_based import functional


class SpikingLinearModel_Custom(nn.Module):
    """
    Customizable Spiking Linear Model that can be configured with arbitrary layer sizes.
    """
    def __init__(self, args, layer_sizes=None):
        super(SpikingLinearModel_Custom, self).__init__()
        
        # Set default spiking parameters if not provided
        if not hasattr(args, 'tau'):
            args.tau = 2.0
        if not hasattr(args, 'time_steps'):
            args.time_steps = 10
        if not hasattr(args, 'atan_alpha'):
            args.atan_alpha = 2.0
        if not hasattr(args, 'v_threshold_forward'):
            args.v_threshold_forward = 1.0
        if not hasattr(args, 'v_threshold_backward'):
            args.v_threshold_backward = 1.0
        
        self.time_steps = args.time_steps
        
        # Parse layer sizes from args or use provided layer_sizes
        if layer_sizes is None:
            if hasattr(args, 'architecture_layers') and args.architecture_layers is not None:
                layer_sizes = [int(x.strip()) for x in args.architecture_layers.split(',')]
            else:
                # Default architecture based on dataset
                if args.dataset == "MNIST" or args.dataset == "FashionMNIST":
                    layer_sizes = [784, 256, 256, 256, 256, 256, 10]
                elif args.dataset == "CIFAR10":
                    layer_sizes = [3072, 1024, 1024, 1024, 10] 
                elif args.dataset == "CIFAR100":
                    layer_sizes = [3072, 1024, 1024, 1024, 100]
                else:
                    raise ValueError(f"No default architecture for dataset {args.dataset}")
        
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes) - 1  # Number of weight layers
        
        # Create layers dynamically
        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            layer = SpikingC2Linear(
                args, 
                in_features=layer_sizes[i], 
                out_features=layer_sizes[i+1], 
                v_threshold_forward=args.v_threshold_forward,
                v_threshold_backward=args.v_threshold_backward
            )
            self.layers.append(layer)
        
        # Collect parameters
        self.forward_params = list()
        self.backward_params = list()
        for layer in self.layers:
            forward_params, backward_params = layer.get_parameters()
            self.forward_params += forward_params
            self.backward_params += backward_params
        
        print(f"Created SpikingLinearModel_Custom with architecture: {' -> '.join(map(str, layer_sizes))}")
            
    def forward(self, x, detach_grad=False, use_prelif_for_loss=False):
        # No reset here - should be reset at batch level
        
        # Input should be [N, input_size] -> [T, N, input_size] 
        if len(x.shape) == 2:
            x = x.unsqueeze(0).repeat(self.time_steps, 1, 1)
        
        activations = [x]  # Store all activations including input
        activations_spikes = [x] if use_prelif_for_loss else None  # Store spikes for similarity
        
        # Forward through all layers
        current_x = x
        for i, layer in enumerate(self.layers):
            # Hidden layers use LIF activation, output layer (last layer) should not use LIF for logits
            is_output_layer = (i == self.num_layers - 1)
            use_activation = not is_output_layer
            
            if use_prelif_for_loss and use_activation:
                # For hidden layers, get both spike and pre-LIF values
                spike_output, prelif_output = layer(current_x, detach_grad, act=use_activation, return_prelif=True)
                current_x = spike_output  # Use spike for next layer
                activations.append(prelif_output)  # Store pre-LIF for loss
                activations_spikes.append(spike_output)  # Store spikes for similarity
            else:
                # Original behavior: store spike output (or linear output for last layer)
                current_x = layer(current_x, detach_grad, act=use_activation)
                activations.append(current_x)
                if use_prelif_for_loss:
                    activations_spikes.append(current_x)
        
        if use_prelif_for_loss:
            return activations, activations_spikes
        else:
            return activations
    
    def reverse(self, target, detach_grad=True, use_prelif_for_loss=False):
        # No reset here - should be reset at batch level
        
        # Convert target to one-hot if needed and expand time dimension
        if len(target.shape) == 1:
            num_classes = self.layer_sizes[-1]  # Last layer size is number of classes
            target = F.one_hot(target, num_classes=num_classes).float().to(target.device)
        if len(target.shape) == 2:
            target = target.unsqueeze(0).repeat(self.time_steps, 1, 1)  # [T, N, num_classes]
        elif len(target.shape) == 3:
            # Handle label encoding input: [N, T, L] -> [T, N, L]
            if target.shape[1] == self.time_steps:
                target = target.permute(1, 0, 2)  # [N, T, L] -> [T, N, L]
            # If it's already [T, N, L], keep as is
        
        # Store original target for later
        original_target = target.clone()
        
        signals = []
        signals_spikes = [] if use_prelif_for_loss else None
        current_x = target  # Start with [T, N, num_classes]
        
        # Go through layers in reverse order
        # Example for 784->1024->512->10 architecture:
        # i=2: output layer reverse (10->512), target -> b2, use LIF
        # i=1: layer1 reverse (512->1024), b2 -> b1, use LIF  
        # i=0: layer0 reverse (1024->784), b1 -> b0, NO LIF (input reconstruction)
        for i in range(self.num_layers - 1, -1, -1):
            layer = self.layers[i]
            is_input_reconstruction = (i == 0)  # This will produce b0 (reconstructed input)
            
            # All layers in feedback network use LIF activation except the final input reconstruction layer
            use_activation = not is_input_reconstruction
            
            if use_prelif_for_loss and use_activation:
                # For hidden layers, get both spike and pre-LIF values
                spike_output, prelif_output = layer.reverse(current_x, detach_grad, act=use_activation, return_prelif=True)
                current_x = spike_output  # Use spike for next layer
                signals.append(prelif_output)  # Store pre-LIF for loss
                signals_spikes.append(spike_output)  # Store spikes for similarity
            else:
                # Original behavior: store spike output (or linear output for input reconstruction)
                current_x = layer.reverse(current_x, detach_grad, act=use_activation)
                signals.append(current_x)
                if use_prelif_for_loss:
                    signals_spikes.append(current_x)
            
            # Debug info for layer activation usage
            if i == 0:
                # This is b0 - should NOT use LIF activation (like forward network's final layer)
                pass
        
        # Now signals = [b_{L-1}, b_{L-2}, ..., b_1, b_0] 
        # We need to reverse to get [b_0, b_1, ..., b_{L-1}]
        signals.reverse()
        if use_prelif_for_loss:
            signals_spikes.reverse()
        
        # Add the original target at the end
        signals.append(original_target)
        if use_prelif_for_loss:
            signals_spikes.append(original_target)
        
        # Final signals should be [b_0, b_1, ..., b_{L-1}, target]
        if use_prelif_for_loss:
            return signals, signals_spikes
        else:
            return signals


class SpikingLinearModel_MNIST(nn.Module):
    def __init__(self, args):
        super(SpikingLinearModel_MNIST, self).__init__()
        
        # Set default spiking parameters if not provided
        if not hasattr(args, 'tau'):
            args.tau = 2.0
        if not hasattr(args, 'time_steps'):
            args.time_steps = 10
        if not hasattr(args, 'atan_alpha'):
            args.atan_alpha = 2.0
        if not hasattr(args, 'v_threshold_forward'):
            args.v_threshold_forward = 1.0
        if not hasattr(args, 'v_threshold_backward'):
            args.v_threshold_backward = 1.0
        
        self.time_steps = args.time_steps

        # Replace C2Linear with SpikingC2Linear
        self.enc1 = SpikingC2Linear(args, 784, 256, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.enc2 = SpikingC2Linear(args, 256, 256, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)  
        self.enc3 = SpikingC2Linear(args, 256, 256, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.enc4 = SpikingC2Linear(args, 256, 256, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.enc5 = SpikingC2Linear(args, 256, 256, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.output = SpikingC2Linear(args, 256, 10, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)  # output layer

        self.forward_params = list()
        self.backward_params = list()
        for layer in [self.enc1, self.enc2, self.enc3, self.enc4, self.enc5, self.output]:
            forward_params, backward_params = layer.get_parameters()
            self.forward_params += forward_params
            self.backward_params += backward_params
            
    def forward(self, x, detach_grad=False, use_prelif_for_loss=False):
        # No reset here - should be reset at batch level
        
        # Input should be [N, 784] -> [T, N, 784] 
        if len(x.shape) == 2:
            x = x.unsqueeze(0).repeat(self.time_steps, 1, 1)
        
        if use_prelif_for_loss:
            # Get both pre-LIF values for loss computation and spikes for similarity
            a1_spike, a1_prelif = self.enc1(x, detach_grad, return_prelif=True)
            a2_spike, a2_prelif = self.enc2(a1_spike, detach_grad, return_prelif=True)
            a3_spike, a3_prelif = self.enc3(a2_spike, detach_grad, return_prelif=True)
            a4_spike, a4_prelif = self.enc4(a3_spike, detach_grad, return_prelif=True)
            a5_spike, a5_prelif = self.enc5(a4_spike, detach_grad, return_prelif=True)
            b = self.output(a5_spike, detach_grad, act=False)  # [T, N, 10] - no LIF for output logits
            
            activations_prelif = [x, a1_prelif, a2_prelif, a3_prelif, a4_prelif, a5_prelif, b]
            activations_spikes = [x, a1_spike, a2_spike, a3_spike, a4_spike, a5_spike, b]
            return activations_prelif, activations_spikes
        else:
            # Original behavior: use spike outputs
            a1 = self.enc1(x, detach_grad)          # [T, N, 256]
            a2 = self.enc2(a1, detach_grad)         # [T, N, 256]
            a3 = self.enc3(a2, detach_grad)         # [T, N, 256]
            a4 = self.enc4(a3, detach_grad)         # [T, N, 256]
            a5 = self.enc5(a4, detach_grad)         # [T, N, 256]
            b = self.output(a5, detach_grad, act=False)  # [T, N, 10] - no LIF for output logits
            
            return [x, a1, a2, a3, a4, a5, b]
    
    def reverse(self, target, detach_grad=True, use_prelif_for_loss=False):
        # No reset here - should be reset at batch level
        
        # Convert target to one-hot and expand time dimension
        if len(target.shape) == 1: 
            target = F.one_hot(target, num_classes=10).float().to(target.device)
        if len(target.shape) == 2:
            target = target.unsqueeze(0).repeat(self.time_steps, 1, 1)  # [T, N, 10]
        
        if use_prelif_for_loss:
            # Get both pre-LIF values for loss computation and spikes for similarity
            c5_spike, c5_prelif = self.output.reverse(target, detach_grad, act=True, return_prelif=True)
            c4_spike, c4_prelif = self.enc5.reverse(c5_spike, detach_grad, act=True, return_prelif=True)
            c3_spike, c3_prelif = self.enc4.reverse(c4_spike, detach_grad, act=True, return_prelif=True)
            c2_spike, c2_prelif = self.enc3.reverse(c3_spike, detach_grad, act=True, return_prelif=True)
            c1_spike, c1_prelif = self.enc2.reverse(c2_spike, detach_grad, act=True, return_prelif=True)
            c0 = self.enc1.reverse(c1_spike, detach_grad, act=False)  # [T, N, 784] - no LIF for input reconstruction
            
            signals_prelif = [c0, c1_prelif, c2_prelif, c3_prelif, c4_prelif, c5_prelif, target]
            signals_spikes = [c0, c1_spike, c2_spike, c3_spike, c4_spike, c5_spike, target]
            return signals_prelif, signals_spikes
        else:
            # Original behavior: use spike outputs
            c5 = self.output.reverse(target, detach_grad, act=True)     # [T, N, 256] - LIF activation
            c4 = self.enc5.reverse(c5, detach_grad, act=True)           # [T, N, 256] - LIF activation  
            c3 = self.enc4.reverse(c4, detach_grad, act=True)           # [T, N, 256] - LIF activation
            c2 = self.enc3.reverse(c3, detach_grad, act=True)           # [T, N, 256] - LIF activation
            c1 = self.enc2.reverse(c2, detach_grad, act=True)           # [T, N, 256] - LIF activation
            c0 = self.enc1.reverse(c1, detach_grad, act=False)          # [T, N, 784] - no LIF for input reconstruction
            
            return [c0, c1, c2, c3, c4, c5, target]


class SpikingLinearModel_CIFAR10(nn.Module):
    def __init__(self, args):
        super(SpikingLinearModel_CIFAR10, self).__init__()
        
        # Set default spiking parameters if not provided
        if not hasattr(args, 'tau'):
            args.tau = 2.0
        if not hasattr(args, 'time_steps'):
            args.time_steps = 10
        if not hasattr(args, 'atan_alpha'):
            args.atan_alpha = 2.0
        if not hasattr(args, 'v_threshold_forward'):
            args.v_threshold_forward = 1.0
        if not hasattr(args, 'v_threshold_backward'):
            args.v_threshold_backward = 1.0
        
        self.time_steps = args.time_steps

        self.enc1 = SpikingC2Linear(args, 3072, 1024, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.enc2 = SpikingC2Linear(args, 1024, 1024, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.enc3 = SpikingC2Linear(args, 1024, 1024, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.output = SpikingC2Linear(args, 1024, 10, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)

        self.forward_params = list()
        self.backward_params = list()
        for layer in [self.enc1, self.enc2, self.enc3, self.output]:
            forward_params, backward_params = layer.get_parameters()
            self.forward_params += forward_params
            self.backward_params += backward_params

    def forward(self, x, detach_grad=False, use_prelif_for_loss=False):
        # No reset here - should be reset at batch level
        
        if len(x.shape) == 2:
            x = x.unsqueeze(0).repeat(self.time_steps, 1, 1)
        
        if use_prelif_for_loss:
            # Get both pre-LIF values for loss computation and spikes for similarity
            a1_spike, a1_prelif = self.enc1(x, detach_grad, return_prelif=True)
            a2_spike, a2_prelif = self.enc2(a1_spike, detach_grad, return_prelif=True)
            a3_spike, a3_prelif = self.enc3(a2_spike, detach_grad, return_prelif=True)
            b = self.output(a3_spike, detach_grad, act=False)  # no LIF for output logits
            
            activations_prelif = [x, a1_prelif, a2_prelif, a3_prelif, b]
            activations_spikes = [x, a1_spike, a2_spike, a3_spike, b]
            return activations_prelif, activations_spikes
        else:
            # Original behavior: use spike outputs
            a1 = self.enc1(x, detach_grad)
            a2 = self.enc2(a1, detach_grad)
            a3 = self.enc3(a2, detach_grad)
            b = self.output(a3, detach_grad, act=False)  # no LIF for output logits
            return [x, a1, a2, a3, b]
    
    def reverse(self, target, detach_grad=True, use_prelif_for_loss=False):
        # No reset here - should be reset at batch level
        
        if len(target.shape) == 1: 
            target = F.one_hot(target, num_classes=10).float().to(target.device)
        if len(target.shape) == 2:
            target = target.unsqueeze(0).repeat(self.time_steps, 1, 1)
            
        if use_prelif_for_loss:
            # Get both pre-LIF values for loss computation and spikes for similarity
            c3_spike, c3_prelif = self.output.reverse(target, detach_grad, act=True, return_prelif=True)
            c2_spike, c2_prelif = self.enc3.reverse(c3_spike, detach_grad, act=True, return_prelif=True)
            c1_spike, c1_prelif = self.enc2.reverse(c2_spike, detach_grad, act=True, return_prelif=True)
            c0 = self.enc1.reverse(c1_spike, detach_grad, act=False)  # no LIF for input reconstruction
            
            signals_prelif = [c0, c1_prelif, c2_prelif, c3_prelif, target]
            signals_spikes = [c0, c1_spike, c2_spike, c3_spike, target]
            return signals_prelif, signals_spikes
        else:
            # Original behavior: use spike outputs
            c3 = self.output.reverse(target, detach_grad, act=True)     # LIF activation
            c2 = self.enc3.reverse(c3, detach_grad, act=True)           # LIF activation
            c1 = self.enc2.reverse(c2, detach_grad, act=True)           # LIF activation
            c0 = self.enc1.reverse(c1, detach_grad, act=False)          # no LIF for input reconstruction
            return [c0, c1, c2, c3, target]


class SpikingLinearModel_CIFAR100(nn.Module):
    def __init__(self, args):
        super(SpikingLinearModel_CIFAR100, self).__init__()
        
        # Set default spiking parameters if not provided
        if not hasattr(args, 'tau'):
            args.tau = 2.0
        if not hasattr(args, 'time_steps'):
            args.time_steps = 10
        if not hasattr(args, 'atan_alpha'):
            args.atan_alpha = 2.0
        if not hasattr(args, 'v_threshold_forward'):
            args.v_threshold_forward = 1.0
        if not hasattr(args, 'v_threshold_backward'):
            args.v_threshold_backward = 1.0
        
        self.time_steps = args.time_steps

        self.enc1 = SpikingC2Linear(args, 3072, 1024, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.enc2 = SpikingC2Linear(args, 1024, 1024, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.enc3 = SpikingC2Linear(args, 1024, 1024, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)
        self.output = SpikingC2Linear(args, 1024, 100, v_threshold_forward=args.v_threshold_forward, v_threshold_backward=args.v_threshold_backward)

        self.forward_params = list()
        self.backward_params = list()
        for layer in [self.enc1, self.enc2, self.enc3, self.output]:
            forward_params, backward_params = layer.get_parameters()
            self.forward_params += forward_params
            self.backward_params += backward_params
            
    def forward(self, x, detach_grad=False, use_prelif_for_loss=False):
        # No reset here - should be reset at batch level
        
        if len(x.shape) == 2:
            x = x.unsqueeze(0).repeat(self.time_steps, 1, 1)
        
        if use_prelif_for_loss:
            # Get both pre-LIF values for loss computation and spikes for similarity
            a1_spike, a1_prelif = self.enc1(x, detach_grad, return_prelif=True)
            a2_spike, a2_prelif = self.enc2(a1_spike, detach_grad, return_prelif=True)
            a3_spike, a3_prelif = self.enc3(a2_spike, detach_grad, return_prelif=True)
            b = self.output(a3_spike, detach_grad, act=False)  # no LIF for output logits
            
            activations_prelif = [x, a1_prelif, a2_prelif, a3_prelif, b]
            activations_spikes = [x, a1_spike, a2_spike, a3_spike, b]
            return activations_prelif, activations_spikes
        else:
            # Original behavior: use spike outputs
            a1 = self.enc1(x, detach_grad)
            a2 = self.enc2(a1, detach_grad)
            a3 = self.enc3(a2, detach_grad)
            b = self.output(a3, detach_grad, act=False)  # no LIF for output logits
            return [x, a1, a2, a3, b]
    
    def reverse(self, target, detach_grad=True, use_prelif_for_loss=False):
        # No reset here - should be reset at batch level
        
        if len(target.shape) == 1: 
            target = F.one_hot(target, num_classes=100).float().to(target.device)
        if len(target.shape) == 2:
            target = target.unsqueeze(0).repeat(self.time_steps, 1, 1)
            
        if use_prelif_for_loss:
            # Get both pre-LIF values for loss computation and spikes for similarity
            c3_spike, c3_prelif = self.output.reverse(target, detach_grad, act=True, return_prelif=True)
            c2_spike, c2_prelif = self.enc3.reverse(c3_spike, detach_grad, act=True, return_prelif=True)
            c1_spike, c1_prelif = self.enc2.reverse(c2_spike, detach_grad, act=True, return_prelif=True)
            c0 = self.enc1.reverse(c1_spike, detach_grad, act=False)  # no LIF for input reconstruction
            
            signals_prelif = [c0, c1_prelif, c2_prelif, c3_prelif, target]
            signals_spikes = [c0, c1_spike, c2_spike, c3_spike, target]
            return signals_prelif, signals_spikes
        else:
            # Original behavior: use spike outputs
            c3 = self.output.reverse(target, detach_grad, act=True)     # LIF activation
            c2 = self.enc3.reverse(c3, detach_grad, act=True)           # LIF activation 
            c1 = self.enc2.reverse(c2, detach_grad, act=True)           # LIF activation
            c0 = self.enc1.reverse(c1, detach_grad, act=False)          # no LIF for input reconstruction
            return [c0, c1, c2, c3, target]