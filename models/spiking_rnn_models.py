from .spiking_rnn_layers import SpikingC2RNN
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# Add spikingjelly to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'spikingjelly'))

from spikingjelly.activation_based import functional


class SpikingRNNModel_Custom(nn.Module):
    """
    Customizable Spiking RNN Model that can be configured with arbitrary layer sizes.
    """
    def __init__(self, args,input_size=None, hidden_size=None,output_size=None):
        super(SpikingRNNModel_Custom, self).__init__()
        
        # Set default spiking parameters if not provided
        if not hasattr(args, 'tau'):
            args.tau = 2.0
        if not hasattr(args, 'atan_alpha'):
            args.atan_alpha = 2.0
        if not hasattr(args, 'v_threshold_forward'):
            args.v_threshold_forward = 1.0
        if not hasattr(args, 'v_threshold_backward'):
            args.v_threshold_backward = 1.0
        
        # Parse layer sizes from args or use provided hidden_size
        if hidden_size is None:
            if hasattr(args, 'hidden_size') and args.hidden_size is not None:
                hidden_size = args.hidden_size

        self.hidden_size = hidden_size
        
        # Create RNN layers dynamically
        self.rnn_layer = SpikingC2RNN(
            args,
            input_size = input_size,
            hidden_size = hidden_size,
            output_size = output_size,
            v_threshold_forward=args.v_threshold_forward,
            v_threshold_backward=args.v_threshold_backward
        )
        self.forward_params,self.backward_params = self.rnn_layer.get_parameters()
    
    def forward(self, x_seq, detach_grad=True,act=True):
        """
        Forward pass through RNN layers
        Args:
            x_seq: [seq_len, batch_size, input_size] - input sequence
            detach_grad: whether to detach gradients
        Returns:
            all_outputs: list of [seq_len, batch_size, layer_size] for each layer
            all_hidden_states: list of [seq_len+1, batch_size, layer_size] for each layer
        """
        # Ensure input is 3D: [seq_len, batch_size, input_size]
        x_seq = x_seq.permute(1,0,2)
        all_outputs = []
        activations = []
        hidden = None
        for i, input in enumerate(x_seq):
            output, hidden = self.rnn_layer.forward(input,hidden,detach_grad,act)
            all_outputs.append(output)
            activations.append(hidden)
        
        return all_outputs, activations
    
    def reverse(self, target_seq, detach_grad=True,act = True):
        """
        Reverse pass through RNN layers
        Args:
            target_seq: [seq_len, batch_size, output_size] or [batch_size, output_size] - target sequence
            detach_grad: whether to detach gradients
        Returns:
            all_reconstructions: list of [seq_len, batch_size, layer_size] for each layer
            activations: list of [seq_len+1, batch_size, layer_size] for each layer
        """
        target_seq = target_seq.permute(1,0,2)
        all_reconstructions = []
        activations = []
        hidden = None
        for i, target in enumerate(target_seq):
            reconstruction,hidden = self.rnn_layer.reverse(target,hidden,detach_grad,act)
            all_reconstructions.append(reconstruction)
            activations.append(hidden)
           
        # Reverse the lists to match forward order
        all_reconstructions.reverse()
        activations.reverse()
        
        # Add the original target at the end
        all_reconstructions.append(target_seq)
        
        return all_reconstructions, activations

