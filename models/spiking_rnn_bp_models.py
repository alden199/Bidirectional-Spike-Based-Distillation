import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# Add spikingjelly to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'spikingjelly'))

from spikingjelly.activation_based import neuron, surrogate, functional
from .spiking_rnn_bp_layers import SimpleSpikingRNNLayer

class SimpleSpikingRNN(nn.Module):
    """
    Simple single-layer Spiking RNN for sequence-to-sequence tasks
    Following the pattern of spiking_rnn_layers.py with time dimension expansion
    """
    def __init__(self, args, input_size, hidden_size, output_size):
        super(SimpleSpikingRNN, self).__init__()
        
        # Extract parameters from args
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Spiking parameters
        self.v_threshold = getattr(args, 'v_threshold', 1.0)
        
        # Add missing parameters that are expected by the layer
        if not hasattr(args, 'bias_init'):
            args.bias_init = "zero"  # Default bias initialization
        if not hasattr(args, 'weight_init'):
            args.weight_init = "default"  # Default weight initialization
        if not hasattr(args, 'init_mean'):
            args.init_mean = 0.0
        if not hasattr(args, 'init_std'):
            args.init_std = 0.05
        
        # Single layer RNN using the new SimpleSpikingRNNLayer
        self.rnn_layer = SimpleSpikingRNNLayer(
            args=args,
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            bias=True,
            v_threshold=self.v_threshold
        )
    
    def forward(self, x):
        """
        Forward pass for sequence-to-sequence
        Args:
            x: [batch_size, seq_len, input_size] - input sequences
        Returns:
            output: [batch_size, seq_len, output_size] - output sequences
        """
        # Pass through RNN layer with time expansion and compression
        output, _ = self.rnn_layer(x, detach_grad=True, act=True)
        
        return output

# Simplified factory function
def get_model_for_dataset(args, input_size, hidden_size, output_size):
    """
    Create simple spiking RNN model for any dataset
    """
    return SimpleSpikingRNN(args, input_size, hidden_size, output_size)