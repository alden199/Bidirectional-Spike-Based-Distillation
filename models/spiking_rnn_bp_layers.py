import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import torch
import sys
import os

# Add spikingjelly to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'spikingjelly'))

from spikingjelly.activation_based import neuron, surrogate, functional, layer

class SimpleSpikingRNNLayer(nn.Module):
    """
    Simple Spiking RNN Layer for BP training - only vanilla RNN
    Following the pattern of spiking_rnn_layers.py
    """
    def __init__(self, args, input_size, hidden_size, output_size, bias=True, 
                 v_threshold=1.0):
        super(SimpleSpikingRNNLayer, self).__init__()

        # Get backend and time steps from args
        backend = args.backend if hasattr(args, 'backend') else 'torch'
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Use spikingjelly layer.Linear with multi-step mode
        self.input_to_hidden = layer.Linear(input_size, hidden_size, bias=bias, step_mode='m')
        self.hidden_to_hidden = layer.Linear(hidden_size, hidden_size, bias=bias, step_mode='m')
        self.hidden_to_output = layer.Linear(hidden_size, output_size, bias=bias, step_mode='m')
        
        # LIF neuron for hidden state
        self.hidden_lif = neuron.LIFNode(
            tau=args.tau if hasattr(args, 'tau') else 2.0,
            v_threshold=v_threshold,
            surrogate_function=surrogate.ATan(alpha=args.atan_alpha if hasattr(args, 'atan_alpha') else 2.0),
            step_mode='s',  # single-step mode for RNN processing
            backend=backend
        )
        
        self.time_steps = args.time_steps if hasattr(args, 'time_steps') else 4

        # Weight initialization similar to spiking_rnn_layers
        self._initialize_weights(args)
        
        # Bias initialization
        if args.bias_init == "zero":
            if self.input_to_hidden.bias is not None: 
                self.input_to_hidden.bias.data.zero_()
            if self.hidden_to_hidden.bias is not None:
                self.hidden_to_hidden.bias.data.zero_()
            if self.hidden_to_output.bias is not None:
                self.hidden_to_output.bias.data.zero_()
    
    def _initialize_weights(self, args):
        """Initialize weights based on the specified method"""
        weight_init = getattr(args, 'weight_init', 'default')
        
        layers = [self.input_to_hidden, self.hidden_to_hidden, self.hidden_to_output]
        
        if weight_init == 'normal':
            # Normal (Gaussian) initialization
            init_mean = args.init_mean
            init_std = args.init_std
            
            for layer in layers:
                init.normal_(layer.weight, mean=init_mean, std=init_std)
                
        elif weight_init == 'xavier':
            # Xavier/Glorot initialization
            for layer in layers:
                init.xavier_uniform_(layer.weight)
                
        elif weight_init == 'kaiming':
            # Kaiming/He initialization  
            for layer in layers:
                init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        
        # Default uses PyTorch's default initialization

    def forward(self, input, hidden=None, detach_grad=True, act=True):
        """
        Forward pass for RNN
        Args:
            input: [batch_size, seq_len, input_size] - input sequences
            hidden: [batch_size, hidden_size] - initial hidden state (optional)
            detach_grad: whether to detach gradients
            act: whether to apply LIF activation
        Returns:
            output: [batch_size, seq_len, output_size] - output sequences (time dimension compressed)
            final_hidden: [batch_size, hidden_size] - final hidden state
        """
        batch_size, seq_len, input_size = input.shape
        
        # Expand input to time steps: [seq_len, batch_size, input_size] -> [T*seq_len, batch_size, input_size]
        input_expanded = input.permute(1, 0, 2).unsqueeze(1)  # [seq_len, 1, batch_size, input_size]
        input_expanded = input_expanded.repeat(1, self.time_steps, 1, 1)  # [seq_len, T, batch_size, input_size]
        input_expanded = input_expanded.view(-1, batch_size, input_size)  # [seq_len*T, batch_size, input_size]
        
        # Initialize hidden state if not provided
        if hidden is None:
            hidden = torch.zeros(self.time_steps, batch_size, self.hidden_size, device=input.device)
        else:
            # Expand hidden to time steps
            if len(hidden.shape) == 2:
                hidden = hidden.unsqueeze(0).repeat(self.time_steps, 1, 1)  # [T, batch_size, hidden_size]
        
        outputs = []
        
        # Process each sequence position
        for seq_idx in range(seq_len):
            # Get input for current sequence position across all time steps
            input_t = input_expanded[seq_idx*self.time_steps:(seq_idx+1)*self.time_steps]  # [T, batch_size, input_size]
            
            if act:
                temp = self.hidden_lif(hidden)
            else:
                temp = hidden
            if detach_grad:
                temp = temp.detach()
                
            # RNN computation: h_t = input_to_hidden(x_t) + hidden_to_hidden(h_{t-1})
            hidden = self.input_to_hidden(input_t) + self.hidden_to_hidden(temp)
            
            # Compute output for this sequence position
            output_t = self.hidden_to_output(hidden)
            
            # Sum over time steps and add to outputs: [T, batch_size, output_size] -> [batch_size, output_size]
            output_summed = torch.sum(output_t, dim=0)  # Sum over time dimension
            outputs.append(output_summed)
        
        # Stack outputs: [seq_len, batch_size, output_size] -> [batch_size, seq_len, output_size]
        final_output = torch.stack(outputs, dim=0).permute(1, 0, 2)
        
        # Final hidden state (sum over time dimension)
        final_hidden = torch.sum(hidden, dim=0)  # [batch_size, hidden_size]
        
        return final_output, final_hidden