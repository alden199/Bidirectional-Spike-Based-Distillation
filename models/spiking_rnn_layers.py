import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import torch
import sys
import os

# Add spikingjelly to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'spikingjelly'))

from spikingjelly.activation_based import neuron, surrogate, functional, layer


class SpikingC2RNN(nn.Module):
    def __init__(self, args, input_size, hidden_size, output_size, fw_bias=True, bw_bias=True, 
                 v_threshold_forward=1.0, v_threshold_backward=1.0):
        super(SpikingC2RNN, self).__init__()

        # Get backend from args, default to torch
        backend = args.backend if hasattr(args, 'backend') else 'torch'
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Forward RNN components (input-to-hidden and hidden-to-hidden) - use multi-step mode
        self.forward_ih = layer.Linear(input_size, hidden_size, bias=fw_bias, step_mode='m')  # input to hidden
        self.forward_hh = layer.Linear(hidden_size, hidden_size, bias=fw_bias, step_mode='m')  # hidden to hidden
        self.forward_ho = layer.Linear(hidden_size, output_size, bias=fw_bias, step_mode="m") 
        
        # Backward RNN components (output-to-hidden and hidden-to-hidden) - use multi-step mode
        self.backward_oh = layer.Linear(output_size, hidden_size, bias=bw_bias, step_mode='m')  # output to hidden
        self.backward_hh = layer.Linear(hidden_size, hidden_size, bias=bw_bias, step_mode='m')  # hidden to hidden (backward)
        self.backward_hi = layer.Linear(hidden_size, input_size, bias=bw_bias, step_mode='m')   # hidden to output (reconstruction)
        
        # LIF neurons for forward path
        self.forward_lif = neuron.LIFNode(
            tau=args.tau if hasattr(args, 'tau') else 2.0,
            v_threshold=v_threshold_forward,
            surrogate_function=surrogate.ATan(alpha=args.atan_alpha if hasattr(args, 'atan_alpha') else 2.0),
            step_mode='s',  # single-step mode for RNN
            backend=backend
        )
        
        # LIF neurons for backward path  
        self.backward_lif = neuron.LIFNode(
            tau=args.tau if hasattr(args, 'tau') else 2.0,
            v_threshold=v_threshold_backward,
            surrogate_function=surrogate.ATan(alpha=args.atan_alpha if hasattr(args, 'atan_alpha') else 2.0),
            step_mode='s',  # single-step mode for RNN
            backend=backend
        )
        
        self.time_steps = args.time_steps if hasattr(args, 'time_steps') else 10

        # BatchNorm layers (optional)
        self.fw_bn = args.fw_bn if hasattr(args, 'fw_bn') else 0
        self.bw_bn = args.bw_bn if hasattr(args, 'bw_bn') else 0
        
        if self.fw_bn == 1:
            self.forward_bn = layer.BatchNorm1d(input_size, step_mode='m')
        elif self.fw_bn == 2:
            self.forward_bn = layer.BatchNorm1d(hidden_size, step_mode='m')
            
        if self.bw_bn == 1:
            self.backward_bn = layer.BatchNorm1d(hidden_size, step_mode='m')
        elif self.bw_bn == 2:
            self.backward_bn = layer.BatchNorm1d(input_size, step_mode='m')

        # Weight initialization
        self._initialize_weights(args)
        
        # Bias initialization
        if args.bias_init == "zero":
            if self.forward_ih.bias is not None: 
                self.forward_ih.bias.data.zero_()
            if self.forward_hh.bias is not None:
                self.forward_hh.bias.data.zero_()
            if self.forward_ho.bias is not None:
                self.forward_ho.bias.data.zero_()
            if self.backward_oh.bias is not None:
                self.backward_oh.bias.data.zero_()
            if self.backward_hh.bias is not None:
                self.backward_hh.bias.data.zero_()
            if self.backward_hi.bias is not None:
                self.backward_hi.bias.data.zero_()
    
    def _initialize_weights(self, args):
        """Initialize weights based on the specified method"""
        weight_init = getattr(args, 'weight_init', 'default')
        
        layers = [self.forward_ih, self.forward_hh, self.forward_ho, self.backward_oh, self.backward_hh, self.backward_hi]
        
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

    def get_parameters(self):
        forward_params = (list(self.forward_ih.parameters()) + 
                         list(self.forward_hh.parameters()) + 
                         list(self.forward_ho.parameters()) +
                         list(self.forward_lif.parameters()))
        backward_params = (list(self.backward_oh.parameters()) + 
                          list(self.backward_hh.parameters()) + 
                          list(self.backward_hi.parameters()) + 
                          list(self.backward_lif.parameters()))
        
        # Add BatchNorm parameters
        if hasattr(self, 'forward_bn'):
            forward_params += list(self.forward_bn.parameters())
        if hasattr(self, 'backward_bn'):
            backward_params += list(self.backward_bn.parameters())
            
        return forward_params, backward_params
    
    def forward(self, input, hidden=None, detach_grad=True, act=True):
        """
        Forward pass for RNN
        Args:
            input: [batch_size, input_size] or [T,N,input_size] - batched inputs
            hidden: [batch_size, hidden_size] - initial hidden state
            detach_grad: whether to detach gradients
            act: whether to apply LIF activation
        Returns:
            output: [T,batch_size, output_size] batched outputs
            hidden_t_1: [T,batch_size, hidden_size] - hidden state t + 1
        """
        if len(input.shape) == 2:
            input = input.unsqueeze(0).repeat(self.time_steps, 1, 1)  # [T, N, input_size]

        _, batch_size, input_size = input.shape
        
        # Initialize hidden state if not provided
        if hidden is None:
            hidden = torch.zeros(self.time_steps, batch_size, self.hidden_size, device=input.device)

        if len(hidden.shape) == 2:
            hidden = hidden.unsqueeze(0).repeat(self.time_steps, 1, 1)  # [T, N, input_size]

        
        if act:
            temp = self.forward_lif(hidden)
        else:
            temp = hidden
        if detach_grad:
            temp.detach()
        if self.fw_bn == 1:
            temp = self.forward_bn(temp)
        hidden_t_1 = self.forward_hh(temp) + self.forward_ih(input)
        output = self.forward_ho(hidden_t_1)
        if self.fw_bn == 2:
            hidden_t_1 = self.forward_bn(hidden_t_1)
        return output, hidden_t_1
    
    def reverse(self, target, hidden=None, detach_grad=True, act=True):
        """
        Reverse pass for RNN (backward reconstruction)
        Args:
            target: [batch_size, num_class] - sequence of target outputs
            hidden: [batch_size, hidden_size] - initial hidden state for reverse
            detach_grad: whether to detach gradients
            act: whether to apply LIF activation
        Returns:
            reconstruction: [seq_len, batch_size, input_size] - reconstructed inputs
            hidden_t_1: [T, batch_size, hidden_size] - predicted hidden state of t - 1
        """
        
        if len(target.shape) == 2:
            target = target.unsqueeze(0).repeat(self.time_steps, 1, 1)  

        _, batch_size, output_size = target.shape

        # Initialize hidden state if not provided
        if hidden is None:
            hidden = torch.zeros(self.time_steps, batch_size, self.hidden_size, device=target.device)

        if len(hidden.shape) == 2:
            hidden = hidden.unsqueeze(0).repeat(self.time_steps, 1, 1)  


        if act:
            temp = self.backward_lif(hidden)
        else:
            temp = hidden
        if detach_grad: 
            temp.detach()
        if self.bw_bn == 1:
            temp = self.backward_bn(temp)
        hidden_t_1 = self.backward_hh(temp) + self.backward_oh(target)
        reconstruction = self.backward_hi(hidden_t_1)
        if self.bw_bn == 2:
            hidden_t_1 = self.backward_bn(hidden_t_1)
        return reconstruction, hidden_t_1