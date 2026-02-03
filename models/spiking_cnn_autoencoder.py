"""
Spiking CNN Autoencoder Models with readout system
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import neuron, layer

from .spiking_cnn_layers import get_surrogate_function, SpikingC2ConvStride1, SpikingC2Pool, SpikingC2View, SpikingC2Linear, SpikingC2Conv, SpikingC2ConvTrans




class SpikingCNNModel_ConvAutoEncoder(nn.Module):
    """Spiking CNN Autoencoder - directly inherits from CIFAR10 version for compatibility"""
    def __init__(self, args):
        super(SpikingCNNModel_ConvAutoEncoder, self).__init__()
        
        # Store args and time steps
        self.args = args
        self.time_steps = args.time_steps
        
        # Use existing layers from spiking_cnn_layers_readout.py  
        # 3-layer encoder - using SpikingC2Conv (stride=2, built-in upsample in reverse) - 2x wider
        self.enc1 = SpikingC2Conv(args, args.num_chn, 128, 3)   # 2x wider: 64->128
        self.enc2 = SpikingC2Conv(args, 128, 256, 3)            # 2x wider: 128->256
        self.enc3 = SpikingC2Conv(args, 256, 512, 3)            # 2x wider: 256->512
        
        # 3-layer decoder - using SpikingC2ConvTrans (matches C2ConvTrans exactly) - 2x wider
        self.dec3 = SpikingC2ConvTrans(args, 512, 256, 3)       # 2x wider: 256->128 -> 512->256
        self.dec2 = SpikingC2ConvTrans(args, 256, 128, 3)       # 2x wider: 128->64 -> 256->128
        self.dec1 = SpikingC2ConvTrans(args, 128, args.num_chn, 3)  # 2x wider: 64->args.num_chn -> 128->args.num_chn
        
        # Collect parameters
        self.forward_params = list()
        self.backward_params = list()
        for model_layer in [self.enc1, self.enc2, self.enc3, self.dec3, self.dec2, self.dec1]:
            forward_params, backward_params = model_layer.get_parameters()
            self.forward_params += forward_params
            self.backward_params += backward_params
    
    def forward(self, x, detach_grad=False, return_spikes_for_stats=False, use_prelif_for_loss=False):
        # Convert input to time-stepped format if needed
        if len(x.shape) == 4:  # [N, C, H, W]
            x = x.unsqueeze(0).repeat(self.time_steps, 1, 1, 1, 1)  # [T, N, C, H, W]
        
        # Check if readout is enabled from args
        try:
            use_spike_readout = hasattr(self, 'args') and getattr(self.args, 'use_spike_readout', False)
        except:
            use_spike_readout = False
        
        if use_prelif_for_loss and not use_spike_readout:
            # Forward pass - exactly matching CNN autoencoder structure
            # Encoder layers: SpikingC2Conv does stride=2 conv directly (matching C2Conv)
            a1_spike, a1_prelif = self.enc1(x, detach_grad, return_prelif=True)       # 32->16 (stride=2)
            a2_spike, a2_prelif = self.enc2(a1_spike, detach_grad, return_prelif=True) # 16->8 (stride=2)
            a3_prelif = self.enc3(a2_spike, detach_grad, act=False)  # 8->4 (stride=2, no LIF - bottleneck as float)
            
            # Decoder layers: SpikingC2ConvTrans (matches C2ConvTrans exactly - upsample+conv built-in)
            b3_spike, b3_prelif = self.dec3(a3_prelif, detach_grad, return_prelif=True) # 4->8 (built-in upsample+conv)
            b2_spike, b2_prelif = self.dec2(b3_spike, detach_grad, return_prelif=True) # 8->16 (built-in upsample+conv)
            b1_prelif = self.dec1(b2_spike, detach_grad, act=False)  # 16->32 (built-in upsample+conv, no LIF)
            
            # Return PRELIF features following CNN autoencoder: [x, a1, a2, a3, b3, b2, b1]
            # Shapes: [32x32, 16x16, 8x8, 4x4, 8x8, 16x16, 32x32] - PERFECT alignment!
            prelif_features = [x, a1_prelif, a2_prelif, a3_prelif, b3_prelif, b2_prelif, b1_prelif]
            
            if return_spikes_for_stats:
                # For stats, return spike versions (except bottleneck enc3 and final layer which have no LIF)
                spike_features = [x, a1_spike, a2_spike, a3_prelif, b3_spike, b2_spike, b1_prelif]
                return prelif_features, spike_features
            
            return prelif_features
        elif use_spike_readout:
            # Readout mode: bottleneck layer returns readout instead of prelif
            # Encoder layers
            a1_spike, a1_prelif = self.enc1(x, detach_grad, return_prelif=True)
            a2_spike, a2_prelif = self.enc2(a1_spike, detach_grad, return_prelif=True)
            a3_spike, a3_readout = self.enc3(a2_spike, detach_grad, return_readout=True)  # bottleneck returns readout
            
            # Decoder layers
            b3_spike, b3_prelif = self.dec3(a3_spike, detach_grad, return_prelif=True)
            b2_spike, b2_prelif = self.dec2(b3_spike, detach_grad, return_prelif=True)
            b1_prelif = self.dec1(b2_spike, detach_grad, act=False)
            
            # Return features with readout at bottleneck: [x, a1_prelif, a2_prelif, a3_readout, b3_prelif, b2_prelif, b1_prelif]
            readout_features = [x, a1_prelif, a2_prelif, a3_readout, b3_prelif, b2_prelif, b1_prelif]
            
            if return_spikes_for_stats:
                spike_features = [x, a1_spike, a2_spike, a3_spike, b3_spike, b2_spike, b1_prelif]
                return readout_features, spike_features
            
            return readout_features
        else:
            # Standard spike mode
            a1_spike = self.enc1(x, detach_grad)
            a2_spike = self.enc2(a1_spike, detach_grad)
            a3_spike = self.enc3(a2_spike, detach_grad)
            
            b3_spike = self.dec3(a3_spike, detach_grad)
            b2_spike = self.dec2(b3_spike, detach_grad)
            b1_spike = self.dec1(b2_spike, detach_grad)
            
            return [x, a1_spike, a2_spike, a3_spike, b3_spike, b2_spike, b1_spike]
    
    def reverse(self, target, detach_grad=True, return_spikes_for_stats=False, use_prelif_for_loss=False):
        # Convert target to time-stepped format if needed
        if len(target.shape) == 4:  # [N, C, H, W]
            target = target.unsqueeze(0).repeat(self.time_steps, 1, 1, 1, 1)  # [T, N, C, H, W]
        
        # Check if readout is enabled from args
        try:
            use_spike_readout = hasattr(self, 'args') and getattr(self.args, 'use_spike_readout', False)
        except:
            use_spike_readout = False
        
        if use_prelif_for_loss and not use_spike_readout:
            # Reverse pass - EXACTLY matching CNN autoencoder reverse logic
            # Decoder reverse: SpikingC2ConvTrans.reverse (matches C2ConvTrans.reverse exactly - stride=2 built-in)
            c1_spike, c1_prelif = self.dec1.reverse(target, detach_grad, return_prelif=True)  # 32->16 (stride=2)
            c2_spike, c2_prelif = self.dec2.reverse(c1_spike, detach_grad, return_prelif=True)  # 16->8 (stride=2)
            c3_prelif = self.dec3.reverse(c2_spike, detach_grad, act=False)   # 8->4 (stride=2, no LIF - bottleneck as float)
            
            # Encoder reverse: SpikingC2Conv.reverse (matches C2Conv.reverse exactly - upsample built-in)
            d2_spike, d2_prelif = self.enc3.reverse(c3_prelif, detach_grad, return_prelif=True)  # 4->8 (upsample+conv)
            d1_spike, d1_prelif = self.enc2.reverse(d2_spike, detach_grad, return_prelif=True)  # 8->16 (upsample+conv)
            d0_prelif = self.enc1.reverse(d1_spike, detach_grad, act=False)  # 16->32 (upsample+conv, no LIF)
            
            # Return PRELIF features following CNN autoencoder: [d0, d1, d2, c3, c2, c1, target]
            # Shapes: [32x32, 16x16, 8x8, 4x4, 8x8, 16x16, 32x32] - PERFECT alignment!
            prelif_features = [d0_prelif, d1_prelif, d2_prelif, c3_prelif, c2_prelif, c1_prelif, target]
            
            if return_spikes_for_stats:
                spike_features = [d0_prelif, d1_spike, d2_spike, c3_prelif, c2_spike, c1_spike, target]
                return prelif_features, spike_features
            
            return prelif_features
        elif use_spike_readout:
            # Readout mode: bottleneck layer returns readout instead of prelif
            # Decoder reverse
            c1_spike, c1_prelif = self.dec1.reverse(target, detach_grad, return_prelif=True)
            c2_spike, c2_prelif = self.dec2.reverse(c1_spike, detach_grad, return_prelif=True)
            c3_spike, c3_readout = self.dec3.reverse(c2_spike, detach_grad, return_readout=True)  # bottleneck returns readout
            
            # Encoder reverse
            d2_spike, d2_prelif = self.enc3.reverse(c3_spike, detach_grad, return_prelif=True)
            d1_spike, d1_prelif = self.enc2.reverse(d2_spike, detach_grad, return_prelif=True)
            d0_prelif = self.enc1.reverse(d1_spike, detach_grad, act=False)
            
            # Return features with readout at bottleneck: [d0_prelif, d1_prelif, d2_prelif, c3_readout, c2_prelif, c1_prelif, target]
            readout_features = [d0_prelif, d1_prelif, d2_prelif, c3_readout, c2_prelif, c1_prelif, target]
            
            if return_spikes_for_stats:
                spike_features = [d0_prelif, d1_spike, d2_spike, c3_spike, c2_spike, c1_spike, target]
                return readout_features, spike_features
            
            return readout_features
        else:
            # Standard spike mode
            c1_spike = self.dec1.reverse(target, detach_grad)
            c2_spike = self.dec2.reverse(c1_spike, detach_grad)
            c3_spike = self.dec3.reverse(c2_spike, detach_grad)
            
            d2_spike = self.enc3.reverse(c3_spike, detach_grad)
            d1_spike = self.enc2.reverse(d2_spike, detach_grad)
            d0_spike = self.enc1.reverse(d1_spike, detach_grad)
            
            return [d0_spike, d1_spike, d2_spike, c3_spike, c2_spike, c1_spike, target]


class SpikingCNNModel_ConvAutoEncoder_MNIST28(nn.Module):
    """Spiking CNN Autoencoder optimized for 28x28 inputs (MNIST/Fashion-MNIST)"""
    def __init__(self, args):
        super(SpikingCNNModel_ConvAutoEncoder_MNIST28, self).__init__()
        
        # Store args and time steps
        self.args = args
        self.time_steps = args.time_steps
        
        # 28x28 optimized architecture: 28->14->7->7 (no further downsampling from 7x7)
        # Encoder: 28x28 -> 14x14 -> 7x7 -> 7x7 (bottleneck)
        self.enc1 = SpikingC2Conv(args, args.num_chn, 128, 3)      # 28->14 (stride=2)
        self.enc2 = SpikingC2Conv(args, 128, 256, 3)              # 14->7 (stride=2)
        self.enc3 = SpikingC2ConvStride1(args, 256, 512, 3)       # 7->7 (stride=1, bottleneck)
        
        # Decoder: 7x7 -> 7x7 -> 14x14 -> 28x28
        self.dec3 = SpikingC2ConvStride1(args, 512, 256, 3)       # 7->7 (stride=1)
        self.dec2 = SpikingC2ConvTrans(args, 256, 128, 3)         # 7->14 (upsample)
        self.dec1 = SpikingC2ConvTrans(args, 128, args.num_chn, 3) # 14->28 (upsample)
        
        # Collect parameters
        self.forward_params = list()
        self.backward_params = list()
        for model_layer in [self.enc1, self.enc2, self.enc3, self.dec3, self.dec2, self.dec1]:
            forward_params, backward_params = model_layer.get_parameters()
            self.forward_params += forward_params
            self.backward_params += backward_params
    
    def forward(self, x, detach_grad=False, return_spikes_for_stats=False, use_prelif_for_loss=False):
        # Convert input to time-stepped format if needed
        if len(x.shape) == 4:  # [N, C, H, W]
            x = x.unsqueeze(0).repeat(self.time_steps, 1, 1, 1, 1)  # [T, N, C, H, W]
        
        # Check if readout is enabled from args
        try:
            use_spike_readout = hasattr(self, 'args') and getattr(self.args, 'use_spike_readout', False)
        except:
            use_spike_readout = False
        
        if use_prelif_for_loss and not use_spike_readout:
            # Forward pass with prelif
            a1_spike, a1_prelif = self.enc1(x, detach_grad, return_prelif=True)       # 28->14
            a2_spike, a2_prelif = self.enc2(a1_spike, detach_grad, return_prelif=True) # 14->7
            a3_prelif = self.enc3(a2_spike, detach_grad, act=False)  # 7->7 (bottleneck, no LIF)
            
            # Decoder layers
            b3_spike, b3_prelif = self.dec3(a3_prelif, detach_grad, return_prelif=True) # 7->7
            b2_spike, b2_prelif = self.dec2(b3_spike, detach_grad, return_prelif=True) # 7->14
            b1_prelif = self.dec1(b2_spike, detach_grad, act=False)  # 14->28 (no LIF)
            
            # Return prelif features: [x, a1, a2, a3, b3, b2, b1]
            prelif_features = [x, a1_prelif, a2_prelif, a3_prelif, b3_prelif, b2_prelif, b1_prelif]
            
            if return_spikes_for_stats:
                spike_features = [x, a1_spike, a2_spike, a3_prelif, b3_spike, b2_spike, b1_prelif]
                return prelif_features, spike_features
            
            return prelif_features
        elif use_spike_readout:
            # Readout mode: bottleneck layer returns readout instead of prelif
            a1_spike, a1_prelif = self.enc1(x, detach_grad, return_prelif=True)
            a2_spike, a2_prelif = self.enc2(a1_spike, detach_grad, return_prelif=True)
            a3_spike, a3_readout = self.enc3(a2_spike, detach_grad, return_readout=True)  # bottleneck readout
            
            # Decoder layers
            b3_spike, b3_prelif = self.dec3(a3_spike, detach_grad, return_prelif=True)
            b2_spike, b2_prelif = self.dec2(b3_spike, detach_grad, return_prelif=True)
            b1_prelif = self.dec1(b2_spike, detach_grad, act=False)
            
            # Return features with readout at bottleneck
            readout_features = [x, a1_prelif, a2_prelif, a3_readout, b3_prelif, b2_prelif, b1_prelif]
            
            if return_spikes_for_stats:
                spike_features = [x, a1_spike, a2_spike, a3_spike, b3_spike, b2_spike, b1_prelif]
                return readout_features, spike_features
            
            return readout_features
        else:
            # Standard spike mode
            a1_spike = self.enc1(x, detach_grad)
            a2_spike = self.enc2(a1_spike, detach_grad)
            a3_spike = self.enc3(a2_spike, detach_grad)
            
            b3_spike = self.dec3(a3_spike, detach_grad)
            b2_spike = self.dec2(b3_spike, detach_grad)
            b1_spike = self.dec1(b2_spike, detach_grad)
            
            return [x, a1_spike, a2_spike, a3_spike, b3_spike, b2_spike, b1_spike]
    
    def reverse(self, target, detach_grad=True, return_spikes_for_stats=False, use_prelif_for_loss=False):
        # Convert target to time-stepped format if needed
        if len(target.shape) == 4:  # [N, C, H, W]
            target = target.unsqueeze(0).repeat(self.time_steps, 1, 1, 1, 1)  # [T, N, C, H, W]
        
        # Check if readout is enabled from args
        try:
            use_spike_readout = hasattr(self, 'args') and getattr(self.args, 'use_spike_readout', False)
        except:
            use_spike_readout = False
        
        if use_prelif_for_loss and not use_spike_readout:
            # Reverse pass with prelif
            c1_spike, c1_prelif = self.dec1.reverse(target, detach_grad, return_prelif=True)  # 28->14
            c2_spike, c2_prelif = self.dec2.reverse(c1_spike, detach_grad, return_prelif=True)  # 14->7
            c3_prelif = self.dec3.reverse(c2_spike, detach_grad, act=False)   # 7->7 (bottleneck, no LIF)
            
            # Encoder reverse
            d2_spike, d2_prelif = self.enc3.reverse(c3_prelif, detach_grad, return_prelif=True)  # 7->7
            d1_spike, d1_prelif = self.enc2.reverse(d2_spike, detach_grad, return_prelif=True)  # 7->14
            d0_prelif = self.enc1.reverse(d1_spike, detach_grad, act=False)  # 14->28 (no LIF)
            
            # Return prelif features: [d0, d1, d2, c3, c2, c1, target]
            prelif_features = [d0_prelif, d1_prelif, d2_prelif, c3_prelif, c2_prelif, c1_prelif, target]
            
            if return_spikes_for_stats:
                spike_features = [d0_prelif, d1_spike, d2_spike, c3_prelif, c2_spike, c1_spike, target]
                return prelif_features, spike_features
            
            return prelif_features
        elif use_spike_readout:
            # Readout mode: bottleneck layer returns readout instead of prelif
            c1_spike, c1_prelif = self.dec1.reverse(target, detach_grad, return_prelif=True)
            c2_spike, c2_prelif = self.dec2.reverse(c1_spike, detach_grad, return_prelif=True)
            c3_spike, c3_readout = self.dec3.reverse(c2_spike, detach_grad, return_readout=True)  # bottleneck readout
            
            # Encoder reverse
            d2_spike, d2_prelif = self.enc3.reverse(c3_spike, detach_grad, return_prelif=True)
            d1_spike, d1_prelif = self.enc2.reverse(d2_spike, detach_grad, return_prelif=True)
            d0_prelif = self.enc1.reverse(d1_spike, detach_grad, act=False)
            
            # Return features with readout at bottleneck
            readout_features = [d0_prelif, d1_prelif, d2_prelif, c3_readout, c2_prelif, c1_prelif, target]
            
            if return_spikes_for_stats:
                spike_features = [d0_prelif, d1_spike, d2_spike, c3_spike, c2_spike, c1_spike, target]
                return readout_features, spike_features
            
            return readout_features
        else:
            # Standard spike mode
            c1_spike = self.dec1.reverse(target, detach_grad)
            c2_spike = self.dec2.reverse(c1_spike, detach_grad)
            c3_spike = self.dec3.reverse(c2_spike, detach_grad)
            
            d2_spike = self.enc3.reverse(c3_spike, detach_grad)
            d1_spike = self.enc2.reverse(d2_spike, detach_grad)
            d0_spike = self.enc1.reverse(d1_spike, detach_grad)
            
            return [d0_spike, d1_spike, d2_spike, c3_spike, c2_spike, c1_spike, target]


class SpikingCNNModel_ConvAutoEncoder_CIFAR10(SpikingCNNModel_ConvAutoEncoder):
    """3-layer Spiking CNN Autoencoder for CIFAR10 - identical to base class"""
    def __init__(self, args):
        super(SpikingCNNModel_ConvAutoEncoder_CIFAR10, self).__init__(args)