"""
NVIDIA from jtremblay@gmail.com
"""

# Networks
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.utils.data
import torchvision.models as models
import snntorch as snn
from snntorch import surrogate
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch.nn import init

#Credit to https://github.com/jacobkimmel/pytorch_convgru for this ConvGRU implementation
#This is the implementation of the ConvGRU cell and network that I used in my project
class ConvGRUCell(nn.Module):
    """
    Generate a convolutional GRU cell
    """

    def __init__(self, input_size, hidden_size, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.reset_gate = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size, padding=padding)
        self.update_gate = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size, padding=padding)
        self.out_gate = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size, padding=padding)

        init.orthogonal(self.reset_gate.weight)
        init.orthogonal(self.update_gate.weight)
        init.orthogonal(self.out_gate.weight)
        init.constant(self.reset_gate.bias, 0.)
        init.constant(self.update_gate.bias, 0.)
        init.constant(self.out_gate.bias, 0.)


    def forward(self, input_, prev_state):

        # get batch and spatial sizes
        batch_size = input_.data.size()[0]
        spatial_size = input_.data.size()[2:]

        # generate empty prev_state, if None is provided
        if prev_state is None:
            state_size = [batch_size, self.hidden_size] + list(spatial_size)
            prev_state = torch.zeros(state_size, device=input_.device, dtype=input_.dtype)

        # data size is [batch, channel, height, width]
        stacked_inputs = torch.cat([input_, prev_state], dim=1)
        update = F.sigmoid(self.update_gate(stacked_inputs))
        reset = F.sigmoid(self.reset_gate(stacked_inputs))
        out_inputs = F.tanh(self.out_gate(torch.cat([input_, prev_state * reset], dim=1)))
        new_state = prev_state * (1 - update) + out_inputs * update

        return new_state


class ConvGRU(nn.Module):

    def __init__(self, input_size, hidden_sizes, kernel_sizes, n_layers):
        '''
        Generates a multi-layer convolutional GRU.
        Preserves spatial dimensions across cells, only altering depth.

        Parameters
        ----------
        input_size : integer. depth dimension of input tensors.
        hidden_sizes : integer or list. depth dimensions of hidden state.
            if integer, the same hidden size is used for all cells.
        kernel_sizes : integer or list. sizes of Conv2d gate kernels.
            if integer, the same kernel size is used for all cells.
        n_layers : integer. number of chained `ConvGRUCell`.
        '''

        super(ConvGRU, self).__init__()

        self.input_size = input_size

        if type(hidden_sizes) != list:
            self.hidden_sizes = [hidden_sizes]*n_layers
        else:
            assert len(hidden_sizes) == n_layers, '`hidden_sizes` must have the same length as n_layers'
            self.hidden_sizes = hidden_sizes
        if type(kernel_sizes) != list:
            self.kernel_sizes = [kernel_sizes]*n_layers
        else:
            assert len(kernel_sizes) == n_layers, '`kernel_sizes` must have the same length as n_layers'
            self.kernel_sizes = kernel_sizes

        self.n_layers = n_layers

        cells = []
        for i in range(self.n_layers):
            if i == 0:
                input_dim = self.input_size
            else:
                input_dim = self.hidden_sizes[i-1]

            cell = ConvGRUCell(input_dim, self.hidden_sizes[i], self.kernel_sizes[i])
            name = 'ConvGRUCell_' + str(i).zfill(2)

            setattr(self, name, cell)
            cells.append(getattr(self, name))

        self.cells = cells


    def forward(self, x, hidden=None):
        '''
        Parameters
        ----------
        x : 4D input tensor. (batch, channels, height, width).
        hidden : list of 4D hidden state representations. (batch, channels, height, width).

        Returns
        -------
        upd_hidden : 5D hidden representation. (layer, batch, channels, height, width).
        '''
        if not hidden:
            hidden = [None]*self.n_layers

        input_ = x

        upd_hidden = []

        for layer_idx in range(self.n_layers):
            cell = self.cells[layer_idx]
            cell_hidden = hidden[layer_idx]

            # pass through layer
            upd_cell_hidden = cell(input_, cell_hidden)
            upd_hidden.append(upd_cell_hidden)
            # update input_ to the last updated hidden layer for next pass
            input_ = upd_cell_hidden

        # retain tensors in list to allow different hidden sizes
        return upd_hidden

#My SNN backbone code
#Used the snnTorch library to implement the SNN
class SNNBackbone(nn.Module):
    def __init__(self, in_channels=2, out_channels=128):
        super().__init__()
        
        # Leaky Integrate-and-Fire (LIF) neurons
        beta = 0.9 
        spike_grad = surrogate.atan(alpha = 10.0)  # Arctan surrogate gradient 

        # 4 Layers of Conv + LIF
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv4 = nn.Conv2d(128, out_channels, kernel_size=3, stride=1, padding=1)
        self.lif4 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x_events):
        # input shape:[Batch size, time steps, 2 polarities, height, width]
        B, T, C, H, W = x_events.shape

        # reset membranes at the start of each forward pass
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()

        mem4_accum = []
        spk4_accum = []
        
        for t in range(T):
            x = x_events[:, t, ...]
            
            cur1 = self.conv1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            
            cur2 = self.conv2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            
            cur3 = self.conv3(spk2)
            spk3, mem3 = self.lif3(cur3, mem3)
            
            cur4 = self.conv4(spk3)
            spk4, mem4 = self.lif4(cur4, mem4)

            mem4_accum.append(mem4)
            spk4_accum.append(spk4)
            
        # Averages final spikes and membrane potentials over time
        out_dense = torch.stack(mem4_accum, dim=1).mean(dim=1)
        out_spikes = torch.stack(spk4_accum, dim=1).mean(dim=1)
        # We use the spikes as the output, its shape is [Batch, 128, H/8, W/8] because of stride and out_channels
        return out_spikes


#My ConvGRU backbone code that uses someone else's ConvGRUCell
class ConvGRUBackbone(nn.Module):
    def __init__(self, in_channels=2, out_channels=128):
        super().__init__()
        
        #Kept mostly identical to SNN code, uses ConvGRUCell instead of LIF neurons
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.gru1 = ConvGRUCell(input_size=32, hidden_size=32, kernel_size=1)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.gru2 = ConvGRUCell(input_size=64, hidden_size=64, kernel_size=1)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.gru3 = ConvGRUCell(input_size=128, hidden_size=128, kernel_size=1)

        self.conv4 = nn.Conv2d(128, out_channels, kernel_size=3, stride=1, padding=1)
        self.gru4 = ConvGRUCell(input_size=out_channels, hidden_size=out_channels, kernel_size=1)

    def forward(self, x_events):
        # input shape:[Batch size, time steps, 2 polarities, height, width]
        B, T, C, H, W = x_events.shape

        #empty memory
        mem1 = None
        mem2 = None
        mem3 = None
        mem4 = None
        
        for t in range(T):
            x = x_events[:, t, ...]
            
            cur1 = self.conv1(x)
            mem1 = self.gru1(cur1, mem1)
            
            cur2 = self.conv2(mem1)
            mem2 = self.gru2(cur2, mem2)
            
            cur3 = self.conv3(mem2)
            mem3 = self.gru3(cur3, mem3)
            
            cur4 = self.conv4(mem3)
            mem4 = self.gru4(cur4, mem4)

        # output, its shape is [Batch, 128, H/8, W/8]
        #we use final hidden state as output
        return mem4

#Original VGG backbone, unmodified from original DOPE paper
class OriginalBackbone(nn.Module):
    def __init__(self, in_channels=3, out_channels=128):
        super().__init__()
        vgg_full = models.vgg19(pretrained=False).features
        self.vgg = nn.Sequential()
        for i_layer in range(24):
            self.vgg.add_module(str(i_layer), vgg_full[i_layer])

        # Add some layers
        i_layer = 23
        self.vgg.add_module(
            str(i_layer), nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1)
        )
        self.vgg.add_module(str(i_layer + 1), nn.ReLU(inplace=True))
        self.vgg.add_module(
            str(i_layer + 2), nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1)
        )
        self.vgg.add_module(str(i_layer + 3), nn.ReLU(inplace=True))
    
    def forward(self, x):
        return self.vgg(x)

class DopeNetwork(nn.Module):
    def __init__(
        self,
        pretrained=False,
        numBeliefMap=9,
        stop_at_stage=6,  # number of stages to process (if less than total number of stages)
        backbone="spiking"
    ):
        super(DopeNetwork, self).__init__()

        self.stop_at_stage = stop_at_stage
        self.backbone_type = backbone
        if backbone == "spiking":
            self.backbone = SNNBackbone(in_channels=2, out_channels=128)
        elif backbone == "gru":
            self.backbone = ConvGRUBackbone(in_channels=2, out_channels=128)
        elif backbone == "original":
            self.backbone = OriginalBackbone(in_channels=3, out_channels=128)
        else:
            raise ValueError("Backbone must be either 'spiking' or 'gru' or 'original'")
        
        self.m1_2 = DopeNetwork.create_stage(128, numBeliefMap, True)
        self.m2_2 = DopeNetwork.create_stage(
            128 + numBeliefMap, numBeliefMap, False
        )
        self.m3_2 = DopeNetwork.create_stage(
            128 + numBeliefMap, numBeliefMap, False
        )
        self.m4_2 = DopeNetwork.create_stage(
            128 + numBeliefMap, numBeliefMap, False
        )
        self.m5_2 = DopeNetwork.create_stage(
            128 + numBeliefMap, numBeliefMap, False
        )
        self.m6_2 = DopeNetwork.create_stage(
            128 + numBeliefMap, numBeliefMap, False
        )

    def forward(self, x):
        """Runs inference on the neural network"""

        out1 = self.backbone(x)

        out1_2 = self.m1_2(out1)

        if self.stop_at_stage == 1:
            return [out1_2]

        # Concatenate previous belief map + original VGG features
        out2 = torch.cat([out1_2, out1], 1)
        out2_2 = self.m2_2(out2)

        if self.stop_at_stage == 2:
            return [out1_2, out2_2]

        out3 = torch.cat([out2_2, out1], 1)
        out3_2 = self.m3_2(out3)

        if self.stop_at_stage == 3:
            return [out1_2, out2_2, out3_2]

        out4 = torch.cat([out3_2, out1], 1)
        out4_2 = self.m4_2(out4)

        if self.stop_at_stage == 4:
            return [out1_2, out2_2, out3_2, out4_2]

        out5 = torch.cat([out4_2, out1], 1)
        out5_2 = self.m5_2(out5)

        if self.stop_at_stage == 5:
            return [out1_2, out2_2, out3_2, out4_2, out5_2]

        out6 = torch.cat([out5_2, out1], 1)
        out6_2 = self.m6_2(out6)

        return [out1_2, out2_2, out3_2, out4_2, out5_2, out6_2]

    @staticmethod
    def create_stage(in_channels, out_channels, first=False):
        """Create the neural network layers for a single stage."""

        model = nn.Sequential()
        mid_channels = 128
        if first:
            padding = 1
            kernel = 3
            count = 6
            final_channels = 512
        else:
            padding = 3
            kernel = 7
            count = 10
            final_channels = mid_channels

        # First convolution
        model.add_module(
            "0",
            nn.Conv2d(
                in_channels, mid_channels, kernel_size=kernel, stride=1, padding=padding
            ),
        )

        # Middle convolutions
        i = 1
        while i < count - 1:
            model.add_module(str(i), nn.ReLU(inplace=True))
            i += 1
            model.add_module(
                str(i),
                nn.Conv2d(
                    mid_channels,
                    mid_channels,
                    kernel_size=kernel,
                    stride=1,
                    padding=padding,
                ),
            )
            i += 1

        # Penultimate convolution
        model.add_module(str(i), nn.ReLU(inplace=True))
        i += 1
        model.add_module(
            str(i), nn.Conv2d(mid_channels, final_channels, kernel_size=1, stride=1)
        )
        i += 1

        # Last convolution
        model.add_module(str(i), nn.ReLU(inplace=True))
        i += 1
        model.add_module(
            str(i), nn.Conv2d(final_channels, out_channels, kernel_size=1, stride=1)
        )
        i += 1

        return model