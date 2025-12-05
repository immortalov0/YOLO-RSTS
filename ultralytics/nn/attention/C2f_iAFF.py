import torch
import torch.nn as nn
import torch.nn.functional as F

# Depthwise Separable Convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, stride=stride, 
                                   padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.SiLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)

# C2f Block with lightweight design
class LightweightC2f(nn.Module):
    def __init__(self, in_channels, out_channels, expansion_ratio=0.5, n=2):
        super().__init__()
        
        # Reduced intermediate channels based on expansion ratio for lightweight design
        hidden_channels = int(out_channels * expansion_ratio)
        
        # Multi-branch convolution: Using different kernel sizes
        self.conv1x1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1)
        self.conv3x3 = DepthwiseSeparableConv(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv5x5 = DepthwiseSeparableConv(in_channels, hidden_channels, kernel_size=5, padding=2)

        # A lightweight Bottleneck block to further refine features
        self.bottlenecks = nn.ModuleList([DepthwiseSeparableConv(hidden_channels, hidden_channels, kernel_size=3, padding=1) for _ in range(n)])
        
        # Output convolution to match the final output channels
        self.final_conv = nn.Conv2d(3 * hidden_channels, out_channels, kernel_size=1)

    def forward(self, x):
        # Initial convolutions for multi-scale feature extraction
        x1 = self.conv1x1(x)
        x2 = self.conv3x3(x)
        x3 = self.conv5x5(x)
        
        # Apply bottleneck blocks for feature refinement
        x2 = self.bottlenecks[0](x2)
        x3 = self.bottlenecks[1](x3)
        
        # Concatenate all the outputs from the different convolutions
        fused_features = torch.cat([x1, x2, x3], dim=1)
        
        # Apply final convolution to fuse features into the desired output
        output = self.final_conv(fused_features)
        
        return output

# Testing the lightweight C2f block
if __name__ == "__main__":
    model = LightweightC2f(in_channels=64, out_channels=128)
    x = torch.randn(1, 64, 128, 128)  # Input tensor: (batch_size, channels, height, width)
    y = model(x)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
