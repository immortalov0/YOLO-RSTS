import torch
import torch.nn as nn
import torch.nn.functional as F

# 示例 CPCA 模块（你可以根据自己的实现替换）
class CPCA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 1)
        self.conv2 = nn.Conv2d(channels, channels, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x1, x2):
        B, C, H, W = x1.size()
        query = self.conv1(x1).view(B, C, -1)
        key = self.conv2(x2).view(B, C, -1)
        value = x2.view(B, C, -1)

        attention = self.softmax(torch.bmm(query.permute(0, 2, 1), key))
        out = torch.bmm(value, attention.permute(0, 2, 1)).view(B, C, H, W)
        return out

# 示例 GAM 注意力机制（你可以用自己的 GAM 模块）
class GAMAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel attention
        ca = self.channel_attention(x)
        x = x * ca
        # Spatial attention
        avg = torch.mean(x, dim=1, keepdim=True)
        max_ = torch.max(x, dim=1, keepdim=True)[0]
        sa = self.spatial_attention(torch.cat([avg, max_], dim=1))
        return x * sa

# ? 主融合模块
class CPCA_GAM_Fusion(nn.Module):
    def __init__(self, c1, c2=None, shortcut=False, g=1):  # 接收4个参数
        super().__init__()
        c2 = c2 or c1  # 默认输出通道 = 输入通道
        self.cpca = CPCA(c1)
        self.gam = GAMAttention(c1)
        self.fuse = nn.Sequential(
            nn.Conv2d(c1 * 2, c2, 1, groups=g, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True)
        )
        self.shortcut = shortcut and c1 == c2

    def forward(self, x):
        cpca_out = self.cpca(x, x)   # 两路分支可在此扩展为 x1, x2
        gam_out = self.gam(x)
        out = torch.cat([cpca_out, gam_out], dim=1)
        out = self.fuse(out)
        if self.shortcut:
            out = out + x
        return out
