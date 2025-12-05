import torch
import torch.nn as nn

# 基本的 C2f 模块
class C2f(nn.Module):
    
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super(C2f, self).__init__()
        
        self.c1 = c1  # 输入通道数
        self.c2 = c2  # 输出通道数
        self.n = n    # 内部块的数量
        self.shortcut = shortcut  # 是否使用 shortcut 连接
        self.g = g    # 分组卷积的数量
        self.e = e    # 内部通道扩展比
        
        # 初始化卷积层
        self.conv1 = nn.Conv2d(c1, int(c1 * e), kernel_size=3, padding=1, groups=g)
        self.conv2 = nn.Conv2d(int(c1 * e), c2, kernel_size=3, padding=1, groups=g)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        return x

# DSBottleneck 模块
class DSBottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5, k1=3, k2=7, d2=1):
        super().__init__()
        c_ = int(c1 * e)
        self.conv1 = nn.Conv2d(c1, c_, k1, padding=k1//2, dilation=1)
        self.conv2 = nn.Conv2d(c_, c_, k2, padding=(k2//2)*d2, dilation=d2)
        self.conv3 = nn.Conv2d(c_, c2, 1)
        self.relu = nn.ReLU()
        self.shortcut = shortcut and c1 == c2

    def forward(self, x):
        identity = x
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        out = self.conv3(out)
        if self.shortcut:
            out = out + identity
        return out

# DSC3k 模块
class DSC3k(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k1=3, k2=7, d2=1):
        super().__init__()
        # depthwise separable conv 3 kernel
        self.dw = nn.Conv2d(c1, c1, kernel_size=k1, padding=k1//2, groups=c1, dilation=1)
        self.pw = nn.Conv2d(c1, int(c1 * e), 1)
        self.dw2 = nn.Conv2d(int(c1 * e), int(c1 * e), kernel_size=k2, padding=(k2//2)*d2,
                             groups=int(c1 * e), dilation=d2)
        self.pw2 = nn.Conv2d(int(c1 * e), c2, 1)
        self.relu = nn.ReLU()
        self.shortcut = shortcut and c1 == c2

    def forward(self, x):
        identity = x
        out = self.relu(self.dw(x))
        out = self.relu(self.pw(out))
        out = self.relu(self.dw2(out))
        out = self.pw2(out)
        if self.shortcut:
            out = out + identity
        return out

# DSC3k2_MambaOptimized 模块
class DSC3k2_MambaOptimized(C2f):
    
    def __init__(self,
                 c1,          
                 c2,         
                 n=1,          
                 dsc3k=False,  
                 e=0.5,       
                 g=1,        
                 shortcut=True,
                 k1=3,       
                 k2=7,       
                 d2=1):
        super().__init__(c1, c2, n, shortcut, g, e)
        
        self.dsc3k = dsc3k
        self.e = e
        self.n = n
        self.k1 = k1
        self.k2 = k2
        self.d2 = d2
        self.shortcut = shortcut
        self.g = g

        # 使用 Mamba-style 优化（层合并，跳连接）
        self.m = nn.ModuleList(
            self._create_block() for _ in range(n)
        )

    def _create_block(self):
        if self.dsc3k:
            return DSC3k(
                self.c1, self.c2,
                n=2,
                shortcut=self.shortcut,
                g=self.g,
                e=self.e,
                k1=self.k1,
                k2=self.k2,
                d2=self.d2
            )
        else:
            return DSBottleneck(
                self.c1, self.c2,
                shortcut=self.shortcut,
                e=self.e,
                k1=self.k1,
                k2=self.k2,
                d2=self.d2
            )
    
    def forward(self, x):
        # 应用每个模块
        for block in self.m:
            x = block(x)
        return x

# 示例用法
if __name__ == "__main__":
    x = torch.randn(2, 64, 128, 128)  # 示例输入张量
    model1 = DSC3k2_MambaOptimized(c1=64, c2=64, n=2, dsc3k=False)
    output1 = model1(x)
    print(f"DSBottleneck (Mamba): {output1.shape}")

    model2 = DSC3k2_MambaOptimized(c1=64, c2=64, n=1, dsc3k=True)
    output2 = model2(x)
    print(f"DSC3k (Mamba): {output2.shape}")
