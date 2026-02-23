import paddle
import paddle.nn as nn
import paddle.nn.functional as F

class LayerNorm(nn.Layer):
    """
    支持 Channel-first (N, C, H, W) 或 Channel-last (N, H, W, C) 的 LayerNorm
    ConvNeXt 中通常使用 channel-last 模式的 LayerNorm
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = self.create_parameter(
            shape=[normalized_shape],
            default_initializer=nn.initializer.Constant(1.0)
        )
        self.bias = self.create_parameter(
            shape=[normalized_shape],
            default_initializer=nn.initializer.Constant(0.0)
        )
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            # x shape: [N, C, H, W]
            u = x.mean(1, keepdim=True) # [N, 1, H, W]
            s = (x - u).pow(2).mean(1, keepdim=True) # [N, 1, H, W]
            x = (x - u) / paddle.sqrt(s + self.eps)
            # weight/bias shape: [C] -> [1, C, 1, 1]
            w = self.weight.reshape([1, -1, 1, 1])
            b = self.bias.reshape([1, -1, 1, 1])
            x = w * x + b
            return x

class ConvNeXtTiny(nn.Layer):
    """
    ConvNeXt-Tiny implementation for PaddlePaddle.
    Depths: [3, 3, 9, 3], Dims: [96, 192, 384, 768]
    """
    def __init__(self, num_classes=1000):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2D(3, 96, kernel_size=4, stride=4),
            LayerNorm(96, data_format="channels_first"),
            Block(96), Block(96), Block(96),
            
            nn.Sequential(
                LayerNorm(96, data_format="channels_first"),
                nn.Conv2D(96, 192, kernel_size=2, stride=2),
            ),
            Block(192), Block(192), Block(192),
            
            nn.Sequential(
                LayerNorm(192, data_format="channels_first"),
                nn.Conv2D(192, 384, kernel_size=2, stride=2),
            ),
            *[Block(384) for _ in range(9)],
            
            nn.Sequential(
                LayerNorm(384, data_format="channels_first"),
                nn.Conv2D(384, 768, kernel_size=2, stride=2),
            ),
            *[Block(768) for _ in range(3)],
            
            nn.AdaptiveAvgPool2D(1)
        )
        self.norm = nn.LayerNorm(768)
        self.head = nn.Linear(768, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.norm(x.flatten(1))
        x = self.head(x)
        return x

class Block(nn.Layer):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2D(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = self.create_parameter(
            shape=[dim],
            default_initializer=nn.initializer.Constant(1e-6)
        )

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.transpose([0, 2, 3, 1]) # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.transpose([0, 3, 1, 2]) # (N, H, W, C) -> (N, C, H, W)
        x = input + x
        return x

class EfficientNetV2S(nn.Layer):
    """
    Simplified EfficientNetV2-S implementation.
    """
    def __init__(self, num_classes=1000):
        super().__init__()
        # Simplified structure for demonstration/fallback
        # Actual V2-S is much more complex with Fused-MBConv
        self.features = nn.Sequential(
            nn.Conv2D(3, 24, 3, 2, 1),
            nn.BatchNorm2D(24),
            nn.Silu(),
            # Stage 1
            MBConv(24, 24, 1, 2),
            # Stage 2
            MBConv(24, 48, 2, 4),
            # Stage 3
            MBConv(48, 64, 2, 4),
            # Stage 4
            MBConv(64, 128, 2, 6),
            # Stage 5
            MBConv(128, 160, 1, 9),
            # Stage 6
            MBConv(160, 256, 2, 15),
            
            nn.Conv2D(256, 1280, 1),
            nn.BatchNorm2D(1280),
            nn.Silu(),
            nn.AdaptiveAvgPool2D(1)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

class MBConv(nn.Layer):
    def __init__(self, in_c, out_c, stride, expand_ratio):
        super().__init__()
        hidden_dim = in_c * expand_ratio
        self.use_res_connect = stride == 1 and in_c == out_c
        
        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2D(in_c, hidden_dim, 1, 1, 0),
                nn.BatchNorm2D(hidden_dim),
                nn.Silu()
            ])
        layers.extend([
            nn.Conv2D(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim),
            nn.BatchNorm2D(hidden_dim),
            nn.Silu(),
            nn.Conv2D(hidden_dim, out_c, 1, 1, 0),
            nn.BatchNorm2D(out_c)
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(x)
        return self.block(x)
