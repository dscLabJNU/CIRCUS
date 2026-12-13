import numpy as np
import pandas as pd
import torch
import torch.utils.data
import torch.optim as optim
from torch.optim import Adam
from torch.nn import functional as F
from torch.nn import (Dropout, LeakyReLU, Linear, Module, ReLU, Sequential,
Conv2d, ConvTranspose2d, Sigmoid, init, BCELoss, CrossEntropyLoss,SmoothL1Loss, BatchNorm2d, GELU, LayerNorm, Identity, ModuleList, Parameter)
# from model.privacy_utils.rdp_accountant import compute_rdp, get_privacy_spent
from tqdm import tqdm
from timm.models.layers import DropPath, to_2tuple
import csv
import math
device = 'cuda' if torch.cuda.is_available() else 'cpu'




class Mlp(Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=LeakyReLU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = torch.nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = torch.nn.Linear(hidden_features, out_features)
        self.drop = torch.nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.act(x)
        x = self.drop(x)
        return x

class GlobalFilter(Module):
    #一个全局滤波器，通过傅里叶变换在频域中对输入数据进行操作，然后通过逆傅里叶变换将其转换回时域。
    def __init__(self, dim, side):
        super().__init__()
        self.w = side
        self.h = int(side/2)+1
        self.complex_weight = Parameter(torch.randn(self.w, self.h, dim, 2, dtype=torch.float32) * 0.02)
        

    def forward(self, x, spatial_size=None):
        B, N, C = x.shape
        if spatial_size is None:
            a = b = int(math.sqrt(N))
        else:
            a, b = spatial_size

        x = x.view(B, a, b, C)

        x = x.to(torch.float32)
        # print("x shape before rfft2: ", x.shape)
        x = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
        # print("x shape after rfft2: ", x.shape)
        weight = torch.view_as_complex(self.complex_weight)
        x = x * weight
        x = torch.fft.irfft2(x, s=(a, b), dim=(1, 2), norm='ortho')

        x = x.reshape(B, N, C)

        return x


class PatchEmbed(Module):
    """ 
    Image to Patch Embedding
    """
    #将图像数据转换为一系列的patch，并对这些patch进行嵌入
    def __init__(self, img_size, patch_size, in_chans=1, embed_dim=256):
        super().__init__()
        #将img_size和patch_size转换为二元组
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        #计算图像可以分割成的patch数量
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        #使用卷积层将每个patch映射到embed_dim维的向量
        self.proj = Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
       
        B, H, W, C = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
        return x

class Block(Module):

    def __init__(self, side, dim, drop_path = 0.2, dropout=0.2, mlp_ratio = 4.0):
        super().__init__()
        
        self.norm1 = LayerNorm(dim)
        self.filter = GlobalFilter(dim, side)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else Identity()
        self.norm2 = LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim*mlp_ratio), drop=dropout) 
        
    def forward(self, x):
        x = x + self.drop_path(self.mlp(self.norm2(self.filter(self.norm1(x)))))
        return x

class CFNO2d(Module):
    def __init__(self, side, dim, drop_path=0.2, dropout=0.2, mlp_ratio = 4.0, depth = 3, patch_size = 8, embed_dim = 256):
        '''
        dim here is actually the number of channels
        '''
        super().__init__()
        print("side: ", side)
        self.img_size = side
        # Here the patch_size setting is important.
        # We know for exmaple Adult dataset is wrapped as 24*24, with patch_size = 8, there will have 9 (3*3) patches after.
        # The image size, patch size will influence the setting in GFGenerator() function. Unfortunately, user may need to manually find the parameters for their own datasets.
        self.patch_size = patch_size
        #patch嵌入层
        self.patch_embed = PatchEmbed(img_size=self.img_size, patch_size=self.patch_size, embed_dim = embed_dim)
        num_patches = self.patch_embed.num_patches

        self.pos_embed = Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = Dropout(p=dropout)
        self.head = Linear(dim, 1)
        self.final_dropout = Dropout(dropout)
        self.norm = LayerNorm(dim)

        self.blocks = ModuleList([Block(self.img_size//self.patch_size, dim, drop_path, dropout, mlp_ratio) for i in range(depth)])

    def forward(self, x):
        #通过patch_embed将图像分割成patches并嵌入到高维空间中。
        x = self.patch_embed(x)
        #将位置嵌入加到嵌入后的patches上，并应用Dropout。
        x = x + self.pos_embed
        x = self.pos_drop(x)
        #然后和生成器一样走FFT
        for blk in self.blocks:
            x = blk(x)
        #最后，通过final_dropout（如果启用的话）和head线性层得到最终的预测值。
        x = self.norm(x).mean(1)
        x = self.final_dropout(x)
        x = self.head(x)

        return x



def pixel_upsample(x, H, W):
    """
    用于增大图片的尺寸，对输入图像数据x进行上采样
    """
    B, N, C = x.size()#B是batch_size，N是图像的像素数，C是通道数
    assert N == H*W
    x = x.permute(0, 2, 1)#将数据的维度从 (B, N, C) 调整为 (B, C, N)
    x = x.view(-1, C, H, W)#将数据重新塑形为 (B*1, C, H, W)
    x = torch.nn.PixelShuffle(2)(x)#将元素从低分辨率的网格重新排列到高分辨率的网格中。通道的分出来每个维度上的尺寸都会增加 2 倍
    B, C, H, W = x.size()
    x = x.view(-1, C, H*W)#上采样后的数据重新塑形为 (B, C, 4*H*W)
    x = x.permute(0,2,1)#使用 permute(0, 2, 1) 将数据的维度再次调整为 (B, N', C)，其中 N' = 4*H*W
    return x, H, W

class BlockGenerator(Module):
    #对应图1中的Fourier Network Block
    def __init__(self, side, dim = 64, drop_path = 0.2, dropout=0.2, mlp_ratio = 4.0, output_features = -1):
        super().__init__()
        self.norm1 = LayerNorm(dim)#初始化一个归一化层，对特征进行归一化处理
        self.filter = GlobalFilter(dim, side)#(i)二维离散傅里叶变换，(ii)在频域特征和可学习权值之间的元素明智乘法，(iii)二维反离散傅里叶变换。
        self.drop_path = DropPath(drop_path) if drop_path > 0 else Identity()#正则化技术
        self.norm2 = LayerNorm(dim)#归一化层
        #多层感知机
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim*mlp_ratio), drop=dropout) if output_features == -1 else Mlp(in_features=dim, hidden_features=int(dim*mlp_ratio), out_features = output_features, drop=dropout)
    def forward(self, x):
        x = x + self.drop_path((self.mlp(self.norm2(self.filter(self.norm1(x))))))
        return x



def determine_layers_disc(side, num_channels, patch_size, fno: int):
    layers_D = []
    if fno == 2:
        print("use 2d FNO as discriminator!")
        layers_D += [CFNO2d(side, num_channels, drop_path=0.2, dropout=0.2, mlp_ratio=4, depth=3, patch_size=patch_size)] # no sigmoid here since we wgan+gp as loss for discriminator
    else:
        num_channels = 64
        print("use default CNN as discriminator!")
        assert side >= 4 and side <= 64

        layer_dims = [(1, side), (num_channels, side // 2)]

        while layer_dims[-1][1] > 3 and len(layer_dims) < 4:
            layer_dims.append((layer_dims[-1][0] * 2, layer_dims[-1][1] // 2))

        layerNorms = []
        num_c = num_channels
        num_s = side / 2
        for l in range(len(layer_dims) - 1):
            layerNorms.append([int(num_c), int(num_s), int(num_s)])
            num_c = num_c * 2
            num_s = num_s / 2

        layers_D = []

        for prev, curr, ln in zip(layer_dims, layer_dims[1:], layerNorms):
            layers_D += [
                Conv2d(prev[0], curr[0], 4, 2, 1, bias=False),
                LayerNorm(ln),
                LeakyReLU(),
            ]

        layers_D += [Conv2d(layer_dims[-1][0], 1, layer_dims[-1][1], 1, 0), LeakyReLU()]
        
        
    return layers_D



def weights_init(m):
    classname = m.__class__.__name__
    
    if classname.find('Conv') != -1:
        init.normal_(m.weight.data, 0.0, 0.02)

    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0)
