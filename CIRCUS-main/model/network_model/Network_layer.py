import numpy as np
import torch
import torch.nn as nn  
import torch.nn.init as init  
import torch.nn.functional as F
class Linear(nn.Module):

    def __init__(self, output_dim):
        super(Linear, self).__init__()  
        self.output_dim = output_dim
    
    def set_input_shape(self, input_shape):
        batch_size, self.input_dim = input_shape
        self.input_shape = [batch_size, self.input_dim]
        self.output_shape = [batch_size, self.output_dim]
        self.layer = nn.Linear(self.input_dim, self.output_dim)
        #初始化权重和偏置

    def get_output_shape(self):
        return self.output_shape
    
    def forward(self, x):
        return self.layer(x)
    

class Conv2D(nn.Module):

    def __init__(self, output_channels, kernel_size, stride, padding): 
        '''
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 步长
        padding: 填充方式
        '''
        super(Conv2D, self).__init__()  
        # PyTorch's Conv2d expects kernel_size as a single integer or a tuple of two integers  
        if isinstance(kernel_size, int):  
            kernel_size = (kernel_size, kernel_size)  
        # Initialize the convolution layer  
        self.conv = nn.Conv2d(in_channels=None,  # Will be set later by set_input_shape  
                              out_channels=output_channels,  
                              kernel_size=kernel_size,  
                              stride=stride,  
                              padding=padding,  
                              bias=True)  # Bias is initialized automatically  
    def set_input_shape(self, input_shape):  
    # PyTorch does not require explicitly setting the input shape for Conv2d  
    # but we can use this method to ensure the in_channels are set correctly   
        batch_size, input_channels, rows, cols = input_shape 
        self.conv.in_channels = input_channels
    def init_weights(self):  
    # 自定义权重初始化  
        init.normal_(self.conv.weight, mean=0.0, std=0.05)  # 例如，使用正态分布初始化权重  
            
        # 如果启用了偏置，也可以自定义偏置初始化  
        if self.conv.bias is not None:  
            init.constant_(self.conv.bias, 0.1)  # 例如，将偏置初始化为0.1  
    def get_output_shape(self):  
        # 假设input_shape是(C, H, W)，但在实际应用中，它可能是(N, C, H, W)  
        # 我们只关心C, H, W  
        if len(self.input_shape) == 4:  
            N, C, H, W = self.input_shape
        else:
            C, H, W = self.input_shape  # 如果input_shape是(N, C, H, W)，则使用input_shape[1:]  
  
        # 计算输出形状  
        out_H = (H + 2 * self.conv.padding[0] - self.conv.kernel_size[0]) // self.conv.stride[0] + 1  
        out_W = (W + 2 * self.conv.padding[1] - self.conv.kernel_size[1]) // self.conv.stride[1] + 1  
        out_shape = (self.conv.out_channels, out_H, out_W)  
  
        # 如果输入形状包含批量大小N，则返回(N, ) + out_shape  
        if len(self.input_shape) == 4:  
            N = self.input_shape[0]  
            out_shape = (N,) + out_shape  
  
        return out_shape  
    def forward(self, x):  
    # PyTorch uses forward for the forward pass  
        return self.conv(x)

class MaxPooling(nn.Module):  
    def __init__(self, ksize, strides, padding):  
         super(MaxPooling, self).__init__() 
         self.max_pool = nn.MaxPool2d(kernel_size=ksize, stride=strides, padding=padding)
    
    def set_input_shape(self, input_shape):
        self.input_shape = input_shape

    def get_output_shape(self):  
        # 假设input_shape是(N, C, H, W)  
        if len(self.input_shape) == 4:  
            N, C, H, W = self.input_shape 
        else:  
            C, H, W = self.input_shape  # 如果input_shape是(N, C, H, W)，则使用input_shape[1:]  
        # 计算输出形状（注意：这里我们假设输入是四维的，且是NCHW格式）  
        output_height = (H + 2 * self.max_pool.padding - self.max_pool.kernel_size) // self.max_pool.stride + 1  
        output_width = (W + 2 * self.max_pool.padding - self.max_pool.kernel_size) // self.max_pool.stride + 1  
        if len(self.input_shape) == 4:  
            return (N, C, output_height, output_width)
        else:  
            return (C, output_height, output_width)

    def forward(self, x):  
        # 直接应用池化层  
        return self.max_pool(x)  
    

class AvgPooling(nn.Module):  
    def __init__(self, ksize, strides, padding):  
        super(AvgPooling, self).__init__()  
        # PyTorch的nn.AvgPool2d直接接受kernel_size, stride, padding等参数  
        self.avg_pool = nn.AvgPool2d(kernel_size=ksize, stride=strides, padding=padding)  
    def forward(self, x):  
        # 直接应用平均池化层  
        return self.avg_pool(x)  
    def set_input_shape(self, input_shape):  
        self.input_shape = input_shape

    def get_output_shape(self):  
        # 假设input_shape是(N, C, H, W)  
        if len(self.input_shape) == 4:  
            N, C, H, W = self.input_shape  
        else:  
            C, H, W = self.input_shape  # 如果input_shape是(N, C, H, W)，则使用input_shape[1:]  
        # 计算输出形状  
        output_height = (H + 2 * self.avg_pool.padding - self.avg_pool.kernel_size) // self.avg_pool.stride + 1  
        output_width = (W + 2 * self.avg_pool.padding - self.avg_pool.kernel_size) // self.avg_pool.stride + 1  
        if len(self.input_shape) == 4:  
            return (N, C, output_height, output_width)
        else:
            return (C, output_height, output_width)
        
class ReLU(nn.Module):  
    """  
    Wrapper of ReLU activation  
    """  
  
    def __init__(self):  
        super(ReLU, self).__init__()  
  
    def forward(self, x):    
        return torch.relu(x)   
    def set_input_shape(self, shape):
        self.input_shape = shape
    def get_output_shape(self):  
        return self.input_shape

class Tanh(nn.Module):  
    """  
    Wrapper of ReLU activation  
    """  
  
    def __init__(self):  
        super(Tanh, self).__init__()  
  
    def forward(self, x):    
        return torch.tanh(x)   
    def set_input_shape(self, shape):
        self.input_shape = shape
    def get_output_shape(self):  
        return self.input_shape
    
class Sigmoid(nn.Module):  
    """  
    Wrapper of Sigmoid activation  
    """  
  
    def __init__(self):  
        super(Sigmoid, self).__init__()  
  
    def forward(self, x):   
        return torch.sigmoid(x)
    def set_input_shape(self, shape):
        self.input_shape = shape
    def get_output_shape(self):  
        return self.input_shape
    
class LeakyReLU(nn.Module):  
    """  
    Wrapper of Leaky ReLU activation  
    """  
    def __init__(self, negative_slope=0.01):  
        super(LeakyReLU, self).__init__()  
        self.negative_slope = negative_slope
  
    def forward(self, x):   
        return F.leaky_relu(x, negative_slope=self.negative_slope)  
    def set_input_shape(self, shape):
        self.input_shape = shape
    def get_output_shape(self):  
        return self.input_shape
    
class Softmax(nn.Module):  
    """  
    Wrapper of Softmax activation  
    """  
  
    def __init__(self, dim=-1):  
        super(Softmax, self).__init__()  
        self.dim = dim  # 指定softmax应用的维度，默认为最后一个维度  
    def set_input_shape(self, shape):
        self.input_shape = shape
    def forward(self, x):  
        # 使用torch.nn.functional.softmax来应用Softmax激活  
        # 明确指定维度以确保按预期工作  
        return torch.nn.functional.softmax(x, dim=self.dim)  

    def get_output_shape(self):  
        return self.input_shape
    
class Dropout(nn.Module):  
    """  
    Wrapper of dropout operation  
    """  
  
    def __init__(self, p=0.5):  
        super(Dropout, self).__init__()  
        self.dropout = nn.Dropout(p=p)  # p是丢弃概率，1-p是keep_prob  
    def set_input_shape(self, shape):
        self.input_shape = shape
    def forward(self, x):  
        return self.dropout(x)  
    
    def get_output_shape(self):  
        return self.input_shape
    
class Flatten(nn.Module):  
    """  
    Wrapper of flatten operation  
    """  
  
    def __init__(self):  
        super(Flatten, self).__init__()  
    def set_input_shape(self, shape):
        self.input_shape = shape
    def forward(self, x):  
        # PyTorch中的reshape或view在自动计算维度时非常灵活，这里使用-1来自动计算  
        return x.view(x.size(0), -1)  # x.size(0)是批量大小，保持不变，-1让PyTorch自动计算其他维度
    
    def get_output_shape(self):
        if len(self.input_shape) == 4:  
            N, C, H, W = self.input_shape 
            return (N, C * H * W)
        else:
            C, H, W = self.input_shape  
            return (C * H * W)
        
class BatchNorm(nn.Module):  
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):  
        super(BatchNorm, self).__init__()  
        self.bn = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats)  
    def set_input_shape(self, shape):
        self.input_shape = shape
    def forward(self, x):  
        return self.bn(x)
    
    def get_output_shape(self):
        return self.input_shape