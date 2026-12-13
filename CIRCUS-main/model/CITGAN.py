import numpy as np
import pandas as pd
import torch
from torch.nn import BatchNorm1d, Dropout, LeakyReLU, Linear, Module, ReLU, Sequential, functional
from torch.nn.functional import cross_entropy
from torch.optim import Adam
from tqdm import tqdm
import torch.nn as nn
from tools.data_transformer import *
from tools.fctgan_synthesizer import *
from torch.nn import functional as F

def dagseed_to_input(dag_seed, max_seed):
    input_index = [[] for i in range(max_seed)]
    output_index = [[] for i in range(max_seed)]
    for i in range(max_seed):
        for seed in dag_seed:
            if i == seed[1]:
                input_index[i].append(seed[0])
                output_index[seed[0]].append(seed[1])
    return input_index, output_index

def do_influence_index(max_seed, output_index, gen_order):
    # 初始化影响索引列表
    influence_index = [[] for _ in range(max_seed)]
    
    # 定义递归函数来查找所有后代
    def find_descendants(node, visited):
        if node >= max_seed:
            return []
        descendants = []
        for child in output_index[node]:
            if child not in visited:  # 防止循环
                visited.add(child)
                descendants.append(child)
                descendants.extend(find_descendants(child, visited))
        return descendants
    
    # 对每个节点计算其后代节点
    for i in range(max_seed):
        descendants = find_descendants(i, set())
        # 按照gen_order的顺序排序
        influence_index[i] = sorted(descendants, key=lambda x: gen_order.index(x))
    
    return influence_index



def slerp(val, low, high):
    low_norm = low/torch.norm(low, dim=1, keepdim=True)
    high_norm = high/torch.norm(high, dim=1, keepdim=True)
    omega = torch.acos((low_norm*high_norm).sum(1)).view(val.size(0), 1)
    so = torch.sin(omega)
    res = (torch.sin((1.0-val)*omega)/so)*low + (torch.sin(val*omega)/so) * high
    
    return res

def weights_init(m):
    classname = m.__class__.__name__
    
    if classname.find('Conv') != -1:
        init.normal_(m.weight.data, 0.0, 0.02)

    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0)

class Latent_Encoder(Module):
    """Encoder for the TVAE used for infer the latent variable 

    Args:
        data_dim (int):
            数据维度.
        compress_dims (tuple or list of ints):
            中间层维度列表
        embedding_dim (int):
            输出层维度.
    """

    def __init__(self, data_dim, u_dim, args):
        super(Latent_Encoder, self).__init__()
        self.data_dim = data_dim
        seq = []
        dim_input = data_dim
        #构造中间层
        for item in range(3):
            if item < 2:
                seq += [Linear(dim_input, 2 * dim_input),  nn.LeakyReLU()]
                dim_input = 2 * dim_input
            else:
                seq += [Linear(dim_input, dim_input // 2),  LayerNorm(dim_input // 2), nn.LeakyReLU()]
                dim_input = dim_input // 2
        #把中间层序列化
        self.seq = Sequential(*seq)
        self.device = args.device
        #构造输出层
        self.mu_u = Linear(dim_input, u_dim)
        self.logvar_u = Linear(dim_input, u_dim)
    def encoder(self,input_):
        u_intermediate = self.seq(input_)
        u_mu = self.mu_u(u_intermediate)
        u_logvar = self.logvar_u(u_intermediate)
        return u_mu, u_logvar
    
    # reparameterize 函数用于从给定的均值和对数方差中采样u。
    def reparameterize(self, mu, logvar):
        #计算u的标准差
        std = logvar.mul(0.5).exp_()
        #生成一个与std形状相同、来自标准正态分布的随机张量，也就是挑选出几个标准差 
        eps = torch.randn_like(std)
        #将随机噪声eps乘以标准差std，然后将结果加上均值mu
        return eps.mul(std).add_(mu)


    def forward(self, input_):
        """Encode the passed `input_`."
        前向传播,输出均值和标准差
        """
        u_mu, u_logvar = self.encoder(input_)
        u_sample = self.reparameterize(u_mu, u_logvar).to(self.device)
        return u_mu, u_logvar, u_sample
    

class Discriminator(Module):
    def __init__(self, dside, layers, fno: int):
        super(Discriminator, self).__init__()
        self.dside = dside
        self.fno = fno
        self.seq = Sequential(*layers)

    def forward(self, input):
        return (self.seq(input))

class Causal_Generator(Module):
    def __init__(self, data_dim, 
                 dim, 
                 index, 
                 s_index,
                 u_dim,
                 dag_seed,
                 gen_order, 
                 args,
                 fno,
                 datatransformer,
                 bottom_width, embed_dim):
        self.dim = dim#每个特征的维度个数
        self.index = index#每个特征的下标
        self.s_index = s_index
        self.u_dim = u_dim#每个特征的输入的u的维度
        self.gen_order = gen_order#生成器顺序
        self.noinput_index = []#不需要输入的节点下标,即敏感属性的下标
        self.data_dim = data_dim
        self.device = args.device
        super(Causal_Generator, self).__init__()
        self.bottom_width = bottom_width
        self.embed_dim = embed_dim
        self.fno = fno
        self.datatransformer = datatransformer
        #获取每个节点的输入节点下标
        self.input_index, self.output_index = dagseed_to_input(dag_seed, len(dim))
        #获取每个节点的后代节点
        self.influence_index = do_influence_index(len(dim),self.output_index,self.gen_order)
        #计算每个节点i的输入维度
        self.input_dim = []
        #获取每个节点的输入节点下标
        self.input_layer = []
        self.output_layer = []
        self.final_layer = []
        self.deconv_layer = []
        for index in self.input_index:  
            if len(index) == 0:
                self.input_dim.append(0)
            else:
                self.input_dim.append(sum(self.dim[i] for i in index))
        self.pos_embed_1 = nn.Parameter(torch.zeros(1, self.bottom_width**2, embed_dim))
        self.pos_embed_2 = nn.Parameter(torch.zeros(1, (self.bottom_width*2)**2, embed_dim//4))
        self.pos_embed_3 = nn.Parameter(torch.zeros(1, (self.bottom_width*4)**2, embed_dim//16))
        self.pos_embed_4 = nn.Parameter(torch.zeros(1, (self.bottom_width*4)**2, embed_dim//16))
        #初始化了多个位置嵌入
        self.pos_embed = [
            self.pos_embed_1,
            self.pos_embed_2,
            self.pos_embed_3,
            self.pos_embed_4
        ]

        #图1中的Fourier Network Block，
        #先归一化，然后做2D离散傅里叶变换，然后进行元素乘法，最后做2D反离散傅里叶变换,然后
        #然后进行一个归一化层，最后再经过一个MLP，再做正则化
        self.block_1 = BlockGenerator(side = self.bottom_width, dim = embed_dim)
        self.block_2 = BlockGenerator(side = self.bottom_width*2, dim = embed_dim//4)
        self.block_3 = BlockGenerator(side = self.bottom_width*4, dim = embed_dim//16)
        self.block_4 = BlockGenerator(side = self.bottom_width*4, dim = embed_dim//16)
        print(self.gen_order, self.input_dim)
        for i in self.gen_order:#按因果顺序建层
            if self.input_dim[i] == 0 and self.u_dim[i] == 0:
                self.noinput_index.append(i)
                print("the",i,"th node has no input and don't set network")
                continue
            else:
                self.input_layer.append(Sequential(Linear(self.input_dim[i] + self.u_dim[i], (self.bottom_width ** 2) * embed_dim
                                                          )))
                                                          
                self.final_layer.append(Sequential(LayerNorm(16 * self.bottom_width ** 2), nn.LeakyReLU(), Linear(16 * self.bottom_width ** 2, 4 * self.bottom_width ** 2), nn.LeakyReLU()
                                        ,Linear(4 * self.bottom_width ** 2, self.dim[i])))
        self.input_layer = nn.ModuleList(self.input_layer)
        self.deconv_layer = nn.Sequential(nn.Conv2d(self.embed_dim//16, 1 , (1,1)))#这里输出的维度是16 * self.bottom_width ** 2
        self.final_layer = nn.ModuleList(self.final_layer)
        #原数据只是经过了datatransformer的transformer，而生成的数据需要经过inverse_tranform后激活再经过datatransformer，所以每个节点的输出都要经过nverse_tranform后激活
    def forward(self, u, s):
        #现在还是用的统一的u      
        num_sample = s.size()[0]
        out = torch.zeros([num_sample, self.data_dim]).to(self.device)
        if len(s.size()) != len(u.size()):#如果s只是一个值的话，就是变成列表赋值
            s_clone = []
            for i in range(num_sample):
                s_clone.append(torch.Tensor(self.datatransformer.transform_value(self.s_index, s[i])).to(torch.float32))
            s_clone = torch.cat(s_clone, dim=0).to(self.device)
            out[:,self.index[self.s_index]] = s_clone.clone()
        else:
            for i in range(s.size()[0]):#如果s直接是一个列表，则直接列表赋值
                out[i,self.index[self.s_index]] = s[i].clone()
        layer_index = 0#被跳过的节点个数，因为这些节点不需要输入
        for i in self.gen_order:
            if i in self.noinput_index:
                pass
            else:
                out_clone = out.clone()
                x_input = torch.zeros_like(out_clone[:, :0])
                for index in self.input_index[i]:
                    x_input = torch.concat([x_input, out_clone[:,self.index[index]]],dim=1)
                x_input = torch.concat([x_input, u], axis=1)
                x = self.input_layer[layer_index](x_input)#和u合并输入,(self.bottom_width ** 2) * embed_dim维度
                x = x.view(-1, self.bottom_width ** 2, self.embed_dim) + self.pos_embed[0].to(self.device)#从一行转换成(self.bottom_width ** 2) * embed_dim的图像数据
                H, W = self.bottom_width, self.bottom_width
                #特征图经过block_1进行处理
                x = self.block_1(x)#做FNT处理不会改变维度，只是做傅里叶变换和逆傅里叶变换
                #在每个FNT后都做一个上采样，将特征图长宽都扩大一倍,H扩大4倍，W缩小4倍
                x, H, W = pixel_upsample(x, H, W)#H为4，W为4
                x = x + self.pos_embed[1].to(self.device)
                x = self.block_2(x)
                x, H, W = pixel_upsample(x, H, W)
                x = x + self.pos_embed[2].to(self.device)
                x = self.block_3(x)
                x = x + self.pos_embed[3].to(self.device)
                x = self.block_4(x)
                x = x.view(-1, self.bottom_width*4, self.bottom_width*4, self.embed_dim//16).permute(0,3,1,2)
                out_i = self.deconv_layer(x)
                out_i = out_i.view(out_i.size(0),-1)#
                out_i = self.final_layer[layer_index](out_i)
                out[:, self.index[i]] = out_i#输出i的值（训练的时候同时输入多个样本）
                layer_index += 1
                
        return out

    
    def do_interfer(self, u, x, do_index, do_value):
        out = torch.zeros_like(x).to(self.device)
        inv_indexs = []
        for i in self.gen_order:#如果i是敏感属性但不是要干预的下标，则放入inv_indexs
            if i in self.noinput_index and i != do_index:
                inv_indexs.append(i)
        layer_index = 0
        for i in self.gen_order:
            if i == do_index:#如果是干预节点
                out[:,self.index[i]] = do_value
                layer_index += 1
            elif i in inv_indexs:#如果是敏感属性节点但不是干预节点
                out[:,self.index[i]] = x[:,self.index[i]]
            else:
                if i not in self.influence_index[do_index]:#如果不在干预节点的后代节点
                    out[:,self.index[i]] = x[:,self.index[i]]
                    layer_index += 1
                else:#如果是干预节点的后代节点
                    out_clone = out.clone()
                    x_input = torch.zeros_like(out_clone[:, :0])
                    for index in self.input_index[i]:
                        x_input = torch.concat([x_input, out_clone[:,self.index[index]]],dim=1)
                    x_input = torch.concat([x_input, u], axis=1)
                    x_ = self.input_layer[layer_index](x_input)#和u合并输入,(self.bottom_width ** 2) * embed_dim维度
                    x_ = x_.view(-1, self.bottom_width ** 2, self.embed_dim) + self.pos_embed[0].to(self.device)#从一行转换成(self.bottom_width ** 2) * embed_dim的图像数据
                    H, W = self.bottom_width, self.bottom_width
                    #特征图经过block_1进行处理
                    x_ = self.block_1(x_)#做FNT处理不会改变维度，只是做傅里叶变换和逆傅里叶变换
                    #在每个FNT后都做一个上采样，将特征图长宽都扩大一倍,H扩大4倍，W缩小4倍
                    x_, H, W = pixel_upsample(x_, H, W)#H为4，W为4
                    x_ = x_ + self.pos_embed[1].to(self.device)
                    x_ = self.block_2(x_)
                    x_, H, W = pixel_upsample(x_, H, W)
                    x_ = x_ + self.pos_embed[2].to(self.device)
                    x_ = self.block_3(x_)
                    x_ = x_ + self.pos_embed[3].to(self.device)
                    x_ = self.block_4(x_)
                    x_ = x_.view(-1, self.bottom_width*4, self.bottom_width*4, self.embed_dim//16).permute(0,3,1,2)
                    out_i = self.deconv_layer(x_)
                    out_i = out_i.view(out_i.size(0),-1)#
                    out_i = self.final_layer[layer_index](out_i)
                    out[:, self.index[i]] = out_i#输出i的值（训练的时候同时输入多个样本）
                    layer_index += 1
        return out

class CITGAN(Module):
    def __init__(self,
                  args,
                  data_dim,
                  dim,
                  index,
                  s_index,
                  u_dim,
                  dag_seed,
                  gen_order,
                  transformer,
                  num_channels=256,
                  gen_fno=2,
                  disc_fno=2,
                  bottom_width=4,
                  patch_size=32,
                  embed_dim=256
                  ):
        super(CITGAN, self).__init__()
        self.transformer = transformer
        self.index = index
        self.s_index = s_index
        self.data_dim = data_dim
        self.num_channels = num_channels
        self.disc_fno = disc_fno
        self.gen_fno = gen_fno
        self.device = args.device
        self.late = Latent_Encoder(self.data_dim, args.u_dim, args).to(args.device)
        sides = [4, 8, 16, 24, 32, 64]
        col_size_d = self.data_dim
        for i in sides:
            if i * i >= col_size_d:
                self.dside = i
                # self.gside = i
                break
        layers_D = determine_layers_disc(self.dside, self.num_channels, fno=self.disc_fno, patch_size=patch_size) 
        self.disc = Discriminator(self.dside, layers_D, self.disc_fno).to(self.device)
        self.cgen = Causal_Generator(data_dim, 
                 dim, 
                 index, 
                 self.s_index,
                 u_dim,
                 dag_seed,
                 gen_order, 
                 args,
                 self.gen_fno,
                 self.transformer,
                 bottom_width=bottom_width,
                 embed_dim=embed_dim)
        self.s_transformer_index = args.s_transformer_index

    
    def apply_activate(self, data, s_transformer_index):
        data_t = []
        st = 0
        index = 0
        for item in self.transformer.output_info:
            if item[1] == 'tanh':
                ed = st + item[0]
                data_t.append(F.tanh(data[:, st:ed]))
                st = ed
            elif item[1] == 'softmax':
                ed = st + item[0]
                if index == s_transformer_index:
                    data_t.append(data[:, st:ed])
                else:
                    data_t.append(F.softmax(data[:, st:ed]))
                st = ed
            index += 1
        return torch.cat(data_t, dim=1)
    
    def do_apply_activate(self, data, influence_index):
        data_t = []
        st = 0
        index = 0
        for item in self.transformer.output_info:
            if item[1] == 'tanh':
                ed = st + item[0]
                if index in influence_index:
                    data_t.append(F.tanh(data[:, st:ed]))
                else:
                    data_t.append(data[:, st:ed])
                st = ed
                if item[2] == 'yes_g':
                    index += 1
            elif item[1] == 'softmax':
                ed = st + item[0]
                if index in influence_index:
                    data_t.append(F.softmax(data[:, st:ed]))
                else:
                    data_t.append(data[:, st:ed])
                st = ed
                index += 1
        return torch.cat(data_t, dim=1)

    def calc_gradient_penalty(self, real_data, fake_data, device='cpu', lambda_=10):
        """Compute the gradient penalty."""
        batchsize = real_data.shape[0]
        alpha = torch.rand(batchsize, 1, device=device)
        interpolates = slerp(alpha, real_data, fake_data)
        interpolates = interpolates.to(device)
        interpolates = transform(interpolates, self.dside, self.disc_fno)
        interpolates = torch.autograd.Variable(interpolates, requires_grad=True)
        disc_interpolates = self.disc(interpolates)

        gradients = torch.autograd.grad(
            outputs=disc_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones(disc_interpolates.size()).to(device),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        gradients_norm = gradients.norm(2, dim=1)
        gradient_penalty = ((gradients_norm - 1) ** 2).mean() * lambda_

        return gradient_penalty


    def forward(self, data):
        u_mu, u_logvar, u_sample = self.late(data)
        s = data[:,self.index[self.s_index]]
        x_con = self.cgen(u_sample, s)
        x_con_act = self.apply_activate(x_con,self.s_transformer_index)
        return u_mu, u_logvar, u_sample, x_con, x_con_act

    def forward_u_s(self,u,s):
        x_con = self.cgen(u,s)
        x_con_act = self.apply_activate(x_con,self.s_transformer_index)
        return x_con, x_con_act

    
    def generate_do_sample(self, u_sample, data, do_index, do_value):
        do_data = self.cgen.do_interfer(u_sample, data, do_index, do_value)
        do_data_act = self.do_apply_activate(do_data, self.cgen.influence_index[do_index])
        return do_data_act

    