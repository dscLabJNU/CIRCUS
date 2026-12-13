import time
import argparse
import numpy as np
import pandas as pd
import csv
import torch
from tools.load_data import * 
from torch import nn, optim, autograd
import os
import sys
from tools.utils import *
from Get_datatransformer import load_CITGAN_data
import networkx as nx
from model.HGR import *
from model.CITGAN import *
from tools.data_transformer import *
from tools.train import *
from tools.data_sampler import *
from torch_geometric.utils import dropout_adj, convert
import random
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

parser = argparse.ArgumentParser(description='CITGAN')
parser.add_argument('--u_dim', type=int, default=50, metavar='N',
                    help='dimension of Latent variables')#背景变量U的维度
parser.add_argument('--s_dim', type=int, default=9, metavar='N',
                    help='dimension of sensitive variables')#敏感属性的维度
parser.add_argument('--s_index',type=int,default=5,metavar='N',help='index of sensitive variable')#敏感属性的下标
parser.add_argument('--s_name', type=str, default='Ethnicity', metavar='N',
                    help='sensitive variables name')#敏感属性的维度
parser.add_argument('--dataset', default='credit', help='Dataset name')  #数据集

parser.add_argument('--retrain', type=parse_bool, default=False, help='True/False')
parser.add_argument('--HGR_1', type=int, default=20, metavar='H', help='dim of first layer of HGR')
parser.add_argument('--HGR_2', type=int, default=20, metavar='H', help='dim of second layer of HGR')
parser.add_argument('--late_lr', type=float, default=1e-3, help='learning_rate of Late')
parser.add_argument('--disc_lr', type=float, default=1e-3, help='learning_rate of Late')
parser.add_argument('--late_decay', type=float, default=1e-5, help='decay_rate of Late')
parser.add_argument('--batch_sizes', type=int, default=128, help='batch_size of CITGAN')
parser.add_argument('--train_epochs', type=int, default=704, help='train_epochs of CITGAN')
parser.add_argument('--log_frequency', type=parse_bool, default=True, help='log_frequency')
parser.add_argument('--train_CITGAN', type=parse_bool, default=True, help='True 从头训练，False 加载已有模型')
parser.add_argument('--data_split', type=parse_bool, default=None, help='默认首次生成划分，以后复用已有划分')
parser.add_argument('--save_flag', type=parse_bool, default=True, help='保存模型和重构数据')
parser.add_argument('--verbose', type=parse_bool, default=True, help='verbose')
parser.add_argument('--seed', type=int, default=0, help='沿用原实验的 Credit 数据划分')
parser.add_argument('--epoch_startHGR', type=int, default=30, help='epoch_startHGR')
parser.add_argument('--epochs_hgr', type=int, default=20, help='epochs_hgr')
parser.add_argument('--betahgr', type=int, default=20, help='epochs_hgr')
parser.add_argument('--gamma', type=int, default=1, help='gamma')
parser.add_argument('--epsilon', type=float, default=0.001, help='epsilon')
parser.add_argument('--gen_fno', type=int, default=2, help='gen_fno')
parser.add_argument('--disc_fno', type=int, default=2, help='disc_fno')
parser.add_argument('--l2scale', type=float, default=1e-5, help='l2scale')
parser.add_argument('--bottom_width', type=int, default=4, help='bottom_width')#credit为2,adult为4
parser.add_argument('--embed_dim', type=int, default=128, help='embed_dim')#credit为32
parser.add_argument('--patch_size', type=int, default=16, help='patch_size')#adult为16
parser.add_argument('--s_transformer_index', type=int, default=7, help='s_transformer_index')

args = parser.parse_args()
args.device = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    src_path = os.path.dirname(os.path.realpath(__file__))
    path_root = os.path.join(src_path, 'model_save', 'CITGAN', args.dataset)
    if args.train_CITGAN and args.save_flag:
        os.makedirs(path_root, exist_ok=True)
    path_Mf_model = os.path.join(path_root, 'mF.pt')
    path_Mg_model = os.path.join(path_root, 'mG.pt')
    path_Cgen_final_model = os.path.join(path_root, 'Cgen.pt')
    path_Disc_final_model = os.path.join(path_root, 'Disc.pt')
    path_Late_final_model = os.path.join(path_root, 'Late.pt')

    # 首次运行从原始数据开始，已有预处理文件时直接读取。
    paths = get_path(args, src_path)
    model_data_path, result_path = paths[2:4]
    split_ratio, args.s_index = paths[-2:]
    data_prep, transformer, transformer_data = load_CITGAN_data(args, src_path)
    dimc, indexc = get_dim_indexc(data_prep.df.columns, transformer)
    dim, index = get_dim_index(dimc, indexc)

    train_loader, valid_loader, test_loader, train_num, valid_num, test_num, train_inds, valid_inds, test_inds = split_data(
        data=transformer_data, model_data_path=model_data_path, split_ratio=split_ratio, args=args)
    args.train_epochs_num = len(train_loader)
    args.valid_epochs_num = len(valid_loader)

    # 补齐训练批次和随机生成敏感属性时，只从训练集采样。
    data_sampler = DataSampler(transformer_data[train_inds], transformer.output_info)
    train_s = data_prep.df.iloc[train_inds, args.s_index]
    args.s_values = train_s.unique()
    args.s_dim = dim[args.s_index]
    s_probabilities = train_s.value_counts() / train_num

    G, u_seed, dag, gen_order = load_graph(args)
    logger_train, logger_valid = set_CITGAN_logger(result_path, args)

    # 建立因果模型和两个 HGR 网络。
    citgan = CITGAN(
                  args=args,
                  data_dim=transformer.output_dim,
                  dim=dim,
                  index=index,
                  s_index=args.s_index,
                  u_dim=u_seed,
                  dag_seed=dag,
                  gen_order=gen_order,
                  transformer=transformer,
                  bottom_width=args.bottom_width,
                  num_channels=256,
                  gen_fno=2,
                  disc_fno=2,
                  patch_size=args.patch_size,
                  embed_dim=args.embed_dim).to(device=args.device)
    Mf = Net_HGR(args.u_dim, args.HGR_1, args.HGR_2).to(args.device)
    Mg = Net2_HGR(args.s_dim, args.HGR_1, args.HGR_2).to(args.device)

    # 默认从头训练，train_CITGAN=False 时加载已有权重。
    train_CITGAN(citgan, Mf, Mg,
                 transformer, data_sampler, index,
                 path_Late_final_model, path_Disc_final_model, path_Cgen_final_model, path_Mf_model, path_Mg_model,
                 args, logger_train, logger_valid,
                 train_loader, valid_loader, s_probabilities)

    if args.save_flag:
        save_CITGAN_data(citgan, data_prep, transformer_data, train_inds, valid_inds, test_inds, src_path, args)


if __name__ == '__main__':
    main()
