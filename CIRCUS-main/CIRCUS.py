"""按数据集和分类器进行全局搜索和局部搜索。"""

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
import networkx as nx
from model.HGR import *
from model.CITGAN import *
from tools.data_transformer import *
from tools.train import *
from tools.data_sampler import *
from torch_geometric.utils import dropout_adj, convert
from tools.disc_search import *
import random
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

parser = argparse.ArgumentParser(description='CIRCUS')
parser.add_argument('--u_dim', type=int, default=50, metavar='N',
                    help='dimension of Latent variables')#背景变量U的维度
parser.add_argument('--s_dim', type=int, help='敏感属性的类别数')
parser.add_argument('--s_index', type=int, help='敏感属性的原始列号，由数据集确定')
parser.add_argument('--s_name', type=str, help='敏感属性名')
parser.add_argument('--testmodel_type', type=str, default='class', metavar='N',help='task of testmodel')
parser.add_argument('--dataset', default='adult', choices=SENSITIVE_FEATURES)
parser.add_argument('--testmodel_name', '--model_name', choices=('DNN', 'ResNet'))
parser.add_argument('--Aggerate_flag', type=bool, default=True, help = 'check Aggerate_flag')
parser.add_argument('--retrain', type=bool, default=False, help='True/False')
parser.add_argument('--HGR_1', type=int, default=20, metavar='H', help='dim of first layer of HGR')
parser.add_argument('--HGR_2', type=int, default=20, metavar='H', help='dim of second layer of HGR')
parser.add_argument('--log_frequency', type=bool, default=True, help='log_frequency')
parser.add_argument('--verbose', type=bool, default=True, help='verbose')
parser.add_argument('--seed', type=int, default=1, help='seed')
parser.add_argument('--epsilon', type=int, default=0.001, help='epsilon')
parser.add_argument('--bottom_width', type=int, default=4, help='bottom_width')
parser.add_argument('--embed_dim', type=int, default=128, help='embed_dim')
parser.add_argument('--compress_dim', type=list,default=[256,256],help='compress_dim')
parser.add_argument('--patch_size', type=int, default=16, help='patch_size')
parser.add_argument('--disc_batch_size', type=int, default=100, help='patch_size')
parser.add_argument('--local_num', type=int, default=100, help='disc sample need to generate in local step')
parser.add_argument('--global_num', dest='global_nums', type=int, nargs='+', help='全局搜索的样本数量，可指定多档')
parser.add_argument('--global_do_size', type=int, default=3, help='global do size')
parser.add_argument('--u_num', type=int, default=1, metavar='N',help='number of counterfactual examples')
parser.add_argument('--do_size', type=float, default=1, metavar='N',help='do_size')
parser.add_argument('--max_iter', type=int, help='每个种子的最大全局搜索迭代次数')
parser.add_argument('--s_transformer_index', type=float, help='敏感属性变换后的索引')
parser.add_argument('--cf_select', type=int, default=1, help='cf select')


if __name__ == "__main__":
    args = parser.parse_args()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 没有手动指定的参数，沿用原来各入口的默认值。
    if args.testmodel_name is None:
        args.testmodel_name = get_default_model(args.dataset)
    s_name, s_dim, s_transformer_index = SENSITIVE_FEATURES[args.dataset]
    if args.s_name is None:
        args.s_name = s_name
    if args.s_dim is None:
        args.s_dim = s_dim
    if args.s_transformer_index is None:
        args.s_transformer_index = s_transformer_index

    if args.max_iter is None:
        if args.dataset in ('bail', 'credit') and args.testmodel_name == 'ResNet':
            args.max_iter = 20
        else:
            args.max_iter = 10

    src_path = os.path.dirname(os.path.realpath(__file__))
    path_citgan_root = os.path.join(src_path, 'model_save/CITGAN/')
    path_testmodel_root = os.path.join(src_path, 'model_save/fairness_model/') 
    date_save_root = os.path.join(src_path,'dataset/fairness_data/')
    args.data_save_path = date_save_root  + f'{args.dataset}/CIRCUS/train/' + f'{args.testmodel_name}' + f'{args.cf_select}/'
    # 加载数据集和转换器。
    print("*" * 20 + "load data" + "*" * 20)
    data_path, transformer_data_path, model_data_path, result_path, dataprep_path, datatransformer_path, categorical_columns, log_columns, mixed_columns, general_columns, non_categorical_columns,\
              deci_columns, drop_columns, problem_type, split_ratio, s_index = get_path(args, src_path)
    args.s_index = s_index
    print("load data_prep and data_transformer from",dataprep_path,"and ",datatransformer_path)
    data_prep, transformer = load_dataprep_datatransformer(dataprep_path, datatransformer_path)

    # 只用训练集进行全局搜索和局部搜索，避免验证集和测试集参与样本生成。
    train_data, transformer_data = load_search_data(data_prep, transformer_data_path, model_data_path)
    global_nums = get_global_nums(len(train_data), args.global_nums)
    args.s_value = sorted(train_data.iloc[:, s_index].unique())
    columns_name = train_data.columns
    data_dim = transformer.output_dim
    transformer_data = torch.tensor(transformer_data, dtype=torch.float32)
    print("训练集样本数", len(train_data), "全局搜索数量", global_nums)
    # 找到每个特征变换后对应的列。
    dimc, indexc = get_dim_indexc(columns_name, transformer)
    dim, index = get_dim_index(dimc, indexc)
    G, u_seed, dag, gen_order = load_graph(args)
    print("data index is ", index)


    # 加载生成模型和所选的基础分类器。
    citgan = load_CITGAN(path_citgan_root, data_dim, dim, index, s_index, u_seed, dag, gen_order, transformer, args).to(args.device)
    args.influence_index = citgan.cgen.influence_index
    print(args.influence_index)
    args.y_index, input_shape, _ = get_input_shape(train_data, args)
    testmodel = load_testmodel(input_shape, args, path_testmodel_root).to(args.device)
    data = torch.tensor(train_data.values, dtype=torch.float32)  
    args.att_num = data.shape[1]
    print("influence_index:",args.influence_index,"att_num:", args.att_num)
    value_ground = get_value_ground(train_data, transformer)
    print("value_ground:",value_ground)
    s_transformers = [torch.tensor(transformer.transform_value(s_index, s_value)).to(torch.float32) for s_value in args.s_value]
    s_transformers = torch.cat(s_transformers, dim=0).to(args.device)

    for global_num in global_nums:
        print("------------"+str(global_num)+"---------------")
        args.global_num = global_num
        disc_search = Disc_search(
            model=citgan,
            transformer=transformer,
            testmodel=testmodel,
            dataset=data,
            transformer_data=transformer_data,
            value_ground=value_ground,
            s_transformers=s_transformers,
            args=args
        )
        disc_search.disc_generate()

        x_save_path = args.data_save_path + 'x_' + str(args.global_num) + '_' + str(args.local_num) + '.npy'
        cf_save_path = args.data_save_path + 'cf_' + str(args.global_num) + '_' + str(args.local_num) + '.npy'
        x_data = torch.Tensor(np.load(x_save_path))
        cf_data = torch.Tensor(np.load(cf_save_path))

        print(x_data.size())
        print(cf_data.size())
