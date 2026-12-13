import argparse
import logging
import os
import pickle

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.utils.data as utils
from torch import nn
from torch.nn import functional as F

from model.CITGAN import CITGAN
from model.Set_model import DNN_class, ResNet_Class
from tools.data_transformer import DataTransformer


def load_graph(args):
    G = nx.DiGraph()
    if args.dataset == 'law':
        G.add_node(0,label='Race')
        G.add_node(1,label='Sex')
        G.add_node(2,label='LSAT')
        G.add_node(3,label='UGPA')
        G.add_node(4,label='ZFYA')
        dag = [[0,2],[0,3],[0,4],[1,2],[1,3],[1,4]]
        u_seed = [args.u_dim, 0, args.u_dim, args.u_dim, args.u_dim]
        G.add_edges_from(dag)
        gen_order = [0,1,2,3,4]
    elif args.dataset == 'adult':
        G.add_node(0,label='age')
        G.add_node(1,label='workclass')
        G.add_node(2,label='education')
        G.add_node(3,label='marital-status')
        G.add_node(4,label='occupation')
        G.add_node(5,label='relationship')
        G.add_node(6,label='race')
        G.add_node(7,label='sex')
        G.add_node(8,label='hours-per-week')
        G.add_node(9,label='native-country')
        G.add_node(10,label='income')
        dag = [[0,1],[0,2],[0,3],[0,4],[0,5],[0,8],[0,10],
                   [1,10],
                   [2,1],[2,4],[2,5],[2,8],[2,10],
                   [3,1],[3,2],[3,4],[3,5],[3,8],[3,10],
                   [4,10],
                   [5,10],
                   [6,2],[6,3],[6,4],[6,8],[6,10],
                   [7,1],[7,2],[7,3],[7,4],[7,5],[7,8],[7,10],
                   [8,10],
                   [9,1],[9,2],[9,3],[9,5],[9,8],[9,10]
                   ]
        u_seed = [args.u_dim, args.u_dim, args.u_dim, args.u_dim, args.u_dim, args.u_dim, args.u_dim, 0,args.u_dim,args.u_dim,args.u_dim]
        G.add_edges_from(dag)
        gen_order = [0,6,7,9,3,2,4,8,1,5,10]
    elif args.dataset == 'credit':
        G.add_node(0,label='Age')
        G.add_node(1,label='Debt')
        G.add_node(2,label='Married')
        G.add_node(3,label='BankCustomer')
        G.add_node(4,label='EducationLevel')
        G.add_node(5,label='Ethnicity')
        G.add_node(6,label='YearsEmployed')
        G.add_node(7,label='PriorDefault')
        G.add_node(8,label='Employed')
        G.add_node(9,label='CreditScore')
        G.add_node(10,label='DriversLicense')
        G.add_node(11,label='Citizen')
        G.add_node(12,label='ZipCode')
        G.add_node(13,label='Income')
        G.add_node(14,label='ApprovalStatus')
        dag = [[0,6],
                   [1,13],
                   [2,14],
                   [4,2],[4,8],
                   [5,2],[5,14],
                   [6,9],
                   [7,8],[7,9],[7,14],
                   [8,1],[8,3],[8,11],[8,14],
                   [9,1],[9,14],
                   [10,8],
                   [11,2],
                   [12,2],
                   [13,2],[13,14]
        ]
        u_seed = [args.u_dim, args.u_dim, args.u_dim,args.u_dim,args.u_dim,0,args.u_dim,args.u_dim,args.u_dim,args.u_dim,
                  args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim]
        gen_order = [0,7,4,5,10,12,
                     6,8,
                     3,9,11,
                     1,
                     13,
                     2,
                     14]
        G.add_edges_from(dag)
    elif args.dataset == 'compas':
         G.add_node(0,label='sex')
         G.add_node(1,label='age')
         G.add_node(2,'race')
         G.add_node(3,'juv_fel_count')
         G.add_node(4,'juv_misd_count')
         G.add_node(5,'priors_count')
         G.add_node(6,'c_charge_degree')
         G.add_node(7,'two_year_recid')
         dag = [
            [0,3],[0,4],[0,5],[0,6],[0,7],
            [1,3],[1,4],[1,5],[1,6],[1,7],
            [2,3],[2,4],[2,5],[2,6],[2,7],
            [3,5],
            [4,5],
            [5,6],[5,7],
            [6,7]
         ]
         u_seed = [args.u_dim, args.u_dim,0,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim]
         G.add_edges_from(dag)
    elif args.dataset == 'nutrition':
        G.add_node(0,label='Age')
        G.add_node(1,label='Diastolic BP')
        G.add_node(2,label='Poverty index')
        G.add_node(3,label='Race')
        G.add_node(4,label='Red blood cells')
        G.add_node(5,label='Sedimentation rate')
        G.add_node(6,label='Serum Albumin')
        G.add_node(7,label='Serum Cholesterol')
        G.add_node(8,label='Serum Iron')
        G.add_node(9,label='Serum Magnesium')
        G.add_node(10,label='Serum Protein')
        G.add_node(11,label='Sex')
        G.add_node(12,label='Systolic BP')
        G.add_node(13,label='TIBC')
        G.add_node(14,label='TS')
        G.add_node(15,label='White blood cells')
        G.add_node(16,label='BMI')
        G.add_node(17,label='Pulse pressure')
        G.add_node(18,label='Y')
        dag = [
            [0,1],[0,2],[0,4],[0,5],[0,6],[0,7],[0,8],[0,9],[0,10],[0,12],[0,13],[0,14],[0,15],[0,16],[0,18],
            [1,17],[1,18],
            [2,1],[2,4],[2,5],[2,6],[2,7],[2,8],[2,9],[2,10],[2,12],[2,13],[2,14],[2,15],[2,16],[2,18],
            [3,1],[3,2],[3,4],[3,5],[3,6],[3,7],[3,8],[3,9],[3,10],[3,12],[3,13],[3,14],[3,15],[3,16],[3,18],
            [4,18],
            [5,18],
            [6,18],
            [7,18],
            [8,18],
            [9,18],
            [10,18],
            [11,1],[11,2],[11,4],[11,5],[11,6],[11,7],[11,8],[11,9],[11,10],[11,12],[11,13],[11,14],[11,15],[11,16],[11,18],
            [12,17],[12,18],
            [13,18],
            [14,18],
            [15,18],
            [16,18],
            [17,18]
        ]
        gen_order = [0, 3, 11,
                     2,
                     4,9,16,12,1,13,14,8,5,15,7,6,10,
                     17,
                     18
                     ]
        u_seed = [args.u_dim,args.u_dim, args.u_dim,0,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,
                  args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim, args.u_dim,args.u_dim,args.u_dim]
        G.add_edges_from(dag)
    elif args.dataset == 'bank':
        G.add_node(0,label='age')
        G.add_node(1,label='job')
        G.add_node(2,label='marital')
        G.add_node(3,label='education')
        G.add_node(4,label='default')
        G.add_node(5,label='balance')
        G.add_node(6,label='housing')
        G.add_node(7,label='loan')
        G.add_node(8,label='month')
        G.add_node(9,label='duration')
        G.add_node(10,label='campaign')
        G.add_node(11,label='pdays')
        G.add_node(12,label='previous')
        G.add_node(13,label='poutcome')
        G.add_node(14,label='y')
        dag = [
            [0,1],[0,2],[0,3],[0,5],[0,6],[0,8],[0,11],[0,14],
            [1,2],[1,6],
            [2,5],[2,6],[2,7],[2,12],
            [3,1],[3,2],[3,5],[3,6],[3,7],[3,8],[3,11],[3,14],
            [4,7],[4,11],
            [5,4],[5,7],[5,8],[5,9],[5,11],
            [6,5],[6,7],[6,8],[6,10],[6,11],[6,12],[6,13],[6,14],
            [7,8],[7,14],
            [8,10],[8,14],
            [9,14],
            [10,9],
            [11,12],
            [12,13],
            [13,9],[13,8],[13,10],[13,14]
        ]
        u_seed = [0, args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,
                  args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim, args.u_dim]
        G.add_edges_from(dag)
        gen_order = [
            0,
            3,1,2,
            6,5,4,7,
            11,12,13,
            8,10,9,
            14
        ]

    elif args.dataset == 'bail':
        G.add_node(0,label='WHITE')
        G.add_node(1,label='ALCHY')
        G.add_node(2,label='JUNKY')
        G.add_node(3,label='SUPER')
        G.add_node(4,label='MARRIED')
        G.add_node(5,label='FELON')
        G.add_node(6,label='WORKREL')
        G.add_node(7,label='PROPTY')
        G.add_node(8,label='PERSON')
        G.add_node(9,label='MALE')
        G.add_node(10,label='PRIORS')
        G.add_node(11,label='SCHOOL')
        G.add_node(12,label='RULE')
        G.add_node(13,label='AGE')
        G.add_node(14,label='TSERVD')
        G.add_node(15,label='RECID')
        dag = [
            [0,1],[0,2],[0,4],[0,8],[0,11],[0,14],[0,15],
            [1,5],[1,14],[1,15],
            [2,1],[2,4],[2,5],[2,13],
            [3,12],
            [4,5],[4,6],[4,14],[4,15],
            [5,3],[5,6],[5,14],
            [6,3],[6,12],[6,14],
            [7,5],[7,8],[7,12],
            [8,5],[8,14],
            [9,6],[9,10],[9,14],[9,15],
            [10,3],[10,7],[10,11],[10,13],[10,14],[10,15],
            [11,6],[11,14],
            [12,15],
            [13,1],[13,4],[13,6],[13,7],[13,8],[13,11],[13,12],[13,15],
            [14,12],[14,15]
        ]
        gen_order=[0,9,
                   2,10,13,
                   1,4,7,11,
                   8,5,6,
                   3,14,
                   12,15
                   ]
        G.add_edges_from(dag)
        u_seed = [0, args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,
                  args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim,args.u_dim, args.u_dim]
    return G, u_seed, dag, gen_order


# 每个数据集的敏感属性名、类别数和变换后的索引。原始列号由 get_path 返回。
SENSITIVE_FEATURES = {
    'adult': ('sex', 2, 7),
    'bail': ('WHITE', 2, 0),
    'bank': ('age', 9, 0),
    'credit': ('Ethnicity', 9, 7),
    'nutrition': ('Race', 3, 5),
}


def get_default_model(dataset):
    # 搜索和增强评估使用相同的默认分类器。
    if dataset == 'nutrition':
        return 'ResNet'
    return 'DNN'


def get_path(args, src_path):
    if args.dataset == "adult":
        result_path = os.path.join(src_path, "CITGAN_result/adult_result/")
        dataprep_path = os.path.join(src_path, "model_save/dataprep/adult.pkl")
        datatransformer_path = os.path.join(src_path, "model_save/datatransformer/adult.pkl")
        data_path = os.path.join(src_path,'dataset/raw/adult.data')
        transformer_data_path = os.path.join(src_path,'dataset/datatransformer/adult.npy')
        model_data_path = os.path.join(src_path,"CIRCUS_data/adult/")
        categorical_columns = [
                    'workclass',
                    'education',
                    'marital-status',
                    'occupation',
                    'relationship',
                    'race',
                    'sex',
                    'native-country',
                    'income'
        ]
        split_ratio = [0.60,0.20,0.20]
        general_columns = ['age']
        log_columns = []
        mixed_columns = {None: None}
        non_categorical_columns = []
        problem_type ={None:None}
        deci_columns = {'age':0, 'hours-per-week':0}
        drop_columns = ['fnlwgt', 'education-num', 'capital-gain','capital-loss']
        s_index = 7#sex的下标

    elif args.dataset == 'credit':
        split_ratio = [0.60,0.20,0.20]
        result_path = os.path.join(src_path, "CITGAN_result/credit_result/")
        dataprep_path = os.path.join(src_path, "model_save/dataprep/credit.pkl")
        datatransformer_path = os.path.join(src_path, "model_save/datatransformer/credit.pkl")
        data_path = os.path.join(src_path,'dataset/raw/credit_approval.data')
        transformer_data_path = os.path.join(src_path,'dataset/datatransformer/credit.npy')
        model_data_path = os.path.join(src_path,"CIRCUS_data/credit/")
        categorical_columns = [
                                'Married',
                               'BankCustomer',
                               'EducationLevel',
                               'Ethnicity',
                               'PriorDefault',
                               'Employed',
                               'DriversLicense',
                               'Citizen',
                               'ApprovalStatus'
                               ]
        general_columns = []
        log_columns = []
        mixed_columns = {'Debt':[0.0], 'YearsEmployed':[0.0], 'CreditScore':[0.0], 'Income':[0.0]}
        non_categorical_columns = []
        problem_type ={None:None}
        deci_columns = {'CreditScore':0, 'ZipCode':0, 'Income':0}
        drop_columns = ['Gender']
        s_index= 5#Ethnicity下标

    elif args.dataset == 'bail':
        split_ratio = [0.60,0.20,0.20]
        result_path = os.path.join(src_path, "CITGAN_result/bail_result/")
        dataprep_path = os.path.join(src_path, "model_save/dataprep/bail.pkl")
        datatransformer_path = os.path.join(src_path, "model_save/datatransformer/bail.pkl")
        data_path = os.path.join(src_path,'dataset/raw/bail.csv')
        transformer_data_path = os.path.join(src_path,'dataset/datatransformer/bail.npy')
        model_data_path = os.path.join(src_path,"CIRCUS_data/bail/")
        drop_columns = ['FILE','TIME','FOLLOW']
        categorical_columns = ['WHITE','ALCHY','JUNKY','SUPER','MARRIED','FELON','WORKREL','PROPTY','PERSON','MALE','RECID']
        #其中Priors，School，Rule，Age和Tservd是连续变量
        mixed_columns = {'PRIORS':[0.0],'RULE':[0.0]}
        deci_columns = {'PRIORS':0,'SCHOOL':0,'RULE':0}
        log_columns = []
        general_columns = []
        non_categorical_columns = []
        problem_type ={None:None}
        s_index = 0

    elif args.dataset == 'bank':
        split_ratio = [0.60,0.20,0.20]
        result_path = os.path.join(src_path, "CITGAN_result/bank_result/")
        dataprep_path = os.path.join(src_path, "model_save/dataprep/bank.pkl")
        datatransformer_path = os.path.join(src_path, "model_save/datatransformer/bank.pkl")
        data_path = os.path.join(src_path,'dataset/raw/bank')
        transformer_data_path = os.path.join(src_path,'dataset/datatransformer/bank.npy')
        model_data_path = os.path.join(src_path,"CIRCUS_data/bank/")
        categorical_columns = ['age', 'job', 'marital', 'education','default', 'housing', 'loan', 'month', 'pdays', 'previous', 'poutcome', 'y']
        log_columns = []
        mixed_columns = {'duration':[0.0]}
        non_categorical_columns = []
        problem_type ={None:None}
        general_columns = []
        deci_columns = {'balance':0, 'duration':0, 'campaign':0}
        drop_columns = ['day','contact']
        s_index = 0
    elif args.dataset == 'nutrition':
        result_path = os.path.join(src_path, "CITGAN_result/nutrition_result/")
        dataprep_path = os.path.join(src_path, "model_save/dataprep/nutrition.pkl")
        datatransformer_path = os.path.join(src_path, "model_save/datatransformer/nutrition.pkl")
        model_data_path = os.path.join(src_path,"CIRCUS_data/nutrition/")
        data_path = [os.path.join(src_path,'dataset/raw/NHANESI_subset_X.csv'),os.path.join(src_path,'dataset/raw/NHANESI_subset_y.csv')]
        transformer_data_path = os.path.join(src_path,'dataset/datatransformer/nutrition.npy')
        categorical_columns = ['Race','Sex','Y']
        log_columns = []
        mixed_columns = {None: None}
        non_categorical_columns = []
        problem_type ={None:None}
        split_ratio = [0.60,0.20,0.20]
        general_columns = ['Age','BMI']
        deci_columns = {'Age':0,'Diastolic BP':0,'Poverty index':0,'Sedimentation rate':0,'Serum Iron':0,'Systolic BP':0,'TIBC':0,'Pulse pressure':0}
        drop_columns = []
        s_index = 3

    elif args.dataset == 'synthetic':
        data_path = '/dataset/synthetic_data.pickle'

    return data_path, transformer_data_path, model_data_path, result_path, dataprep_path, datatransformer_path, categorical_columns, log_columns, mixed_columns, general_columns, non_categorical_columns,\
              deci_columns, drop_columns, problem_type, split_ratio, s_index


def validate_discrete_columns(data, categorical_columns):
        """Check whether ``discrete_columns`` exists in ``data``.
        验证给定的离散列是否存在于训练数据中
        Args:
            data (numpy.ndarray or pandas.DataFrame):
                Data. It must be a 2-dimensional numpy array or a pandas.DataFrame.
            discrete_columns (list-like):
                List of discrete columns to be used to generate the Conditional
                Vector. If ``data`` is a Numpy array, this list should
                contain the integer indices of the columns. Otherwise, if it is
                a ``pandas.DataFrame``, this list should contain the column names.
        """
        #如果data是pandas.DataFrame，则使用集合操作来找出discrete_columns中在data中不存在的列名。
        if isinstance(data, pd.DataFrame):
            invalid_columns = set(categorical_columns) - set(data.columns)
        #如果train_data是numpy.ndarray，则使用列表操作来找出discrete_columns中不存在在data中的列索引。
        elif isinstance(data, np.ndarray):
            invalid_columns = []
            for column in categorical_columns:
                if column < 0 or column >= data.shape[1]:
                    invalid_columns.append(column)
        else:
            raise TypeError('``train_data`` should be either pd.DataFrame or np.array.')

        if invalid_columns:
            raise ValueError(f'Invalid columns found: {invalid_columns}')


def setup_logger(logger_name, log_file, level=logging.INFO, filemode='a'):
    logger = logging.getLogger(logger_name)
    # 同一进程中切换实验时，先关闭上一次调用添加的日志输出。
    for handler in logger.handlers[:]:
        if getattr(handler, '_circus_handler', False):
            logger.removeHandler(handler)
            handler.close()

    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    formatter = logging.Formatter('%(message)s')
    logger.setLevel(level)
    for handler in (logging.FileHandler(log_file, mode=filemode), logging.StreamHandler()):
        handler._circus_handler = True
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def parse_bool(value):
    if value.lower() in ('true', '1'):
        return True
    if value.lower() in ('false', '0'):
        return False
    raise argparse.ArgumentTypeError('Expected True or False')


def set_CITGAN_logger(result_path, args):
    '''Set Logger'''

    # 检查 result_path 文件夹是否存在，如果不存在则递归创建
    if not os.path.exists(result_path):
        os.makedirs(result_path, exist_ok=True)
    train_dir =  result_path  + '/train_log.txt'
    valid_dir = result_path  + '/valid_log.txt'
    #设置日志记录器，如果args.retrain为false，则用追加模式写入日志，否则用覆盖模式写入日志
    if args.retrain == False:
        setup_logger('log1', train_dir, filemode='a')
    else:
        setup_logger('log1', train_dir)
    if args.retrain == False:
        setup_logger('log2', valid_dir, filemode='a')
    else:
        setup_logger('log2', valid_dir)
    #获取日志记录器对象
    logger_1 = logging.getLogger('log1')
    logger_2 = logging.getLogger('log2')
    #将args中的参数信息写到日志文件中
    logger_1.info(args)
    logger_2.info(args)
    logger_1.info('This code uses ' + args.device)
    logger_2.info('This code uses ' + args.device)
    return logger_1, logger_2


def set_baseline_log(result_path, args):
    log_dir = result_path + f'{args.testmodel_name}' +f'{args.cf_select}/' + f'{args.dataset}_' + f'{args.global_num}_' + f'{args.local_num}' + '.txt'
    setup_logger('log1', log_dir, filemode='w')
    logger = logging.getLogger('log1')
    return logger


def get_dim_indexc(columns_name, transformer):
    input_dim = dict.fromkeys(columns_name, 0)
    input_index = dict.fromkeys(columns_name, [])
    index = 0
    st = 0
    flag = 0
    for i in range(len(transformer.output_info)):
        if flag == 1:
            flag = 0
            continue
        else:
            item = transformer.output_info[i]
            if item[1]=='softmax':
                span = item[0]
                input_dim[columns_name[index]] = span
                input_index[columns_name[index]] = [i for i in range(st, st + span)]
            else:
                if item[2]=='no_g':
                    span = item[0] + transformer.output_info[i+1][0]
                    input_dim[columns_name[index]] = span
                    input_index[columns_name[index]] = [i for i in range(st, st + span)]
                    flag = 1
                else:
                    span = item[0]
                    input_dim[columns_name[index]] = span
                    input_index[columns_name[index]] = [i for i in range(st, st + span)]
        st += span
        index += 1
    return input_dim, input_index


def get_dim_index(input_dimc, input_indexc):
    input_dim = []
    input_index = []
    for key in input_dimc.keys():
        input_dim.append(input_dimc[key])
        input_index.append(input_indexc[key])
    return input_dim, input_index


def get_global_nums(train_num, global_nums=None):
    # 搜索和增强训练使用相同的档位。Credit 训练集只有 397 条，保留前四档。
    if global_nums is None:
        global_nums = [50, 100, 200, 300, 500, 800]
    nums = [num for num in global_nums if 0 < num <= train_num]
    if not nums:
        raise ValueError(f'训练集只有 {train_num} 条样本，请减小 global_num')
    return nums


def load_search_data(data_prep, transformer_data_path, model_data_path):
    # 两种表示必须按同一组行号、同一顺序取出训练样本。
    train_inds = np.load(os.path.join(model_data_path, 'train.npy'))
    transformer_data = np.load(transformer_data_path)
    if len(data_prep.df) != len(transformer_data):
        raise ValueError('原始数据与变换后数据的行数不一致')
    if train_inds.min() < 0 or train_inds.max() >= len(data_prep.df):
        raise ValueError('训练集索引超出数据范围')
    if len(np.unique(train_inds)) != len(train_inds):
        raise ValueError('训练集索引中存在重复行')
    train_data = data_prep.df.iloc[train_inds].astype(float)
    return train_data, transformer_data[train_inds]


def split_data(data, split_ratio, model_data_path, args):
    np.random.seed(seed=args.seed)
    train_index_path = model_data_path + 'train'
    valid_index_path = model_data_path + 'valid'
    test_index_path = model_data_path + 'test'
    exp_num = 1
    n = data.shape[0]
    train_ratio, valid_ratio = split_ratio[:2]
    train_inds, valid_inds, test_inds = [], [], []
    # 首次训练生成划分，后续训练和分类器沿用相同的样本索引。
    if args.data_split is None:
        paths = [train_index_path, valid_index_path, test_index_path]
        exists = [os.path.isfile(path + '.npy') for path in paths]
        if any(exists) and not all(exists):
            raise FileNotFoundError(f'{model_data_path} 的划分不完整，请检查 train、valid、test 文件')
        args.data_split = not any(exists) and args.train_CITGAN

    if args.data_split:
        os.makedirs(model_data_path, exist_ok=True)
        if split_ratio is not None:
            for i in range(exp_num):
                idx_all = np.arange(n)
                idx_train = np.random.choice(n, size=int(train_ratio * n), replace=False)
                idx_left = np.setdiff1d(idx_all, idx_train)
                idx_val = np.random.choice(idx_left, int(valid_ratio * n), replace=False)
                idx_test = np.setdiff1d(idx_left, idx_val)
                if exp_num == 1:
                        train_inds = idx_train.copy()
                        valid_inds = idx_val.copy()
                        test_inds = idx_test.copy()
                else:
                    train_inds.append(idx_train.copy())
                    valid_inds.append(idx_val.copy())
                    test_inds.append(idx_test.copy())
        np.save(train_index_path, train_inds)
        np.save(valid_index_path, valid_inds)
        np.save(test_index_path, test_inds)
        print(f"Train data num is : {len(train_inds)}, Valid data num is : {len(valid_inds)}, Test data num is : {len(test_inds)}")
        data = torch.Tensor(data)
        train_set = utils.TensorDataset(data[train_inds,:])
        train_loader = utils.DataLoader(train_set, batch_size=args.batch_sizes, shuffle=True)

        valid_set = utils.TensorDataset(data[valid_inds,:])
        valid_loader = utils.DataLoader(valid_set, batch_size=args.batch_sizes, shuffle=False)

        test_set = utils.TensorDataset(data[test_inds,:])
        test_loader = utils.DataLoader(test_set, batch_size=args.batch_sizes, shuffle=False)
    else:
        train_inds = np.load(train_index_path + '.npy')
        valid_inds = np.load(valid_index_path + '.npy')
        test_inds = np.load(test_index_path + '.npy')
        data = torch.Tensor(data)
        train_set = utils.TensorDataset(data[train_inds,:])
        train_loader = utils.DataLoader(train_set, batch_size=args.batch_sizes, shuffle=True)

        valid_set = utils.TensorDataset(data[valid_inds,:])
        valid_loader = utils.DataLoader(valid_set, batch_size=args.batch_sizes, shuffle=False)

        test_set = utils.TensorDataset(data[test_inds,:])
        test_loader = utils.DataLoader(test_set, batch_size=args.batch_sizes, shuffle=False)
    train_num = len(train_inds)
    valid_num = len(valid_inds)
    test_num = len(test_inds)
    return train_loader, valid_loader, test_loader, train_num, valid_num, test_num, train_inds, valid_inds, test_inds


def cf_generate(model:CITGAN, transformer:DataTransformer, x, transformer_x, u_num, s_values, s_index, s_transformers, device):
    s_num = len(s_values)
    x_cf_all = []
    u_all = []
    u_weight = []
    u_dis = []
    x_cf_agg = []
    i = 0
    s_transformers_ = torch.cat((s_transformers[:s_values, :], s_transformers[s_values+1:, :]), dim=0)
    while i < u_num:
        u_mu, u_logvar, u_sample = model.late(transformer_x)
        u_all.append(u_sample)
        u_sample = u_sample.repeat(s_num-1,1)
        _, cf_x = model.forward_u_s(u_sample, s_transformers_)
        cf_x = cf_x.detach().cpu().numpy()
        x_s_cf = transformer.inverse_transform(cf_x)
        x_cf_all.append(x_s_cf)#第一维度是u，第二维度是敏感属性值，第三维度是反事实样本
        i += 1
    x_cf_all = np.array(x_cf_all)
    u_logvar = u_logvar.mul(0.5).exp_()
    ##根据生成的u_sample距离u_mu有几个u_var来说明u的概率，然后对每个u对应的反事实样本加权计算反事实样本的值
    epsilon = 1e-8
    for i in range(u_num):
        diff = u_all[i]-u_mu
        mahalanobis_dist = torch.norm(diff / u_logvar)
        u_dis.append(1.0 / (mahalanobis_dist + epsilon))#每个u_sample对应的每个维度的概率不一样，这里已经用了距离倒数了
    u_dis = torch.stack(u_dis, dim=0)
    u_sum = torch.sum(u_dis, dim=0)#归一化为概率
    for i in range(u_num):
        u_weight.append(u_dis[i] / u_sum)
    u_weight = torch.stack(u_weight, dim=0).unsqueeze(1)
    x_cf_all = torch.tensor(x_cf_all)
    x_cf_agg = torch.zeros(x_cf_all.size(1), x_cf_all.size(2))
    for j in range(s_num - 1):
        slice_x_cf_all = x_cf_all[:, j, :].to(device)
        x_cf = torch.sum(u_weight * slice_x_cf_all, dim=0)
        # 将结果存储到 result 张量中
        x_cf_agg[j, :] = x_cf
    return x_cf_agg, x_cf_all, u_weight, u_all


#包含对原样本的
def cf_generate_all(model:CITGAN, transformer:DataTransformer, transformer_x, x, u_num, s_values, s_index, s_transformers, device):
    s_num = len(s_values)
    x_cf_all = []
    u_all = []
    u_weight = []
    u_dis = []
    x_cf_agg = []
    i = 0
    while i < u_num:
        u_mu, u_logvar, u_sample = model.late(transformer_x)
        u_all.append(u_sample)
        u_sample = u_sample.repeat(s_num, 1)
        _, cf_x = model.forward_u_s(u_sample, s_transformers)
        cf_x = cf_x.detach().cpu().numpy()
        x_s_cf = transformer.inverse_transform(cf_x)
        x_cf_all.append(x_s_cf)#第一维度是u，第二维度是敏感属性值，第三维度是反事实样本
        i += 1
    x_cf_all = np.array(x_cf_all)
    u_logvar = u_logvar.mul(0.5).exp_()
    ##根据生成的u_sample距离u_mu有几个u_var来说明u的概率，然后对每个u对应的反事实样本加权计算反事实样本的值
    epsilon = 1e-8
    for i in range(u_num):
        diff = u_all[i]-u_mu
        mahalanobis_dist = torch.norm(diff / u_logvar)
        u_dis.append(1.0 / (mahalanobis_dist + epsilon))#每个u_sample对应的每个维度的概率不一样，这里已经用了距离倒数了
    u_dis = torch.stack(u_dis, dim=0)
    u_sum = torch.sum(u_dis, dim=0)#归一化为概率
    for i in range(u_num):
        u_weight.append(u_dis[i] / u_sum)
    u_weight = torch.stack(u_weight, dim=0).unsqueeze(1)
    x_cf_all = torch.tensor(x_cf_all).to(device)
    x_cf_agg = torch.zeros(x_cf_all.size(1), x_cf_all.size(2))
    for j in range(s_num):
        slice_x_cf_all = x_cf_all[:, j, :].to(device)
        x_cf = torch.sum(u_weight * slice_x_cf_all, dim=0)
        # 将结果存储到 result 张量中
        x_cf_agg[j, :] = x_cf

    # Credit 训练集没有类别 6，类别编码不一定等于生成样本的行号。
    exclude_index = list(s_values).index(x[s_index].item())
    x_cf_f = x_cf_agg.clone()
    # x_f_agg 是 x_cf_agg 中的第 exclude_index 行
    x_f_agg = x_cf_agg[exclude_index, :]  # 获取指定行

    # 排除 x_cf_agg 中的该行，得到剩余的行
    x_cf_agg = torch.cat([x_cf_agg[:exclude_index, :], x_cf_agg[exclude_index+1:, :]], dim=0)  # 删除指定行

    # x_f_all 是 x_cf_all 中的第 exclude_index 列，注意这里是三维张量
    x_f_all = x_cf_all[:, exclude_index, :]  # 获取指定列，注意这是三维张量的操作

    # 排除 x_cf_all 中的该列，得到剩余的列
    x_cf_all = torch.cat([x_cf_all[:, :exclude_index, :], x_cf_all[:, exclude_index+1:, :]], dim=1)  # 删除指定列

    return x_f_agg, x_cf_agg, x_cf_f, x_f_all, x_cf_all, u_weight, u_all


def cf_generate_all_one_u(model:CITGAN, transformer:DataTransformer, transformer_x, x, s_values, s_index, s_transformers, device):
    s_num = len(s_values)
    u_mu, u_logvar, u_sample = model.late(transformer_x)
    u_sample = u_sample.repeat(s_num, 1)
    _, cf_x = model.forward_u_s(u_sample, s_transformers)
    cf_x = cf_x.detach().cpu().numpy()
    cf_x = transformer.inverse_transform(cf_x)
    x_cf_f = np.array(cf_x)

    # 获取要排除的索引
    exclude_index = int(x[s_index])  # 获取要排除的索引（行或列）


    # x_f_all 是 x_cf_all 中的第 exclude_index 列，注意这里是三维张量
    x_f = x_cf_f[exclude_index,:]  # 获取指定列，注意这是三维张量的操作

    # 排除 x_cf_all 中的该列，得到剩余的列
    x_cf = np.concatenate([x_cf_f[:exclude_index,:], x_cf_f[exclude_index+1:,:]], axis=0)
    return x_cf_f, x_f, x_cf


def set_disc_label(x_cf_agg, x, y_index, device, method=0):
    # 确保输入 x 是一个张量，并且在正确的设备上
    x = x.to(device)
    # 将 x_cf_agg 转换为张量，并确保它在正确的设备上
    x_cf_agg = torch.tensor(x_cf_agg, device=device)

    if method == 0:
        # 获取原始样本 x 中在 y_index 位置的标签值
        y_value = x[y_index]
        # 替换 x_cf_agg 中所有样本在 y_index 位置的标签
        x_cf_agg[:, y_index] = y_value

    elif method == 1:
        # 提取 x 和 x_cf_agg 中在 y_index 位置的标签
        x_y = x[y_index].unsqueeze(0)  # x 的标签
        x_cf_y = x_cf_agg[:, y_index]  # x_cf_agg 中所有样本的标签

        # 将 x 和 x_cf_agg 中所有标签合并，计算众数
        all_labels = torch.cat([x_y, x_cf_y])  # 合并标签

        # 使用 bincount 计算众数，首先将标签转换为整数
        labels_binned = torch.bincount(all_labels.int())  # 计算标签的频率
        mode_label = torch.argmax(labels_binned).item()  # 找到出现频率最高的标签（0 或 1）

        # 将 x 和 x_cf_agg 中的 y_index 位置的标签设置为众数
        x[y_index] = mode_label
        x_cf_agg[:, y_index] = mode_label

    return x_cf_agg, x


def load_testmodel(input_shape, args, path_testmodel_root):
    path_testmodel = os.path.join(path_testmodel_root, args.testmodel_name, f'{args.dataset}.pt')
    if args.testmodel_name == 'DNN':
        testmodel = DNN_class(input_shape, args.testmodel_type)
    elif args.testmodel_name == 'ResNet':
        testmodel = ResNet_Class(input_shape, args.testmodel_type)
    else:
        raise ValueError(f"Unsupported classifier: {args.testmodel_name}")
    testmodel.load_state_dict(torch.load(path_testmodel, map_location=args.device))
    testmodel.to(args.device)
    testmodel.eval()
    return testmodel


@torch.no_grad()
def save_CITGAN_data(citgan, data_prep, transformer_data, train_inds, valid_inds, test_inds, src_path, args):
    # 分批重构，保留每个划分的样本顺序和原来的文件名。
    save_dir = os.path.join(src_path, 'dataset', 'causal_model_data', args.dataset, 'CITGAN', 'f_data')
    os.makedirs(save_dir, exist_ok=True)
    citgan.eval()
    for k in range(5):
        suffix = '' if k == 0 else str(k)
        for name, indices in [('train', train_inds), ('valid', valid_inds), ('test', test_inds)]:
            rows = []
            for start in range(0, len(indices), args.batch_sizes):
                batch = indices[start:start + args.batch_sizes]
                x = torch.tensor(transformer_data[batch], dtype=torch.float32, device=args.device)
                _, _, _, _, rec_x = citgan(x)
                rows.append(citgan.transformer.inverse_transform(rec_x.cpu().numpy()))
            data = data_prep.inverse_prep_compar(np.vstack(rows))
            data.to_csv(os.path.join(save_dir, name + suffix + '.npy'), index=False)


def save_dataprep_datatransformer(dataprep_path, datatransformer_path, data_prep, datatransformer):
    os.makedirs(os.path.dirname(dataprep_path), exist_ok=True)
    os.makedirs(os.path.dirname(datatransformer_path), exist_ok=True)
    with open(dataprep_path, 'wb') as f:
        pickle.dump(data_prep, f)
    with open(datatransformer_path, 'wb') as f:
        pickle.dump(datatransformer, f)

def load_dataprep_datatransformer(dataprep_path, datatransformer_path):
    if dataprep_path is not None:
        with open(os.path.join(dataprep_path), 'rb') as f:
            data_prep = pickle.load(f)
    else:
        data_prep = None
    if datatransformer_path is not None:
        with open(os.path.join(datatransformer_path), 'rb') as f:
            datatransformer = pickle.load(f)
    else:
        datatransformer = None
    return data_prep, datatransformer


def load_CITGAN(path_citgan_root, data_dim, dim, index, s_index, u_seed, dag, gen_order, transformer, args):
    citgan = CITGAN(
                  args=args,
                  data_dim=data_dim,
                  dim=dim,
                  index=index,
                  s_index=s_index,
                  u_dim=u_seed,
                  dag_seed=dag,
                  gen_order=gen_order,
                  transformer=transformer,
                  num_channels=256,
                  gen_fno=2,
                  disc_fno=2,
                  bottom_width=args.bottom_width,
                  patch_size=args.patch_size,
                  embed_dim=args.embed_dim).to(device=args.device)
    citgan.late.eval()
    citgan.cgen.eval()
    citgan.disc.eval()
    citgan.eval()
    path_Cgen_model = path_citgan_root + f'{args.dataset}/' + 'Cgen' + '.pt'
    path_Disc_model = path_citgan_root + f'{args.dataset}/' + 'Disc' + '.pt'
    path_Late_model = path_citgan_root + f'{args.dataset}/' + 'Late' + '.pt'
    citgan.late.load_state_dict(torch.load(path_Late_model, map_location=args.device))
    citgan.cgen.load_state_dict(torch.load(path_Cgen_model, map_location=args.device))
    citgan.disc.load_state_dict(torch.load(path_Disc_model, map_location=args.device))
    return citgan


def get_input_shape(all_data, args):
    if args.dataset == "law":
        Y_index = all_data.shape[1] - 1
        input_shape = (None, all_data.shape[1] - 1)
    elif args.dataset == "adult":
        Y_index = all_data.shape[1] - 1
        input_shape = (None, all_data.shape[1] - 1)
    elif args.dataset == "credit":
        all_data['Age'] = all_data['Age'].astype(float)
        all_data['ZipCode'] = all_data['ZipCode'].astype(int)
        Y_index = all_data.shape[1] - 1
        input_shape = (None, all_data.shape[1] - 1)
    elif args.dataset == 'compas':
        Y_index = all_data.shape[1] - 1
        input_shape = (None, all_data.shape[1] - 1)
    elif args.dataset == "nutrition":
        Y_index = all_data.shape[1] - 1
        input_shape = (None, all_data.shape[1]-1)
    elif args.dataset == 'bank':
        Y_index = all_data.shape[1] - 1
        input_shape = (None, all_data.shape[1]-1)
    elif args.dataset == 'bail':
        Y_index = all_data.shape[1] - 1
        input_shape = (None, all_data.shape[1]-1)
    Y_counts = all_data.iloc[:,Y_index].value_counts()
    Y_prob = Y_counts / len(all_data)
    return Y_index, input_shape, Y_prob


def get_value_ground(train_data, transformer):
    # 干预范围只由训练集决定。类别列保留实际出现过的取值，连续列保留上下界。
    value_ground = []
    for i, info in enumerate(transformer.meta):
        column = train_data.iloc[:, i]
        if info['type'] == 'categorical':
            value_ground.append(sorted(column.unique()))
        else:
            value_ground.append([column.min(), column.max()])
    return value_ground


def wasserstein(x, y, device, p=0.5, lam=10, its=10, sq=False, backpropT=False, cuda=False, scal=0.01):
    """return W dist between x and y"""
    '''distance matrix M'''

    nx = x.shape[0]
    ny = y.shape[0]

    M = pdist(x, y)  # distance_matrix(x,y,p=2)

    '''estimate lambda and delta'''
    M_mean = torch.mean(M)
    M_drop = F.dropout(M, 0.5 / (nx * ny))
    delta = torch.max(M_drop).detach()
    eff_lam = (lam / M_mean).detach()

    '''compute new distance matrix'''
    Mt = M
    row = delta * torch.ones(M[0:1, :].shape).to(device)
    col = torch.cat([delta * torch.ones(M[:, 0:1].shape).to(device), torch.zeros((1, 1)).to(device)], 0)
    if cuda:
        row = row.to(device)
        col = col.to(device)
    Mt = torch.cat([M, row], 0)
    Mt = torch.cat([Mt, col], 1)

    '''compute marginal'''
    a = torch.cat([p * torch.ones((nx, 1)) / nx, (1 - p) * torch.ones((1, 1))], 0)
    b = torch.cat([(1 - p) * torch.ones((ny, 1)) / ny, p * torch.ones((1, 1))], 0)

    '''compute kernel'''
    Mlam = eff_lam * Mt
    temp_term = torch.ones(1) * 1e-6
    if cuda:
        temp_term = temp_term.to(device)
        a = a.to(device)
        b = b.to(device)
    K = torch.exp(-Mlam) + temp_term
    ainvK = K / a

    u = a

    for i in range(its):
        u = 1.0 / (ainvK.matmul(b / torch.t(torch.t(u).matmul(K))))
        if cuda:
            u = u.to(device)
    v = b / (torch.t(torch.t(u).matmul(K)))
    if cuda:
        v = v.to(device)

    upper_t = u * (torch.t(v) * K).detach()

    E = upper_t * Mt
    D = 2 * torch.sum(E)
    D /= scal

    if cuda:
        D = D.to(device)

    return D, Mlam


class MMD_loss(nn.Module):
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5):
        super(MMD_loss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None
        self.kernel_type = kernel_type

    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul**i)
                          for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp)
                      for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def linear_mmd(self, f_of_X, f_of_Y, p=0.003):
        loss = 0.0
        delta = (f_of_X.float().mean(0) - f_of_Y.float().mean(0))  / p
        loss = delta.dot(delta.T)
        return loss

    def forward(self, source, target):
        if self.kernel_type == 'linear':
            return self.linear_mmd(source, target)
        elif self.kernel_type == 'rbf':
            batch_size = int(source.size()[0])
            kernels = self.guassian_kernel(
                source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
            XX = torch.mean(kernels[:batch_size, :batch_size])
            YY = torch.mean(kernels[batch_size:, batch_size:])
            XY = torch.mean(kernels[:batch_size, batch_size:])
            YX = torch.mean(kernels[batch_size:, :batch_size])
            loss = torch.mean(XX + YY - XY - YX)
            return loss


def pdist(sample_1, sample_2, norm=2, eps=1e-5):
    """Compute the matrix of all squared pairwise distances.
    Arguments
    ---------
    sample_1 : torch.Tensor or Variable
        The first sample, should be of shape ``(n_1, d)``.
    sample_2 : torch.Tensor or Variable
        The second sample, should be of shape ``(n_2, d)``.
    norm : float
        The l_p norm to be used.
    Returns
    -------
    torch.Tensor or Variable
        Matrix of shape (n_1, n_2). The [i, j]-th entry is equal to
        ``|| sample_1[i, :] - sample_2[j, :] ||_p``."""
    n_1, n_2 = sample_1.size(0), sample_2.size(0)
    norm = float(norm)
    if norm == 2.:
        norms_1 = torch.sum(sample_1**2, dim=1, keepdim=True)
        norms_2 = torch.sum(sample_2**2, dim=1, keepdim=True)
        norms = (norms_1.expand(n_1, n_2) +
                 norms_2.transpose(0, 1).expand(n_1, n_2))
        distances_squared = norms - 2 * sample_1.mm(sample_2.t())
        return torch.sqrt(eps + torch.abs(distances_squared))
    else:
        dim = sample_1.size(1)
        expanded_1 = sample_1.unsqueeze(1).expand(n_1, n_2, dim)
        expanded_2 = sample_2.unsqueeze(0).expand(n_1, n_2, dim)
        differences = torch.abs(expanded_1 - expanded_2) ** norm
        inner = torch.sum(differences, dim=2, keepdim=False)
        return (eps + inner) ** (1. / norm)
