import argparse
import os

import numpy as np

from tools.data_transformer import DataTransformer
from tools.load_data import DataPrep, read_csv
from tools.utils import (SENSITIVE_FEATURES, get_path, load_dataprep_datatransformer,
                         save_dataprep_datatransformer, validate_discrete_columns)


def prepare_data(args, src_path):
    # 读取原始数据，生成训练和搜索共用的预处理文件。
    data_path, transformer_data_path, model_data_path, result_path, dataprep_path, datatransformer_path, categorical_columns, log_columns, mixed_columns, general_columns, non_categorical_columns,\
              deci_columns, drop_columns, problem_type, split_ratio, s_index = get_path(args, src_path)
    data = read_csv(csv_filename=data_path, drop_cloumns=drop_columns, args=args)
    validate_discrete_columns(data, categorical_columns)
    data_prep = DataPrep(data, categorical_columns, log_columns, mixed_columns, general_columns,
                         non_categorical_columns, deci_columns, args.s_name)
    all_data = data_prep.df.astype(float)
    transformer = DataTransformer(train_data=all_data,
                                  categorical_list=data_prep.column_types["categorical"],
                                  mixed_dict=data_prep.column_types["mixed"],
                                  general_list=data_prep.column_types["general"],
                                  non_categorical_list=data_prep.column_types["non_categorical"])
    transformer.fit()
    transformer_data = transformer.transform(all_data.values)
    os.makedirs(os.path.dirname(transformer_data_path), exist_ok=True)
    np.save(transformer_data_path, transformer_data)
    save_dataprep_datatransformer(dataprep_path, datatransformer_path, data_prep, transformer)
    print("Saved transformed data:", transformer_data_path)
    return data_prep, transformer, transformer_data


def load_CITGAN_data(args, src_path):
    _, transformer_data_path, _, _, dataprep_path, datatransformer_path = get_path(args, src_path)[:6]
    files = [transformer_data_path, dataprep_path, datatransformer_path]
    if args.train_CITGAN and not all(os.path.isfile(path) for path in files):
        return prepare_data(args, src_path)

    data_prep, transformer = load_dataprep_datatransformer(dataprep_path, datatransformer_path)
    return data_prep, transformer, np.load(transformer_data_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='CIRCUS')
    parser.add_argument('--dataset', default='bank', choices=SENSITIVE_FEATURES)
    parser.add_argument('--s_name', type=str, help='sensitive variable name')
    args = parser.parse_args()
    if args.s_name is None:
        args.s_name = SENSITIVE_FEATURES[args.dataset][0]
    prepare_data(args, os.path.dirname(os.path.realpath(__file__)))
