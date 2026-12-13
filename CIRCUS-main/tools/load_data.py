"""Data loading."""

import json

import numpy as np
import pandas as pd
from sklearn import preprocessing


class DataPrep(object):
    def __init__(self, raw_df: pd.DataFrame, categorical: list, log:list, mixed:dict, general:list, non_categorical:list, deci:dict, s_name:str):
        self.categorical_columns = categorical
        self.log_columns = log#处理具有长尾分布的变量，允许压缩和减少尾数据和批量数据之间的距离，使VGM更容易编码所有值
        self.mixed_columns = mixed
        self.general_columns = general
        self.non_categorical_columns = non_categorical
        self.deci_columns = deci#保留多少小数
        self.column_types = dict()
        self.column_types["categorical"] = []
        self.column_types["mixed"] = {}
        self.column_types["general"] = []
        self.column_types["non_categorical"] = []
        self.lower_bounds = {}
        self.label_encoder_list = []
        self.df = raw_df.replace('?', np.nan)
        total_empty_count = self.df.isna().sum().sum()
        rows_with_empty = self.df.apply(lambda row: row.isna().any(), axis=1)
        empty_rows_count = rows_with_empty.sum()
        print(f"Total 'empty' values in the DataFrame: {total_empty_count}")
        print(f"Number of rows with 'empty' values: {empty_rows_count}")
        self.df.dropna(axis=0, how='any', inplace=True)
        self.nan_rows = []
        if self.log_columns:#对于需要取对数的列，首先找到非缺失值的最小值，然后根据最小值的正负情况，使用适当的对数变换（添加小的正数eps以避免对数中的零或负数）。
            for log_column in self.log_columns:
                valid_indices = []
                for idx,val in enumerate(self.df[log_column].values):
                    if val!=-9999999:
                        valid_indices.append(idx)
                eps = 1
                lower = np.min(self.df[log_column].iloc[valid_indices].values)
                self.lower_bounds[log_column] = lower
                if lower>0:
                    self.df[log_column] = self.df[log_column].apply(lambda x: np.log(x) if x!=-9999999 else -9999999)
                elif lower == 0:
                    self.df[log_column] = self.df[log_column].apply(lambda x: np.log(x+eps) if x!=-9999999 else -9999999)
                else:
                    self.df[log_column] = self.df[log_column].apply(lambda x: np.log(x-lower+eps) if x!=-9999999 else -9999999)
        for column_index, column in enumerate(self.df.columns):
            print(column, s_name)
            if column in self.categorical_columns:#如果是分类列，则将分类别数据的值转换为一个整数（0-n）
                label_encoder = preprocessing.LabelEncoder()
                self.df[column] = self.df[column].astype(str)
                label_encoder.fit(self.df[column])
                current_label_encoder = dict()
                current_label_encoder['column'] = column
                current_label_encoder['label_encoder'] = label_encoder
                transformed_column = label_encoder.transform(self.df[column])
                self.df[column] = transformed_column
                self.label_encoder_list.append(current_label_encoder)
                self.column_types["categorical"].append(column_index)

                if column in self.general_columns:#存储列索引，而不是列名
                    self.column_types["general"].append(column_index)

                if column in self.non_categorical_columns:
                    self.column_types["non_categorical"].append(column_index)
                if column == s_name:
                    self.s_values = self.df[column].unique()
                    self.s_counts = self.df[column].value_counts()

            elif column in self.mixed_columns:
                self.column_types["mixed"][column_index] = self.mixed_columns[column]

            elif column in self.general_columns:
                self.column_types["general"].append(column_index)
        super().__init__()

    def inverse_prep(self, data, eps=1):
        #将数据集还原为原始形式。
        df_sample = pd.DataFrame(data,columns=self.df.columns)

        for i in range(len(self.label_encoder_list)):
            le = self.label_encoder_list[i]["label_encoder"]
            df_sample[self.label_encoder_list[i]["column"]] = df_sample[self.label_encoder_list[i]["column"]].astype(int)
            df_sample[self.label_encoder_list[i]["column"]] = le.inverse_transform(df_sample[self.label_encoder_list[i]["column"]])

        if self.log_columns:
            for i in df_sample:
                if i in self.log_columns:
                    lower_bound = self.lower_bounds[i]
                    if lower_bound>0:
                        df_sample[i].apply(lambda x: np.exp(x))
                    elif lower_bound==0:
                        df_sample[i] = df_sample[i].apply(lambda x: np.ceil(np.exp(x)-eps) if (np.exp(x)-eps) < 0 else (np.exp(x)-eps))
                    else:
                        df_sample[i] = df_sample[i].apply(lambda x: np.exp(x)-eps+lower_bound)

        if self.deci_columns:
            for column in self.deci_columns.keys():
                df_sample[column]= (np.round(df_sample[column].values, self.deci_columns[column]))
                if self.deci_columns[column] == 0:
                    df_sample[column] = df_sample[column].astype(int)
                else:
                    df_sample[column] = df_sample[column].astype(float)

        return df_sample

    def inverse_prep_compar(self, data, eps=1):
        """还原数值列的量纲和精度，保留类别编码。"""
        df_sample = pd.DataFrame(data,columns=self.df.columns)

        if self.log_columns:
            for i in df_sample:
                if i in self.log_columns:
                    lower_bound = self.lower_bounds[i]
                    if lower_bound>0:
                        df_sample[i].apply(lambda x: np.exp(x))
                    elif lower_bound==0:
                        df_sample[i] = df_sample[i].apply(lambda x: np.ceil(np.exp(x)-eps) if (np.exp(x)-eps) < 0 else (np.exp(x)-eps))
                    else:
                        df_sample[i] = df_sample[i].apply(lambda x: np.exp(x)-eps+lower_bound)

        if self.deci_columns:
            for column in self.deci_columns.keys():
                df_sample[column]= (np.round(df_sample[column].values, self.deci_columns[column]))
                if self.deci_columns[column] == 0:
                    df_sample[column] = df_sample[column].astype(int)
                else:
                    df_sample[column] = df_sample[column].astype(float)

        return df_sample


def read_csv(csv_filename, meta_filename=None, header=True, drop_cloumns = None, args = None):
    """Read a csv file."""
    if args.dataset == 'nutrition':
        data = pd.read_csv(csv_filename[0])
        y = pd.read_csv(csv_filename[1])
    else:
        data = pd.read_csv(csv_filename)
    if meta_filename:
        with open(meta_filename) as meta_file:
            json.load(meta_file)
    if args.dataset == 'law':
        data.drop(data.columns[0], axis=1, inplace=True)
        data.drop(drop_cloumns, axis=1, inplace = True)
        return data
    elif args.dataset == 'credit':
        data.drop(drop_cloumns, axis=1, inplace = True)
        return data
    elif args.dataset == 'adult':
        data.drop(drop_cloumns, axis=1, inplace = True)
        return data
    elif args.dataset == 'bail':
        data.drop(drop_cloumns, axis=1, inplace = True)
        data['AGE'] = data['AGE'] / 12
        data['TSERVD'] = data['TSERVD'] / 12
        data = data[data['PRIORS'] != -9]
        return data
    elif args.dataset == 'bank':
        data.drop(drop_cloumns, axis=1, inplace = True)
        return data
    elif args.dataset == 'nutrition':
        data.drop(data.columns[0], axis=1, inplace=True)
        data.drop(drop_cloumns, axis=1, inplace = True)
        y.drop(y.columns[0], axis=1, inplace=True)
        data['Y'] = np.where(np.abs(y) > 15, 1, 0)
        return data
