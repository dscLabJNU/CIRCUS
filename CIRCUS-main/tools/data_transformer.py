import numpy as np
import pandas as pd
import torch
from sklearn.mixture import BayesianGaussianMixture
import warnings
warnings.filterwarnings('ignore')
class DataTransformer():
    
    def __init__(self, train_data=pd.DataFrame, categorical_list=[], mixed_dict={}, general_list=[], non_categorical_list=[], n_clusters=10, eps=0.005):
        self.meta = None
        self.n_clusters = n_clusters
        self.eps = eps
        self.train_data = train_data
        self.categorical_columns= categorical_list
        self.mixed_columns= mixed_dict
        self.general_columns = general_list
        self.non_categorical_columns= non_categorical_list
        
    def get_metadata(self):
        meta = []
        #如果是分类列，又在非分类列的话，就是混合列；
        for index in range(self.train_data.shape[1]):
            column = self.train_data.iloc[:,index]
            if index in self.categorical_columns:
                if index in self.non_categorical_columns:
                    meta.append({
                      "name": index,
                      "type": "continuous",
                      "min": column.min(),
                      "max": column.max(),
                    })
                else:#如果是分类列的话，获取该列中唯一值的列表，并且计算类别数size，还有映射值列表mapper
                    mapper = column.value_counts().index.tolist()
                    meta.append({
                        "name": index,
                        "type": "categorical",
                        "size": len(mapper),
                        "i2s": mapper
                    })

            elif index in self.mixed_columns.keys():#如果是混合列，记录该列的最小值min和最大值max，而且记录输入的一个值
                meta.append({
                    "name": index,
                    "type": "mixed",
                    "min": column.min(),
                    "max": column.max(),
                    "modal": self.mixed_columns[index]
                })
            else:#如果是连续列，记录该列的最小值min和最大值max
                meta.append({
                    "name": index,
                    "type": "continuous",
                    "min": column.min(),
                    "max": column.max(),
                })            

        return meta

    def fit(self):
        data = self.train_data.values
        self.meta = self.get_metadata()
        model = []
        self.ordering = []
        self.output_info = []
        self.output_dim = 0
        self.components = []
        self.filter_arr = []
        self.total_categories = 0
        print("meta:", self.meta)
        for id_, info in enumerate(self.meta):
            ##对于连续列，则使用BayesianGaussianMixture（贝叶斯高斯混合模型）进行拟合
            #如果该列不是通用列（general_columns），则使用模型拟合数据，并基于模型的预测结果和权重(大于eps则说明可以属于该高斯分布)选择重要的组件（clusters）。
            #如果列是通用列，则不做处理，只添加tanh激活函数的输出信息。
            if info['type'] == "continuous":
                '''
                no_g and yes_g mean if it is general transform
                '''
                #10000次会收敛
                if id_ not in self.general_columns:#如果类别不是很多的话
                  gm = BayesianGaussianMixture(
                      n_components = self.n_clusters, 
                      weight_concentration_prior_type='dirichlet_process',
                     init_params='random',tol=1e-3,
                      max_iter=100,n_init=1, random_state=40)
                  gm.fit(data[:, id_].reshape([-1, 1]))
                  mode_freq = (pd.Series(gm.predict(data[:, id_].reshape([-1, 1]))).value_counts().keys())
                  model.append(gm)
                  old_comp = gm.weights_ > self.eps
                  comp = []
                  for i in range(self.n_clusters):
                      if (i in (mode_freq)) & old_comp[i]:
                          comp.append(True)
                      else:
                          comp.append(False)
                  self.components.append(comp) 
                  self.output_info += [(1, 'tanh','no_g'), (np.sum(comp), 'softmax')]
                  self.output_dim += 1 + np.sum(comp)
                else:#general列的话，只要加上一个tanh激活函数就好了
                  model.append(None)
                  self.components.append(None)
                  self.output_info += [(1, 'tanh','yes_g')]
                  self.output_dim += 1
            #如果数据列的类型是mixed（混合型），则使用两个BayesianGaussianMixture模型。
            #第一个模型用于所有数据，第二个模型仅用于那些不在指定数据（modal）中的数据点，根据第二个模型的预测结果和权重选择重要的组件，并构建输出信息。
            elif info['type'] == "mixed":
                #定义两个高斯模型gm1和gm2，用于处理混合类型数据
                gm1 = BayesianGaussianMixture(
                    n_components = self.n_clusters, 
                    weight_concentration_prior_type='dirichlet_process',
                    max_iter=1500,init_params='kmeans',tol=1e-3,
                    n_init=2,random_state=0)
                gm2 = BayesianGaussianMixture(
                    n_components = self.n_clusters,
                    weight_concentration_prior_type='dirichlet_process',
                    max_iter=1500,init_params='kmeans',tol=1e-3,
                    n_init=2,random_state=0)
                #gm1用来拟合列数据
                gm1.fit(data[:, id_].reshape([-1, 1]))
                #遍历id_列中的每个元素，检查该元素是否是填写的mixed值，如果不在就填写True
                filter_arr = []
                for element in data[:, id_]:
                    if element not in info['modal']:
                        filter_arr.append(True)
                    else:
                        filter_arr.append(False)
                #filter_arr是一个与data[:，id_]长度相同的布尔数组，标记出哪些数据点满足条件
                gm2.fit(data[:, id_][filter_arr].reshape([-1, 1]))
                #gm2仅拟合那些filter_arr为 True 的数据
                #使用gm2对符合条件的数据进行预测，得到每个数据点的聚类标签，并且统计每个标签的出现频率，并获取最常见的标签，存入mode_freq
                mode_freq = (pd.Series(gm2.predict(data[:, id_][filter_arr].reshape([-1, 1]))).value_counts().keys())
                self.filter_arr.append(filter_arr)
                model.append((gm1,gm2))
               #记录有效聚类
                old_comp = gm2.weights_ > self.eps
                  
                comp = []
                  
                for i in range(self.n_clusters):
                    if (i in (mode_freq)) & old_comp[i]:
                        comp.append(True)
                    else:
                        comp.append(False)

                self.components.append(comp)

                self.output_info += [(1, 'tanh',"no_g"), (np.sum(comp) + len(info['modal']), 'softmax')]
                self.output_dim += 1 + np.sum(comp) + len(info['modal'])
            #对于非连续型和非混合型的数据列，假设它们是分类数据。直接为这些列添加softmax输出，输出大小等于类别数。
            else:
                model.append(None)
                self.components.append(None)
                self.output_info += [(info['size'], 'softmax')]
                self.output_dim += info['size']
                self.total_categories += info['size']


        self.model = model

    def transform(self, data, ispositive = False, positive_list = None):
        values = []
        mixed_counter = 0
        for id_, info in enumerate(self.meta):
            current = data[:, id_]
            if info['type'] == "continuous":#对于连续特征，首先根据是否是一般列或者是否在非分类列中，采取不同策略
                if id_ not in self.general_columns: 
                  current = current.reshape([-1, 1])
                  #对应的GMM模型的均值（means）和标准差（stds）
                  means = self.model[id_].means_.reshape((1, self.n_clusters))
                  stds = np.sqrt(self.model[id_].covariances_).reshape((1, self.n_clusters))
                  features = np.empty(shape=(len(current),self.n_clusters))
                  #首先对连续数据进行标准化处理
                  if ispositive == True:
                      if id_ in positive_list:
                          features = np.abs(current - means) / (4 * stds)
                  else:
                      features = (current - means) / (4 * stds)
                  #计算当前数据点属于各个聚类中心的概率。
                  probs = self.model[id_].predict_proba(current.reshape([-1, 1]))
                  #筛选有效聚类，也就是g1模型中类权重大于阈值的
                  n_opts = sum(self.components[id_])
                  #只取值在有效聚类中的表示
                  features = features[:, self.components[id_]]
                  #只取值属于有效聚类的概率
                  probs = probs[:, self.components[id_]]
                  #对于值在有效聚类的隶属度重新进行概率归一化（因为之前记录的是所有聚类的）
                  #然后根据概率挑选出最优的隶属簇
                  opt_sel = np.zeros(len(data), dtype='int')
                  for i in range(len(data)):
                      pp = probs[i] + 1e-6
                      pp = pp / sum(pp)
                      opt_sel[i] = np.random.choice(np.arange(n_opts), p=pp)
                  #提取每个值对应的其最优隶属簇的特征表示，并且限制在-0.99到0.99之间
                  idx = np.arange((len(features)))
                  features = features[idx, opt_sel].reshape([-1, 1])
                  features = np.clip(features, -.99, .99)
                  #然后对所属聚类的one-hot编码修改为1，000100（代表所属高斯类） 
                  probs_onehot = np.zeros_like(probs)
                  probs_onehot[np.arange(len(probs)), opt_sel] = 1

                  re_ordered_phot = np.zeros_like(probs_onehot)
                  
                  col_sums = probs_onehot.sum(axis=0)
                  

                  n = probs_onehot.shape[1]
                  largest_indices = np.argsort(-1*col_sums)[:n]
                  self.ordering.append(largest_indices)
                  for id,val in enumerate(largest_indices):
                      re_ordered_phot[:,id] = probs_onehot[:,val]
                
                  
                  values += [features, re_ordered_phot]
                  
                else:
                  
                  self.ordering.append(None)
                  
                  if id_ in self.non_categorical_columns:
                    info['min'] = -1e-3
                    info['max'] = info['max'] + 1e-3
                #一般变换，为了降低算法复杂度，使得编码使用tanh激活函数直接兼容生成器的输出范围（当分类变量包含太多的类别）
                  current = (current - (info['min'])) / (info['max'] - info['min'])
                  current = current * 2 - 1 
                  current = current.reshape([-1, 1])
                  values.append(current)

            elif info['type'] == "mixed":
                #获取第高斯混合模型gm1的均值和标准差
                means_0 = self.model[id_][0].means_.reshape([-1])
                stds_0 = np.sqrt(self.model[id_][0].covariances_).reshape([-1])

                zero_std_list = []
                means_needed = []
                stds_needed = []
                #遍历每个mixed关注的值，计算这个值与gm1中每个聚类均值的距离，并且找到与mixed值距离最小的类。
                for mode in info['modal']:
                    if mode!=-9999999:
                        dist = []
                        for idx,val in enumerate(list(means_0.flatten())):
                            dist.append(abs(mode-val))
                        index_min = np.argmin(np.array(dist))
                        zero_std_list.append(index_min)
                    else: continue
                #存储每一个mixed值对应的聚类簇的均值和标准差
                for idx in zero_std_list:
                    means_needed.append(means_0[idx])
                    stds_needed.append(stds_0[idx])
                
                #计算这个模式值的特征表示，也就是值-均值/4倍标准差（也就是对于mixed值只用gm1的）
                #与最近簇的特征表示
                mode_vals = []

                for i,j,k in zip(info['modal'],means_needed,stds_needed):
                    this_val  = np.abs(i - j) / (4*k)
                    mode_vals.append(this_val)
                
                if -9999999 in info["modal"]:
                    mode_vals.append(0)
                #过滤掉数据集中该列为mixed值的数据，剩下的都不在info['modal']中，current就是当前列中不在mixed中得值
                current = current.reshape([-1, 1])
                filter_arr = self.filter_arr[mixed_counter]
                current = current[filter_arr]
                #获取高斯模型gm2的均值和标准差
                means = self.model[id_][1].means_.reshape((1, self.n_clusters))
                stds = np.sqrt(self.model[id_][1].covariances_).reshape((1, self.n_clusters))
                features = np.empty(shape=(len(current),self.n_clusters))
                #计算在current中的值的特征（对于gm2中的所有簇的特征表示）
                if ispositive == True:
                    if id_ in positive_list:
                        features = np.abs(current - means) / (4 * stds)
                else:
                    features = (current - means) / (4 * stds)
                #利用gm2模型计算每个值属于每个簇的概率
                probs = self.model[id_][1].predict_proba(current.reshape([-1, 1]))
                #筛选有效簇，获取每个值对应有效簇的特征表示和概率
                n_opts = sum(self.components[id_]) # 8
                features = features[:, self.components[id_]]
                probs = probs[:, self.components[id_]]
                #获取了有效簇后进行归一化概率，并通过概率选择每个数据对应的最佳簇索引
                opt_sel = np.zeros(len(current), dtype='int')
                for i in range(len(current)):
                    pp = probs[i] + 1e-6
                    pp = pp / sum(pp)
                    opt_sel[i] = np.random.choice(np.arange(n_opts), p=pp)
                #提取每个样本的特征值并限制到[-0.99, 0.99]之间。
                idx = np.arange((len(features)))
                features = features[idx, opt_sel].reshape([-1, 1])
                features = np.clip(features, -.99, .99)
               # 构造One-Hot编码矩阵probs_onehot，对应每个样本的选定簇
                probs_onehot = np.zeros_like(probs)
                probs_onehot[np.arange(len(probs)), opt_sel] = 1

                #为每个数据值生成一个和mixed值对应的占位符（应该是单独指示是哪个mixed值），并且和onehot编码连接
                extra_bits = np.zeros([len(current), len(info['modal'])])
                temp_probs_onehot = np.concatenate([extra_bits,probs_onehot], axis = 1)
                #通过mode_vals和特征矩阵features，根据info['modal']填充final矩阵。
                #1+onehot编码加mixed值个数
                final = np.zeros([len(data), 1 + probs_onehot.shape[1] + len(info['modal'])])
                features_curser = 0
                #如果值是mixed值，则第一个索引放的值是这个mixed值和gm1最近簇之间的特征表示
                #在后面的mixed标签的onehot设置为1
                #gm2onehot为0
                for idx, val in enumerate(data[:, id_]):
                    if val in info['modal']:
                        category_ = list(map(info['modal'].index, [val]))[0]
                        final[idx, 0] = mode_vals[category_]
                        final[idx, (category_+1)] = 1
                #如果不是mixed值，第一个值放的其与最优簇的表示
                #mixed值的onehot都为0
                #取mixedonehot后的值取与gm2模型的onehot编码
                    else:
                        final[idx, 0] = features[features_curser]
                        final[idx, (1+len(info['modal'])):] = temp_probs_onehot[features_curser][len(info['modal']):]
                        features_curser = features_curser + 1
               #重新排序one-hot编码的列
               #final第一列存的是特征值，后面才是onehot编码
                just_onehot = final[:,1:]
                #创建一个与just_onehot形状相同的全零矩阵re_ordered_jhot，用于存储重新排序后的结果。
                re_ordered_jhot= np.zeros_like(just_onehot)
                #计算列数和每列总和（每个类别出现的次数）
                n = just_onehot.shape[1]
                col_sums = just_onehot.sum(axis=0)
                #获取按出现频率降序排列的列索引
                largest_indices = np.argsort(-1*col_sums)[:n]
                #存储列的排序顺序
                self.ordering.append(largest_indices)
                #按照新顺序填充re_ordered_jhot
                for id,val in enumerate(largest_indices):
                      re_ordered_jhot[:,id] = just_onehot[:,val]
                final_features = final[:,0].reshape([-1, 1])
                #将特征值与重排列onehot拼接
                values += [final_features, re_ordered_jhot]
                mixed_counter = mixed_counter + 1
    
            else:#对于非连续和混合类型的其他特征，直接根据特征值创建one-hot编码。
                self.ordering.append(None)
                col_t = np.zeros([len(data), info['size']])
                idx = list(map(info['i2s'].index, current))
                col_t[np.arange(len(data)), idx] = 1
                values.append(col_t)
                
        return np.concatenate(values, axis=1)

    def transform_value(self, index, value):
        info = self.meta[index]
        info_type = info['type']
        if info_type == 'continuous':
            if index not in self.general_columns:
                value = np.array([value]).reshape([-1,1])
                means = self.model[index].means_.reshape((1, self.n_clusters))
                stds = np.sqrt(self.model[index].covariances_).reshape((1, self.n_clusters))
                features = np.empty(shape=(1,self.n_clusters))
                features = (value - means) / (4 * stds)
                probs = self.model[index].predict_proba(value.reshape([-1, 1]))
                n_opts = sum(self.components[index])
                features = features[:, self.components[index]]
                #只取值属于有效聚类的概率
                probs = probs[:, self.components[index]]
                #对于值在有效聚类的隶属度重新进行概率归一化（因为之前记录的是所有聚类的）
                #然后根据概率挑选出最优的隶属簇
                opt_sel = np.zeros(len(value), dtype='int')
                for i in range(len(value)):
                    pp = probs[i] + 1e-6
                    pp = pp / sum(pp)
                    opt_sel[i] = np.random.choice(np.arange(n_opts), p=pp)
                idx = np.arange((len(features)))
                features = features[idx, opt_sel].reshape([-1, 1])
                features = np.clip(features, -.99, .99)
                probs_onehot = np.zeros_like(probs)
                probs_onehot[np.arange(len(probs)), opt_sel] = 1
                re_ordered_phot = np.zeros_like(probs_onehot)
                for id,val in enumerate(self.ordering[index]):
                    re_ordered_phot[:,id] = probs_onehot[:,val]
                values = np.hstack((features, re_ordered_phot))
            else:
                value = torch.tensor(value, dtype=torch.float32)
                if index in self.non_categorical_columns:
                    info['min'] = -1e-3
                    info['max'] = info['max'] + 1e-3
                value = (value - (info['min'])) / (info['max'] - info['min'])
                value = value * 2 - 1
                value = value.reshape([-1,1])
                values = value.clone()
        elif info_type == 'mixed':
            means_0 = self.model[index][0].means_.reshape([-1])
            stds_0 = np.sqrt(self.model[index][0].covariances_).reshape([-1])
            zero_std_list = []
            means_needed = []
            stds_needed = []
            for mode in info['modal']:
                if mode!=-9999999:
                    dist = []
                    for idx,val in enumerate(list(means_0.flatten())):
                        dist.append(abs(mode-val))
                    index_min = np.argmin(np.array(dist))
                    zero_std_list.append(index_min)
                else: continue
            #存储每一个mixed值对应的聚类簇的均值和标准差
            for idx in zero_std_list:
                means_needed.append(means_0[idx])
                stds_needed.append(stds_0[idx])
            #计算这个模式值的特征表示，也就是值-均值/4倍标准差（也就是对于mixed值只用gm1的）
            #与最近簇的特征表示
            mode_vals = []
            for i,j,k in zip(info['modal'],means_needed,stds_needed):
                this_val  = np.abs(i - j) / (4*k)
                mode_vals.append(this_val)
            
            if -9999999 in info["modal"]:
                    mode_vals.append(0)

            current = np.array([value]).reshape([-1,1])
            means = self.model[index][1].means_.reshape((1, self.n_clusters))
            stds = np.sqrt(self.model[index][1].covariances_).reshape((1, self.n_clusters))
            features = np.empty(shape=(1,self.n_clusters))
            features = (current - means) / (4 * stds)
            #利用gm2模型计算每个值属于每个簇的概率
            probs = self.model[index][1].predict_proba(current.reshape([-1, 1]))
            #筛选有效簇，获取每个值对应有效簇的特征表示和概率
            n_opts = sum(self.components[index]) # 8
            features = features[:, self.components[index]]
            probs = probs[:, self.components[index]]
            opt_sel = np.zeros(len(current), dtype='int')
            for i in range(len(current)):
                pp = probs[i] + 1e-6
                pp = pp / sum(pp)
                opt_sel[i] = np.random.choice(np.arange(n_opts), p=pp)
            idx = np.arange((len(features)))
            features = features[idx, opt_sel].reshape([-1, 1])
            features = np.clip(features, -.99, .99)
            probs_onehot = np.zeros_like(probs)
            probs_onehot[np.arange(len(probs)), opt_sel] = 1
            extra_bits = np.zeros([len(current), len(info['modal'])])
            temp_probs_onehot = np.concatenate([extra_bits,probs_onehot], axis = 1)

            final = np.zeros([len(current), 1 + probs_onehot.shape[1] + len(info['modal'])])
            if value in info['modal']:
                category_ = list(map(info['modal'].index, [value]))[0]
                final[idx, 0] = mode_vals[category_]
                final[idx, (category_+1)] = 1
            else:
                final[idx, 0] = features[0]
                final[idx, (1+len(info['modal'])):] = temp_probs_onehot[0][len(info['modal']):]
            just_onehot = final[:,1:]
            re_ordered_jhot= np.zeros_like(just_onehot)
            for id,val in enumerate(self.ordering[index]):
                re_ordered_jhot[:,id] = just_onehot[:,val]
            final_features = final[:,0].reshape([-1, 1])
            values = np.hstack((final_features, re_ordered_jhot))
            

        elif info_type == 'categorical':#转换后为[[1,0,0,0,0]]格式
            info_size = self.meta[index]['size']
            values = np.zeros([1,info_size])
            idx = list(map(info['i2s'].index, [value]))
            values[:,idx] = 1
        return values


    def inverse_transform(self, data):
        data_t = np.zeros([len(data), len(self.meta)])
        invalid_ids = []
        st = 0
        for id_, info in enumerate(self.meta):
            if info['type'] == "continuous":
                if id_ not in self.general_columns:
                  #提取该特征的第一个值和后面的one-hot编码
                  u = data[:, st]
                  v = data[:, st + 1:st + 1 + np.sum(self.components[id_])]
                  order = self.ordering[id_] 
                  v_re_ordered = np.zeros_like(v)
                    # 对v进行重排序，以匹配self.ordering中定义的顺序
                  for id,val in enumerate(order):
                      v_re_ordered[:,val] = v[:,id]
                  #将u（通常是标准化或归一化后的值）通过聚类中心（means）和标准差（stds）进行反标准化。
                  v = v_re_ordered

                  u = np.clip(u, -1, 1)
                  v_t = np.ones((data.shape[0], self.n_clusters)) * -100
                  v_t[:, self.components[id_]] = v
                  v = v_t
                  st += 1 + np.sum(self.components[id_])
                  means = self.model[id_].means_.reshape([-1])
                  stds = np.sqrt(self.model[id_].covariances_).reshape([-1])
                  p_argmax = np.argmax(v, axis=1)
                  std_t = stds[p_argmax]
                  mean_t = means[p_argmax]
                  tmp = u * 4 * std_t + mean_t
                #如果转换后的值超出了原始数据的有效范围（info["min"]到info["max"]），则记录这些无效ID。
                  for idx,val in enumerate(tmp):
                    if (val < info["min"]):
                        invalid_ids.append(idx)
                        tmp[idx] = info["min"]
                    if (val > info["max"]):
                        invalid_ids.append(idx)
                        tmp[idx] = info["max"]
                    #  if (val < info["min"]) | (val > info['max']):
                    #      invalid_ids.append(idx)
                  
                  if id_ in self.non_categorical_columns:
                    
                    tmp = np.round(tmp)
                  
                  data_t[:, id_] = tmp

                else:
                  u = data[:, st]
                  u = (u + 1) / 2
                  u = np.clip(u, 0, 1)
                  u = u * (info['max'] - info['min']) + info['min']
                  if id_ in self.non_categorical_columns:
                    data_t[:, id_] = np.round(u)
                  else: data_t[:, id_] = u

                  st += 1

            elif info['type'] == "mixed":

                u = data[:, st]
                full_v = data[:,(st+1):(st+1)+len(info['modal'])+np.sum(self.components[id_])]
                order = self.ordering[id_]
                full_v_re_ordered = np.zeros_like(full_v)

                for id,val in enumerate(order):
                    full_v_re_ordered[:,val] = full_v[:,id]
                  
                full_v = full_v_re_ordered

                
                mixed_v = full_v[:,:len(info['modal'])]
                v = full_v[:,-np.sum(self.components[id_]):]

                u = np.clip(u, -1, 1)
                v_t = np.ones((data.shape[0], self.n_clusters)) * -100
                v_t[:, self.components[id_]] = v
                v = np.concatenate([mixed_v,v_t], axis=1)

                st += 1 + np.sum(self.components[id_]) + len(info['modal'])
                means = self.model[id_][1].means_.reshape([-1]) 
                stds = np.sqrt(self.model[id_][1].covariances_).reshape([-1]) 
                p_argmax = np.argmax(v, axis=1)

                result = np.zeros_like(u)

                for idx in range(len(data)):
                    if p_argmax[idx] < len(info['modal']):
                        argmax_value = p_argmax[idx]
                        result[idx] = float(list(map(info['modal'].__getitem__, [argmax_value]))[0])
                    else:
                        std_t = stds[(p_argmax[idx]-len(info['modal']))]
                        mean_t = means[(p_argmax[idx]-len(info['modal']))]
                        result[idx] = u[idx] * 4 * std_t + mean_t
                        
                for idx,val in enumerate(result):
                    if (val < info["min"]):
                        invalid_ids.append(idx)
                        result[idx] = info["min"]
                    if (val > info["max"]):
                        invalid_ids.append(idx)
                        result[idx] = info["max"]

                data_t[:, id_] = result

            else:
                #直接根据data中对应列的最大值索引来查找info['i2s']（索引到字符串的映射）中的值。
                current = data[:, st:st + info['size']]
                st += info['size']
                idx = np.argmax(current, axis=1)
                data_t[:, id_] = list(map(info['i2s'].__getitem__, idx))
            
            
        invalid_ids = np.unique(np.array(invalid_ids)) 
        all_ids = np.arange(0,len(data))
        valid_ids = list(set(all_ids) - set(invalid_ids))
        # return data_t[valid_ids], len(invalid_ids), invalid_ids
        # return data_t[all_ids], 0, invalid_ids
        return data_t[all_ids]





def transform(data, height, fno):
    if fno == 1:#将数据重新塑形为(batch_size, channels, 1)的形式
        data = data.view(data.shape[0], data.shape[1], 1)
        return data
    else:#检查数据的第一维长度（假设是批量大小）乘以self.height * self.height（即图像的总像素数）是否大于数据第二维的长度（即每个图像的数据长度）。如果是，它会添加零填充（padding）以匹配所需的像素数。
        if height * height > len(data[0]):
            padding = torch.zeros((len(data), height * height - len(data[0]))).to(data.device)
            data = torch.cat([data, padding], axis=1)

        return data.view(-1, height, height, 1) if fno == 2 else data.view(-1, 1, height, height)
    
def inverse_transform(data, height, fno):
    
    if fno == 1:#将数据从(batch_size, channels, 1)重新塑形为(batch_size, channels)。
        data = data.view(data.shape[0], data.shape[1])
    else:#将数据从四维张量重新塑形为二维张量，其中包含了所有图像的像素值
        data = data.view(-1, height * height)

    return data