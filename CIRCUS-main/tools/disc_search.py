from scipy.optimize import basinhopping
from sklearn.preprocessing import OneHotEncoder  
from sklearn.compose import ColumnTransformer  
from sklearn.pipeline import Pipeline  
from sklearn.preprocessing import StandardScaler , MinMaxScaler, MaxAbsScaler
from model.CITGAN import *
from tools.explain import GraphLIME_speedup
import torch
import os
from tools.utils import cf_generate, set_disc_label,cf_generate_all
from scipy.spatial import distance_matrix
import scipy.sparse as sp
import shap
from tools.load_data import *
def is_all_zero(tensor):  
    return torch.all(tensor == 0)  



def get_adj(data, labels, edges_unordered):
    idx = np.arange(data.shape[0])
    idx_map = {j: i for i, j in enumerate(idx)}
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten())),
                     dtype=int).reshape(edges_unordered.shape)
    adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])),
                        shape=(labels.shape[0], labels.shape[0]),
                        dtype=np.float32)

    # build symmetric adjacency matrix
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

    # features = normalize(features)
    adj = adj + sp.eye(adj.shape[0])
    return adj

#获取数据点之间的矩阵，为了构造GraphLime
def build_relationship(x, thresh=0.25):
    df_euclid = pd.DataFrame(1 / (1 + distance_matrix(x.T.T, x.T.T)), columns=x.T.columns, index=x.T.columns)
    df_euclid = df_euclid.to_numpy()
    idx_map = []
    for ind in range(df_euclid.shape[0]):
        max_sim = np.sort(df_euclid[ind, :])[-2]
        neig_id = np.where(df_euclid[ind, :] > thresh*max_sim)[0]
        import random
        random.seed(912)
        random.shuffle(neig_id)
        for neig in neig_id:
            if neig != ind:
                idx_map.append([ind, neig])
    idx_map =  np.array(idx_map)

    return idx_map

def sort_do_index(grad, s_index, influence_index):  
    grad = grad.view(-1)
    att_length = len(grad) 
    grad_sign = [1 if g > 0 else -1 for g in grad]

    important = [att_length - influence_index.index(i) if i in influence_index else att_length - len(influence_index) for i in range(att_length)]
    # 创建一个列表，包含每个特征的索引、梯度和它的优先级
    feature_with_priority = [
        (i, grad[i], grad_sign[i], important[i]) 
        for i in range(att_length)
        if i != s_index  # 排除掉s_index
    ]
    # 根据梯度和优先级对特征进行排序，按梯度值降序排列，如果梯度相同则根据优先级排序
    feature_with_priority_sorted = sorted(
        feature_with_priority, 
        key=lambda x: (abs(x[1])*x[3]),  # 按梯度和重要性加权排序
        reverse=True
    )
    # 提取排序后的特征索引和对应的梯度方向
    sorted_indices = [x[0] for x in feature_with_priority_sorted]
    grad_directions = [x[2] for x in feature_with_priority_sorted]
    return sorted_indices, grad_directions



def gradient_graph(testmodel, x, y):  
    """  
    计算给定输入x和sigmoid后的模型预测preds关于x的梯度  
    使用二元交叉熵损失（BCEloss）  
    :param x: 输入张量，需要requires_grad=True  
    :param preds: sigmoid后的模型预测，概率值  
    :param y: 真实标签，0或1  
    :return: 梯度张量  
    """  
    # 确保x的requires_grad为True  
    if not x.requires_grad:  
        x.requires_grad_(True)
    if x.grad is not None:
        x.grad.zero_()
    preds = testmodel(x)
    if y == None:
        y = (preds > 0.5).float().detach()
    # BCEloss的输入需要是(preds, y)，其中preds是sigmoid后的输出，y是标签，损失可以自定义
    loss_fn = nn.BCELoss()  
    # 注意：由于y是固定的（全为0），我们实际上可以预先计算loss_fn(preds, torch.zeros_like(preds))  
    # 但为了保持函数的通用性，我们还是按照常规方式计算  
    if y.shape != preds.shape:  
        y = y.reshape(preds.shape)  # 或者使用 y = y.view(preds.shape)，效果相同  
    loss = loss_fn(preds, y)  # 确保y是float类型，因为BCELoss期望float输入  
    loss.backward()  
    # 定义损失关于输入的梯度  
    grad = x.grad.clone()
    if hasattr(x, 'grad') and x.grad is not None:  
        x.grad.zero_()  
    return grad  
#加了判断是否符合原始规则的条件，如果符合，就直接当下一轮的样本，否则重新干预。
def do_x_generate(model:CITGAN, transformer:DataTransformer, transformer_x, u_num, u_weight, u_all, do_index, do_value):
    do_xs = []
    #x干预后的集合
    for i in range(u_num):
        do_x = model.generate_do_sample(u_all[i], transformer_x, do_index, do_value)
        do_xs.append(do_x)
    do_xs_tensor = torch.stack(do_xs)
    u_weight_expanded = u_weight.view(-1, 1, 1)
    #先聚合后再inverse
    do_x_transformer = torch.sum(u_weight_expanded * do_xs_tensor, dim=0).detach().cpu().numpy()
    do_x = transformer.inverse_transform(do_x_transformer)
    return do_x, do_x_transformer

def do_value_condition(do_index, do_value, value_ground):
    if do_value < value_ground[do_index][0]:
        do_value = max(value_ground[do_index][0], do_value)
    elif do_value > value_ground[do_index][-1]:
        do_value = min(value_ground[do_index][-1], do_value)
    if isinstance(do_value, torch.Tensor) and do_value.is_cuda:
        do_value = do_value.cpu().item()
    return do_value


#丢进去做预测的是原数据，但是在CITGAN中用的是tab转换后的数据，所以需要在这做转化
class Disc_search():
    def __init__(self, model:CITGAN, transformer:DataTransformer, testmodel, dataset, transformer_data, value_ground, s_transformers, args) -> None:
        self.dataset = dataset.to(args.device)
        self.transformer_data = transformer_data.to(args.device)
        self.local_num = args.local_num
        self.global_num = args.global_num
        self.s_value = args.s_value
        self.u_num = args.u_num
        self.do_size = args.do_size
        self.s_index = args.s_index
        self.s_transformers = s_transformers
        self.influence_index = args.influence_index
        self.att_num = args.att_num
        self.model = model
        self.batch_size = args.disc_batch_size
        self.y_index = args.y_index
        self.testmodel = testmodel
        self.max_iter = args.max_iter
        self.global_do_size = args.global_do_size
        self.global_disc_inputs_list = []
        self.global_disc_trans_list = []
        self.all_data = {}
        self.all_data['x'] = []
        self.all_data['cf'] = []
        self.u_weights = []
        self.u_alls = []
        self.local_disc_inputs_list = []
        self.data_save_path = args.data_save_path
        self.transformer = transformer
        self.value_ground = value_ground
        self.device = args.device
        self.cf_select = args.cf_select
    #输入的是包括y的x和x_cf
    def check_cf_disc(self, x, x_cf_agg):
        x_y = x[:self.y_index].unsqueeze(0).to(self.device)
        x_prob = self.testmodel(x_y)
        x_label = x_prob > 0.5#用x除了y以外的属性的预测结果
        for x_cf in x_cf_agg:
            x_cf_y = x_cf[:self.y_index].unsqueeze(0).to(self.device)
            cf_prob = self.testmodel(x_cf_y)
            cf_label = cf_prob > 0.5#用x的反事实样本除了y以外的属性的预测结果
            if x_label != cf_label:#如果是反事实歧视样本，则直接返回
                return True, x_y
        return False, x_y
    

    def do_x_cf_generate(self, x_cf_all, u_weight, u_all, do_index, do_value):
        do_x_cfs = []
        #x_cf干预后的集合,即x_cf_all中每个反事实样本干预后的集合
        for i in range(self.u_num):
            do_x_cf = self.model.generate_do_sample(u_all[i], x_cf_all[i], do_index, do_value)
            do_x_cfs.append(do_x_cf)
        do_x_cf = torch.sum(u_weight * do_x_cfs, dim=0)
        return do_x_cf
    
    def local_check(self, x, transformer_x, cf_select=1):
        x_f_agg, x_cf_agg, x_cf_f, x_f_all, x_cf_all, u_weight, u_all = cf_generate_all(self.model, self.transformer, transformer_x, x, self.u_num, self.s_value, self.s_index, self.s_transformers, self.device)
        if cf_select == 0:
            disc_flag, _ = self.check_cf_disc(x, x_cf_agg)#因为原样本和事实样本本身就是类似的，所以代替下面的
        else:
            disc_flag, _ = self.check_cf_disc(x_f_agg, x_cf_agg)#满足反事实公平的定义
        # found_in_global = any((x == global_input).all() for global_input in self.global_disc_inputs_list)
        # found_in_local = any((x == local_input).all() for local_input in self.local_disc_inputs_list)
        found_and_disc_flag = False
        # if disc_flag and not found_in_global and not found_in_local:
        if disc_flag:
            found_and_disc_flag = True
            self.local_disc_inputs_list.append(x)
            if cf_select == 0:
                x_cf_agg, x = set_disc_label(x_cf_agg, x, self.y_index, self.device)#检查
                self.all_data['cf'].append(x_cf_agg)
            else:
                x_cf_f, x = set_disc_label(x_cf_f, x, self.y_index, self.device)#检查
                self.all_data['cf'].append(x_cf_f)
            self.all_data['x'].append(x)
        return found_and_disc_flag, u_weight, u_all

    #在进行局部之前，需要将所有点之间建立edge_index，然后再训练一个graphlime
    class local_search:
        def __init__(self, outer, x, transformer_x, u_weight, u_all, u_num, shap_model, testmodel, model, transformer, s_index, y_index, value_ground, local_num, cf_select, influence_index, att_num, device) -> None:
            self.outer = outer
            self.u_num = u_num
            self.shap_model = shap_model
            self.testmodel = testmodel
            self.model = model
            self.transformer = transformer
            self.s_index = s_index
            self.att_num = att_num
            self.y_index = y_index
            self.value_ground = value_ground
            self.eps = 0.000001
            self.device = device
            self.perturbation_size = 1
            self.local_nnum = local_num#local need num
            self.cf_select = cf_select
            self.influence_index = influence_index[self.s_index]
            self.local_disc_num = 0
            self.xs = []
            self.transformer_xs = []
            self.local_u_alls = []
            self.local_u_weights = []
            self.local_gnum = 0#local generate num
            self.disc_nums = 20
            self.xs.append(x)
            self.transformer_xs.append(transformer_x)
            self.local_u_alls.append(u_all)
            self.local_u_weights.append(u_weight)
            

        def find_disc(self):
            #如果还有可以干预的样本并且还没达到目标
            while len(self.xs) > 0 and self.local_gnum < self.local_nnum:
                disc_num = 0
                x = self.xs[0]
                transformer_x = self.transformer_xs[0]
                u_all = self.local_u_alls[0]
                u_weight = self.local_u_weights[0]
                self.xs.pop(0)
                self.transformer_xs.pop(0)
                self.local_u_alls.pop(0)
                self.local_u_weights.pop(0)
                if transformer_x.dim() == 1:
                    transformer_x = transformer_x.unsqueeze(0)
                x_y = x[:self.y_index].reshape(1,-1)
                shap_values_x = self.shap_model.shap_values(x_y)
                shap_values_x = torch.as_tensor(np.asarray(shap_values_x)).flatten()
                coefs = torch.abs(shap_values_x)
                # 计算权重并归一化
                weights = 1.0 / (coefs + self.eps)
                for idx in self.influence_index:
                    if idx != self.y_index:
                        weights[idx] = weights[idx] * self.influence_index.index(idx) / self.att_num
                        
                weights[self.s_index] = 0  # 排除不需要干预的特征
                probs = weights / torch.sum(weights)
                probs = probs.numpy()  # 转为 numpy 数组
                # 跟踪已经尝试过的 do_index
                attempted_indices = set()
                while len(attempted_indices) < len(probs)-1 and disc_num < self.disc_nums:
                    # 按概率选择一个 do_index，排除已尝试过的
                    available_indices = [i for i in range(len(probs)) if i not in attempted_indices]
                    if self.local_gnum >= self.local_nnum or probs[available_indices].sum() == 0:
                        break
                    do_index = np.random.choice(available_indices, p=probs[available_indices] / probs[available_indices].sum())
                    attempted_indices.add(do_index)
                    do_index_type = self.transformer.meta[do_index]['type']
                    if do_index_type == 'categorical':
                        possible_values = self.value_ground[do_index].copy()
                        if x[do_index].item() in possible_values:
                            possible_values.remove(x[do_index].item())
                    sign_attempts = {1.0: False, -1.0: False}  # 用于跟踪正负方向的尝试状态
                    perturbation_size = self.perturbation_size
                    #只限扰动最大为3
                    while perturbation_size < 4 and self.local_gnum < self.local_nnum:
                        if do_index_type == 'categorical':
                            if not possible_values:
                                break
                            # 避免无用的sign
                            if x[do_index] + perturbation_size > self.value_ground[do_index][-1]:
                                sign_attempts[1.0] = True
                            if x[do_index] - perturbation_size < self.value_ground[do_index][0]:
                                sign_attempts[-1.0] = True
                            # 确定干扰的 sign 值
                            if not sign_attempts[1.0]:
                                sign = 1.0
                                sign_attempts[1.0] = True
                            else:
                                sign = -1.0
                                sign_attempts[-1.0] = True
                            
                            #计算干预后的值
                            x_do_value = x[do_index] + sign * perturbation_size
                            
                            # 检查是否所有 sign 都已尝试
                            if all(sign_attempts.values()):
                                # print("sign all")
                                perturbation_size += 1 
                                sign_attempts = {1.0: False, -1.0: False}
                            # 确保 x_do_value 在 possible_values 范围内
                            if x_do_value < self.value_ground[do_index][0] or x_do_value > self.value_ground[do_index][-1] or x_do_value not in possible_values:
                                continue  # 跳过超出范围的值
                            else:
                                possible_values.remove(x_do_value)
                        else:
                            if x[do_index] + perturbation_size > self.value_ground[do_index][-1]:
                                sign_attempts[1.0] = True
                            if x[do_index] - perturbation_size < self.value_ground[do_index][0]:
                                sign_attempts[-1.0] = True
                            # 选择 sign
                            if not sign_attempts[1.0]:
                                sign = 1.0
                                sign_attempts[1.0] = True
                            else:
                                sign = -1.0
                                sign_attempts[-1.0] = True
                            x_do_value = x[do_index] + sign * perturbation_size
                            if all(sign_attempts.values()):
                                # print("sign all")
                                perturbation_size += 1
                                sign_attempts = {1.0: False, -1.0: False}
                            if x_do_value < self.value_ground[do_index][0] or x_do_value > self.value_ground[do_index][-1]:
                                continue  # 跳过超出范围的值
                        #对x进行干预，使用的是已经transformer后的x进行干预
                        x_do_trans_value = torch.Tensor(self.transformer.transform_value(do_index,x_do_value.cpu().item())).to(self.device) 

                        do_x, do_x_transformer = do_x_generate(model=self.model, 
                                        transformer=self.transformer, 
                                        transformer_x=transformer_x, 
                                        u_num=self.u_num,
                                        u_weight=u_weight, 
                                        u_all=u_all, 
                                        do_index=do_index, 
                                        do_value=x_do_trans_value)
                        do_x_transformer = torch.from_numpy(do_x_transformer).to(torch.float32).to(self.device)
                        do_x = torch.tensor(do_x[0]).to(torch.float32).to(self.device)
                        disc_flag, u_weight, u_all= self.outer.local_check(do_x, do_x_transformer, self.cf_select)
                        if disc_flag:
                            self.xs.append(do_x)
                            self.transformer_xs.append(do_x_transformer)
                            self.local_u_weights.append(u_weight)
                            self.local_u_alls.append(u_all)
                            self.local_disc_num += 1
                        self.local_gnum += 1
                        disc_num += 1
                            # print("disc_num", disc_num, "local_gnum",self.local_gnum)
    #反事实公平是事实样本也包括的
    def global_search(self, x, transformer_x, s_transformers, cf_select=1):#x是一维，transformer_x是一维的
        y = x[self.y_index]#x的原始标签
        for iter in range(self.max_iter+1):  
            if transformer_x.dim() == 1:#在这里transformer_x变为2维的
                transformer_x = transformer_x.unsqueeze(0) 
            x_f_agg, x_cf_agg, x_cf_f, x_f_all, x_cf_all, u_weight, u_all = cf_generate_all(self.model, self.transformer, transformer_x, x, self.u_num, self.s_value, self.s_index, s_transformers, device)
        
            if cf_select == 0:
                disc_flag, x_y = self.check_cf_disc(x, x_cf_agg)#因为原样本和事实样本本身就是类似的，所以代替下面的(这两个分别生成)
            else:
                disc_flag, _ = self.check_cf_disc(x_f_agg, x_cf_agg)#满足反事实公平的定义,grad_x的计算也要改
                x_y = x[:self.y_index].unsqueeze(0).to(self.device)
            if disc_flag == True:
                if cf_select == 0:
                    return disc_flag, x, x_cf_agg, transformer_x, u_weight, u_all
                else:
                    return disc_flag, x, x_cf_f, transformer_x, u_weight, u_all
            if iter == self.max_iter:
                return False, None, None, None, None, None
            if iter == 0:
                grad_x = gradient_graph(self.testmodel, x_y, y)
            else:
                #这里的None可以修改为因果标签
                grad_x = gradient_graph(self.testmodel, x_y, None)

            sorted_index, signs = sort_do_index(grad_x, self.s_index, self.influence_index[self.s_index])
            # 按梯度优先级依次尝试非敏感属性，只在训练集的取值范围内干预。
            for do_index, sign in zip(sorted_index, signs):
                values = self.value_ground[do_index]
                current = x[do_index].item()
                if self.transformer.meta[do_index]['type'] == 'categorical':
                    if sign == 1:
                        possible_values = [v for v in values if v > current]
                    else:
                        possible_values = [v for v in values if v < current]
                    if not possible_values:
                        continue
                    x_do_value = np.random.choice(possible_values)
                else:
                    if sign == 1 and current >= values[-1]:
                        continue
                    if sign == -1 and current <= values[0]:
                        continue
                    step = np.random.randint(1, self.global_do_size + 1)
                    x_do_value = current + sign * step
                    x_do_value = do_value_condition(do_index, x_do_value, self.value_ground)

                #对x进行干预，使用的是已经transformer后的x进行干预
                x_do_trans_value = torch.Tensor(self.transformer.transform_value(do_index,x_do_value)).to(self.device)
                # print("transformer value is ", x_do_trans_value)
                # print("do influence index of ", do_index," is ", self.model.cgen.influence_index[do_index])
                do_x, do_x_transformer = do_x_generate(model=self.model, 
                                                transformer=self.transformer, 
                                                transformer_x=transformer_x,
                                                u_num=self.u_num,
                                                u_weight=u_weight, 
                                                u_all=u_all, 
                                                do_index=do_index, 
                                                do_value=x_do_trans_value)
                #生成成功后才替换transformer_x和x
                transformer_x = torch.from_numpy(do_x_transformer).to(torch.float32).to(self.device)
                x = torch.tensor(do_x[0]).to(torch.float32).to(self.device)
                break
            else:
                # 所有属性都到达边界，结束当前种子的搜索。
                return False, None, None, None, None, None

    def get_seed_input(self):
        # dataset 和 transformer_data 已按同一组 train.npy 索引取出。
        train_num = len(self.dataset)
        return np.random.choice(train_num, size=self.global_num, replace=False)

    def disc_generate(self):
        global_inputs = self.get_seed_input()
        for index in global_inputs:
            x = self.dataset[index]
            transformer_x = self.transformer_data[index]#把x换成transformer格式
            disc_flag, local_input, x_cf_agg, local_input_transformer, u_weight, u_all = self.global_search(x, transformer_x, self.s_transformers, self.cf_select)
            if not disc_flag:
                pass
            else:
                #判断local_input是否已经收在了列表中了
                found_in_global = any((local_input == global_input).all() for global_input in self.global_disc_inputs_list)
                if not found_in_global:
                    self.global_disc_inputs_list.append(local_input)#全局反事实歧视样本
                    self.global_disc_trans_list.append(local_input_transformer)#全局反事实歧视样本的transformer版本
                    self.u_weights.append(u_weight)#全局反事实歧视样本对应的u权重
                    self.u_alls.append(u_all)#全局反事实歧视样本对应的u
                    x_cf_agg, x = set_disc_label(x_cf_agg, local_input, self.y_index, self.device)#设置反事实歧视样本的标签
                    self.all_data['x'].append(x)
                    self.all_data['cf'].append(x_cf_agg)
        print("Total cf_disc inputs of global search- " + str(len(self.global_disc_inputs_list)))
        if not self.global_disc_inputs_list:
            # 保存空结果，避免后续读取到上一次搜索的样本。
            print("未找到歧视样本，跳过本档局部搜索，不增加训练样本。")
            columns = self.dataset.shape[1]
            cf_num = len(self.s_value)
            if self.cf_select == 0:
                cf_num -= 1  # 不包含事实样本
            x_disc_data = np.empty((0, columns), dtype=np.float32)
            cf_disc_data = np.empty((0, cf_num, columns), dtype=np.float32)
            self.save_disc_data(x_disc_data, cf_disc_data)
            return

        print("global generated end && start local generation")
        global_disc_inputs_tensor = torch.stack(self.global_disc_inputs_list).to(self.device)
        # 论文算法 3 用全局搜索结果和原始训练样本初始化 SHAP。
        train_features = self.dataset[:, :self.y_index]
        concatenated_data_ts = torch.cat([global_disc_inputs_tensor[:, :self.y_index], train_features], dim=0)
        self.explainer = shap.DeepExplainer(self.testmodel, concatenated_data_ts)
        for i in range(len(self.global_disc_inputs_list)):
            if i % 50 == 0:
                print("satrt_" + str(i))
            u_weight = self.u_weights[i]
            u_all = self.u_alls[i]
            x = torch.tensor(self.global_disc_inputs_list[i], dtype=torch.float32).to(self.device)
            transformer_x = torch.tensor(self.global_disc_trans_list[i], dtype=torch.float32).to(self.device)
            ls = self.local_search(self, x, transformer_x, u_weight, u_all, self.u_num, self.explainer, self.testmodel, self.model, self.transformer, self.s_index, self.y_index, self.value_ground, self.local_num, self.cf_select, self.influence_index, self.att_num, self.device)
            ls.find_disc()


        x_disc_data = torch.stack(self.all_data['x'],dim=0).detach().cpu().numpy()

        cf_disc_data = torch.stack(self.all_data['cf'],dim=0).detach().cpu().numpy()
        self.save_disc_data(x_disc_data, cf_disc_data)

    def save_disc_data(self, x_disc_data, cf_disc_data):
        x_save_path = self.data_save_path + 'x_' + str(self.global_num) + '_' + str(self.local_num) + '.npy'
        cf_save_path = self.data_save_path + 'cf_' + str(self.global_num) + '_' + str(self.local_num) + '.npy'
        os.makedirs(self.data_save_path, exist_ok=True)
        np.save(x_save_path, x_disc_data)
        np.save(cf_save_path, cf_disc_data)

        print("Total cf_disc inputs of global search- " + str(len(self.global_disc_inputs_list)))
        print("Total cf_disc inputs of local search- " + str(len(self.local_disc_inputs_list)))



        # return self.local_disc_inputs, self.global_disc_inputs, self.local_disc_inputs_list, self.global_disc_inputs_list
        
