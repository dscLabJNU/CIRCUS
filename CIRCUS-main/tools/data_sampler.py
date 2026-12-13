import numpy as np
class DataSampler(object):
    def __init__(self, data, output_info):
        super(DataSampler, self).__init__()
        self.data = data
        self.model = []
        self.n = len(data)
        st = 0
        #如果激活函数是'tanh'，则简单地跳过该部分（不将其索引存储在self.model中）。
        #如果激活函数是'softmax'，存储该部分每个特征的非零索引到tmp列表中。然后，将tmp列表添加到self.model中。
        for item in output_info:
            if item[1] == 'tanh':
                st += item[0]
                continue
            elif item[1] == 'softmax':
                ed = st + item[0]
                tmp = []
                for j in range(item[0]):
                    tmp.append(np.nonzero(data[:, st + j])[0])
                self.model.append(tmp)
                st = ed
                
    def sample(self, n, col, opt):
        #根据col和opt指定的索引和选项，从相应的softmax输出部分中随机选择样本。也就是根据类别采样
        if col is None:
            idx = np.random.choice(np.arange(self.n), n)
            return self.data[idx]
        idx = []
        for c, o in zip(col, opt):
            idx.append(np.random.choice(self.model[c][o]))
        return self.data[idx]