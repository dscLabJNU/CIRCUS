import torch
import torch.nn as nn

from model.network_model.Network_layer import Sigmoid


class EarlyStopping:  
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pth'):  
        """  
        Args:  
            patience (int): How long to wait after last time validation loss improved.  
                            Default: 7  
            verbose (bool): If True, prints a message for each validation loss improvement.   
                            Default: False  
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.  
                            Default: 0  
            path (str): Path for the checkpoint to be saved to.  
                            Default: 'checkpoint.pth'  
        """  
        self.patience = patience  
        self.verbose = verbose  
        self.counter = 0  
        self.best_score = None  
        self.early_stop = False  
        self.val_loss_min = float('inf')  
        self.delta = delta  
        self.path = path  
  
    def __call__(self, val_loss, model):  
        score = -val_loss  
        if self.best_score is None:  
            self.best_score = score  
            self.save_checkpoint(val_loss, model)  
        elif score < self.best_score + self.delta:  
            self.counter += 1  
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')  
            if self.counter >= self.patience:  
                self.early_stop = True  
        else:  
            self.best_score = score  
            self.save_checkpoint(val_loss, model)  
            self.counter = 0  
  
    def save_checkpoint(self, val_loss, model):  
        '''Saves model when validation loss decrease.'''  
        if self.verbose:  
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')  
        torch.save(model.state_dict(), self.path)  
        self.val_loss_min = val_loss


class MLP(nn.Module):  
  
    def __init__(self, layers, input_dim, hidden_layer = 3):  
        """  
        构造一个多层感知机（MLP）  
        :param layers: 一个层对象的列表，每个对象都是nn.Module的子类实例  
        :param input_size: 输入数据的特征数量  
        """  
        super(MLP, self).__init__()  
  
        self.layer_names = []
        self.layers = layers
        self.input_dim = input_dim
        self.hidden_layer = hidden_layer
        if isinstance(layers[-1], Sigmoid):
            layers[-1].name = 'probs'
            layers[-2].name = 'logits'
        else:
            layers[-1].name = 'logits'
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'name'):
                name = layer.name
            else:
                name = layer.__class__.__name__ + str(i)
                layer.name = name
            self.layer_names.append(name)
            layer.set_input_shape(input_dim)
            input_dim = layer.get_output_shape()
        self.layers = nn.ModuleList(self.layers)

        
    def forward(self, x):  
        """  
        前向传播，通过所有层。  
        """  
        # states = []  
        output = x
        for layer in self.layers:  
            output = layer(output)  # 直接调用层的forward方法（或在这里简化为x = layer.fprop(x)，但通常我们使用x = layer(x)）  
        return output
    
    def hidden_output(self, x):
        output = x
        index = 0
        for layer in self.layers:  
            index += 1
            if index == self.hidden_layer:
                hidden = layer(output)
            output = layer(output)  # 直接调用层的forward方法（或在这里简化为x = layer.fprop(x)，但通常我们使用x = layer(x)）  
        return output, hidden


class TableResBlock(nn.Module):  
    def __init__(self, input_size, hidden_size):  
        super(TableResBlock, self).__init__()  
        self.fc1 = nn.Linear(input_size, hidden_size)  
        self.relu = nn.LeakyReLU(0.1)  
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.bn3 = nn.BatchNorm1d(hidden_size)
        if input_size != hidden_size:  
            self.downsample = nn.Linear(input_size, hidden_size)  
        else:  
            self.downsample = None  
  
    def forward(self, x):  
        identity = x  
        if self.downsample is not None:  
            identity = self.downsample(x)  
        out = self.fc1(x)  
        out = self.relu(out)
        out = self.bn1(out)
        out = self.dropout(out)
        out = self.fc2(out)  
        out = self.bn2(out)
        out = self.dropout(out)
        out = out + identity
        out = self.relu(out)  
        out = self.bn3(out)
        out = self.dropout(out)
        return out


class ResNet_class(nn.Module):  
    def __init__(self, input_size=13, hidden_sizes=[256, 64, 16], num_blocks=2):  
        super(ResNet_class, self).__init__()  
        self.layers = nn.ModuleList()  
        in_size = input_size  
        for hidden_size in hidden_sizes:   
            self.layers.append(TableResBlock(in_size, hidden_size))  
            in_size = hidden_size  
        self.fc_out = nn.Linear(in_size, 1)  
        self.sigmoid = nn.Sigmoid()  
  
    def forward(self, x):  
        for layer in self.layers:  
            x = layer(x)  
        x = self.fc_out(x)  
        output = self.sigmoid(x)  
        return output
