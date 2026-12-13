from model.network_model.Network import MLP, ResNet_class
from model.network_model.Network_layer import BatchNorm, Dropout, LeakyReLU, Linear, Sigmoid


def DNN_class(input_shape=(None,13), type='class'):
    """
    The implementation of a DNN model
    :param input_shape: the shape of dataset
    :param nb_classes: the number of classes
    :return: a DNN model
    """

    activation = LeakyReLU
    layers = [
             Linear(256),
              activation(0.1),
              BatchNorm(256),
            Dropout(0.1),
              Linear(128),
              activation(0.1),
              BatchNorm(128),
              Dropout(0.1),
              Linear(64),
              activation(0.1),
              BatchNorm(64),
              Dropout(0.1),
              Linear(16),
              activation(0.1),
              BatchNorm(16),
              Dropout(0.1),
              Linear(4),
              activation(0.1),
              BatchNorm(4)
              ]
    if type == 'class':
        layers.append(Linear(1))
        layers.append(Sigmoid())
    else:
        layers.append(Linear(1))
    model = MLP(layers, input_shape)
    return model


def ResNet_Class(input_shape=(None, 13), type='class'):
    if type != 'class':
        raise ValueError('ResNet only supports classification.')
    return ResNet_class(input_shape[1])
