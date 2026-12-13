from sklearn.linear_model import LassoLars, LinearRegression
from torch_geometric.utils import k_hop_subgraph
import torch
import numpy as np
import torch.nn as nn
class GraphLIME_speedup:
    def __init__(self, X, edge_index, hop=1, rho=0.1):
        self.hop = hop
        self.rho = rho
        self.subset_dict = dict()
        num_nodes = X.shape[0]
        self.X = X
        self.edge_index = edge_index

        for node_idx in range(X.shape[0]):
            subset, edge_index_new, mapping, edge_mask = k_hop_subgraph(
                node_idx, self.hop, edge_index, relabel_nodes=True,
                num_nodes=num_nodes, flow="source_to_target")
            self.subset_dict[node_idx] = subset

    def __subgraph__(self, node_idx, y, **kwargs):
        subset = self.subset_dict[node_idx]
        x = self.X[subset]
        y = y[subset]
        return x, y

    def __init_predict__(self, model, **kwargs):
        model.eval()
        with torch.no_grad():
            logits = model(x=self.X, **kwargs)
            # probas = nn.Softmax(dim=1)(logits) # transform to probability
            probas = torch.cat([(1 - logits), logits], dim=1)
        return probas
    
    def __compute_kernel__(self, x, reduce):
        assert x.ndim == 2, x.shape
        n, d = x.shape
        dist = x.reshape(1, n, d) - x.reshape(n, 1, d)  # (n, n, d)
        dist = dist ** 2
        if reduce:
            dist = np.sum(dist, axis=-1, keepdims=True)  # (n, n, 1)
        std = np.sqrt(d)  
        K = np.exp(-dist / (2 * std ** 2 * 0.1 + 1e-10))  # (n, n, 1) or (n, n, d)
        return K
    
    def __compute_gram_matrix__(self, x):

        # more stable and accurate implementation
        G = x - np.mean(x, axis=0, keepdims=True)
        G = G - np.mean(G, axis=1, keepdims=True)

        G = G / (np.linalg.norm(G, ord='fro', axis=(0, 1), keepdims=True) + 1e-10)

        return G
        
    def explain_node(self, node_idx, x, edge_index, **kwargs):
        probas = self.__init_predict__(x, edge_index, **kwargs)

        x, probas, _, _, _, _ = self.__subgraph__(
            node_idx, x, probas, edge_index, **kwargs)

        x = x.detach().cpu().numpy()  # (n, d)
        y = probas.detach().cpu().numpy()  # (n, classes)

        n, d = x.shape

        K = self.__compute_kernel__(x, reduce=False)  # (n, n, d)
        L = self.__compute_kernel__(y, reduce=True)  # (n, n, 1)

        K_bar = self.__compute_gram_matrix__(K)  # (n, n, d)
        L_bar = self.__compute_gram_matrix__(L)  # (n, n, 1)

        K_bar = K_bar.reshape(n ** 2, d)  # (n ** 2, d)
        L_bar = L_bar.reshape(n ** 2,)  # (n ** 2,)

        solver = LassoLars(self.rho, fit_intercept=False, positive=True)

        solver.fit(K_bar * n, L_bar * n)

        return solver.coef_

    def explain_nodes(self, model, node_idxs, **kwargs):
        all_probas = self.__init_predict__(model, **kwargs)

        coefs = []
        for i in range(len(node_idxs)):
            node_idx = node_idxs[i]

            subset = self.subset_dict[node_idx]
            x = self.X[subset].detach().cpu().numpy()
            y = all_probas[subset].detach().cpu().numpy()
            
            n, d = x.shape

            K = self.__compute_kernel__(x, reduce=False)  # (n, n, d)
            L = self.__compute_kernel__(y, reduce=True)  # (n, n, 1)

            K_bar = self.__compute_gram_matrix__(K)  # (n, n, d)
            L_bar = self.__compute_gram_matrix__(L)  # (n, n, 1)

            K_bar = K_bar.reshape(n ** 2, d)  # (n ** 2, d)
            L_bar = L_bar.reshape(n ** 2,)  # (n ** 2,)

            solver = LassoLars(self.rho, fit_intercept=False, positive=True)

            solver.fit(K_bar * n, L_bar * n)

            coef = solver.coef_

            coefs.append(coef)
        return abs(np.array(coefs))