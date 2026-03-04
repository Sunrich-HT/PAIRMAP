from operator import index
import pickle
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import numpy as np


class ISFDataset(Dataset):
    
    def __init__(self, x_path, y, device='cuda', use_3d_coords=True):
        super().__init__()
        
        self.x_path = x_path
        self.device = device
        self.y = y
        self.use_3d_coords = use_3d_coords
        
    def __getitem__(self, index):
        with open(f"{self.x_path}/mol_graph_{index}.pkl", 'rb') as handle:
            molgraph = pickle.load(handle)
        
        T_ij = torch.from_numpy(molgraph['pair_one_coding']).to(self.device)
        l_l_x = torch.from_numpy(molgraph['l_l_x']).to(self.device)
        d_ij = torch.from_numpy(molgraph['d_ij']).to(self.device)
        
        # 加载coords
        coords = molgraph.get('coords', None)
        if coords is not None:
            coords = torch.from_numpy(coords).to(self.device)
        else:
            coords = torch.zeros(T_ij.shape[0], 3).to(self.device)
        
        # 不要返回mol_fea，只返回index，让训练时调用get_mol_graph_fea
        return (T_ij, l_l_x, d_ij, coords, index), self.y[index]
    
    def __len__(self):
        return self.y.shape[0]


# 简化的collate_fn - 不处理mol_fea
def collate_fn(batch):
    inputs_list, labels = zip(*batch)
    
    T_ij_list, l_l_x_list, d_ij_list, coords_list, index_list = zip(*inputs_list)
    
    # Stack基础features
    T_ij_batch = torch.stack(T_ij_list, dim=0)
    l_l_x_batch = torch.stack(l_l_x_list, dim=0)
    d_ij_batch = torch.stack(d_ij_list, dim=0)
    
    # Coords
    coords_batch = None
    if coords_list[0] is not None:
        coords_batch = torch.stack(coords_list, dim=0)
    
    # Index
    index_batch = torch.tensor(index_list).to(T_ij_batch.device)
    
    # Labels
    labels_batch = torch.tensor(np.array(labels)).float()
    if labels_batch.dim() == 1:
        labels_batch = labels_batch.unsqueeze(1)
    
    return (T_ij_batch, l_l_x_batch, d_ij_batch, coords_batch, index_batch), labels_batch