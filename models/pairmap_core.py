"""
PAIRMAP Core Modules
包含三个创新的核心实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import math


# ============================================================================
# 创新1: Geometric Pair Encoder
# ============================================================================

class GeometricPairEncoder(nn.Module):
    """
    几何感知的Pair编码器
    不是简单拼接atom features，而是学习几何表示
    """
    
    def __init__(
        self, 
        atom_dim: int,
        pair_dim: int,
        num_rbf_basis: int = 32,
        num_angular_basis: int = 16,
        cutoff: float = 10.0
    ):
        super().__init__()
        
        self.atom_dim = atom_dim
        self.pair_dim = pair_dim
        self.cutoff = cutoff
        
        # Learnable radial basis functions
        self.rbf_centers = nn.Parameter(torch.linspace(0, cutoff, num_rbf_basis))
        self.rbf_widths = nn.Parameter(torch.ones(num_rbf_basis) * 0.5)
        
        # Learnable angular basis
        self.angular_net = nn.Sequential(
            nn.Linear(3, num_angular_basis * 2),
            nn.Tanh(),
            nn.Linear(num_angular_basis * 2, num_angular_basis)
        )
        
        # Geometric pair embedding
        self.pair_net = nn.Sequential(
            nn.Linear(
                atom_dim * 2 + num_rbf_basis + num_angular_basis,
                pair_dim * 2
            ),
            nn.LayerNorm(pair_dim * 2),
            nn.SiLU(),
            nn.Linear(pair_dim * 2, pair_dim),
            nn.LayerNorm(pair_dim)
        )
        
    def radial_basis(self, distances: torch.Tensor) -> torch.Tensor:
        """Learnable RBF"""
        distances = distances.unsqueeze(-1)
        basis = torch.exp(
            -(distances - self.rbf_centers) ** 2 / 
            (2 * torch.abs(self.rbf_widths) ** 2 + 1e-6)
        )
        return basis
    
    def angular_basis(self, directions: torch.Tensor) -> torch.Tensor:
        """Learnable angular encoding"""
        return self.angular_net(directions)
    
    def forward(
        self,
        atom_features: torch.Tensor,  # [B, N, D_atom]
        coords: torch.Tensor,          # [B, N, 3]
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回几何感知的pair representation
        """
        B, N, D = atom_features.shape
        
        # 计算几何信息
        coords_i = coords.unsqueeze(2)  # [B, N, 1, 3]
        coords_j = coords.unsqueeze(1)  # [B, 1, N, 3]
        
        r_ij = coords_j - coords_i  # [B, N, N, 3]
        distances = torch.norm(r_ij, dim=-1, keepdim=True) + 1e-8  # [B, N, N, 1]
        directions = r_ij / distances  # [B, N, N, 3]
        
        # 几何编码
        radial_encoding = self.radial_basis(distances)  # [B, N, N, K_r]
        angular_encoding = self.angular_basis(directions)  # [B, N, N, K_a]
        
        # Atom features for pairs
        feat_i = atom_features.unsqueeze(2).expand(B, N, N, D)
        feat_j = atom_features.unsqueeze(1).expand(B, N, N, D)
        
        # 联合编码
        pair_input = torch.cat([
            feat_i, feat_j,
            radial_encoding,
            angular_encoding
        ], dim=-1)
        
        pair_repr = self.pair_net(pair_input)
        
        return pair_repr, distances


# ============================================================================
# 创新2: Geometric Triangular Attention
# ============================================================================

class GeometricTriangularAttention(nn.Module):
    """
    几何约束的Triangular Attention
    在attention中融入3D几何约束
    """
    
    def __init__(
        self,
        pair_dim: int,
        num_heads: int = 8,
        enforce_geometry: bool = True
    ):
        super().__init__()
        
        self.pair_dim = pair_dim
        self.num_heads = num_heads
        self.head_dim = pair_dim // num_heads
        self.enforce_geometry = enforce_geometry
        
        assert pair_dim % num_heads == 0
        
        # Standard attention components
        self.qkv_proj = nn.Linear(pair_dim, pair_dim * 3)
        self.out_proj = nn.Linear(pair_dim, pair_dim)
        
        # Geometric constraint network
        if enforce_geometry:
            self.geometry_bias_net = nn.Sequential(
                nn.Linear(4, num_heads),
                nn.Tanh()
            )
        
        self.norm = nn.LayerNorm(pair_dim)
        
    def compute_geometric_features(
        self,
        distances: torch.Tensor  # [B, N, N]
    ) -> torch.Tensor:
        """
        计算三角形几何特征
        对每个pair (i,j)，通过中间点k的几何一致性
        """
        B, N, _ = distances.shape
        
        d_ij = distances.unsqueeze(-1)  # [B, N, N, 1]
        d_ik = distances.unsqueeze(2)  # [B, N, 1, N]
        d_kj = distances.unsqueeze(1)  # [B, 1, N, N]
        
        # 三角不等式
        triangle_ineq = d_ij - (d_ik + d_kj)
        triangle_ineq_score = torch.sigmoid(-triangle_ineq)
        
        # 路径一致性
        path_consistency = torch.abs(d_ij - (d_ik + d_kj))
        consistency_score = torch.exp(-path_consistency)
        
        # 余弦定理角度
        cosine = (d_ik**2 + d_kj**2 - d_ij**2) / (2 * d_ik * d_kj + 1e-8)
        cosine = torch.clamp(cosine, -1, 1)
        angle_quality = (1 + cosine) / 2
        
        # 聚合
        geometric_features = torch.cat([
            triangle_ineq_score,
            consistency_score,
            angle_quality,
            1.0 / (path_consistency + 1)
        ], dim=-1).mean(dim=2)  # [B, N, N, 4]
        
        return geometric_features
    
    def forward(
        self,
        pair_repr: torch.Tensor,   # [B, N, N, D]
        distances: torch.Tensor     # [B, N, N]
    ) -> torch.Tensor:
        """
        几何约束的triangular attention
        """
        B, N, _, D = pair_repr.shape
        
        # QKV
        qkv = self.qkv_proj(pair_repr)
        qkv = qkv.reshape(B, N, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(3, 0, 4, 1, 2, 5)  # [3, B, H, N, N, d]
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Triangular attention
        attn = torch.einsum('bhikd,bhjkd->bhijk', q, k)
        attn = attn / math.sqrt(self.head_dim)
        
        # 加入几何约束
        if self.enforce_geometry:
            geom_features = self.compute_geometric_features(distances)
            geom_bias = self.geometry_bias_net(geom_features)
            geom_bias = geom_bias.permute(0, 3, 1, 2).unsqueeze(-1)
            attn = attn + geom_bias
        
        # Softmax
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention
        out = torch.einsum('bhijk,bhjkd->bhijd', attn, v)
        out = out.permute(0, 2, 3, 1, 4).reshape(B, N, N, D)
        
        out = self.out_proj(out)
        out = self.norm(pair_repr + out)
        
        return out


# ============================================================================
# 创新3: Hierarchical Pair Pooling
# ============================================================================

class HierarchicalPairPooling(nn.Module):
    """
    分层Pair Pooling
    根据化学意义分层聚合pair信息
    """
    
    def __init__(
        self,
        pair_dim: int,
        output_dim: int,
        distance_thresholds: List[float] = [2.0, 4.0, 6.0]
    ):
        super().__init__()
        
        self.thresholds = distance_thresholds
        self.num_levels = len(distance_thresholds) + 1
        
        # 每层独立pooling
        self.level_poolings = nn.ModuleList([
            nn.Sequential(
                nn.Linear(pair_dim, pair_dim),
                nn.LayerNorm(pair_dim),
                nn.GELU(),
                nn.Linear(pair_dim, pair_dim // 2)
            )
            for _ in range(self.num_levels)
        ])
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(pair_dim // 2 * self.num_levels, output_dim * 2),
            nn.LayerNorm(output_dim * 2),
            nn.GELU(),
            nn.Linear(output_dim * 2, output_dim)
        )
        
    def forward(
        self,
        pair_repr: torch.Tensor,   # [B, N, N, D]
        distances: torch.Tensor,   # [B, N, N]
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        分层pooling
        """
        B, N, _, D = pair_repr.shape
        
        level_features = []
        
        for i in range(self.num_levels):
            if i == 0:
                level_mask = distances < self.thresholds[0]
            elif i < self.num_levels - 1:
                level_mask = (distances >= self.thresholds[i-1]) & (distances < self.thresholds[i])
            else:
                level_mask = distances >= self.thresholds[-1]
            
            if mask is not None:
                pair_mask = mask.unsqueeze(1) * mask.unsqueeze(2)
                level_mask = level_mask & pair_mask
            
            masked_repr = pair_repr * level_mask.unsqueeze(-1).float()
            level_sum = masked_repr.sum(dim=[1, 2])
            level_count = level_mask.float().sum(dim=[1, 2], keepdim=True) + 1e-8
            level_avg = level_sum / level_count
            
            level_feat = self.level_poolings[i](level_avg)
            level_features.append(level_feat)
        
        fused = torch.cat(level_features, dim=-1)
        output = self.fusion(fused)
        
        return output
