"""
Multi-Scale Geometric Attention
核心创新：显式建模不同距离尺度的相互作用
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class MultiScaleGeometricAttention(nn.Module):
    """
    Multi-scale attention for geometric features
    
    Key Innovation:
    - Short-range (< 2Å): covalent bonds, bond angles
    - Medium-range (2-5Å): local conformations, secondary structure
    - Long-range (> 5Å): global shape, tertiary structure
    
    Each scale has dedicated attention mechanism
    """
    
    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 8,
        distance_bins: List[Tuple[float, float]] = [(0, 2), (2, 5), (5, 10)],
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.distance_bins = distance_bins
        self.num_scales = len(distance_bins)
        self.head_dim = dim // num_heads
        
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        # Separate attention for each scale
        self.scale_attentions = nn.ModuleList([
            ScaleSpecificAttention(
                dim=dim,
                num_heads=num_heads,
                dropout=dropout,
                scale_name=f"{start:.1f}-{end:.1f}Å"
            )
            for start, end in distance_bins
        ])
        
        # Scale fusion network
        self.scale_fusion = nn.Sequential(
            nn.Linear(dim * self.num_scales, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim)
        )
        
        # Learnable scale weights
        self.scale_weights = nn.Parameter(torch.ones(self.num_scales) / self.num_scales)
        
    def compute_distance_mask(
        self, 
        distances: torch.Tensor,
        scale_idx: int
    ) -> torch.Tensor:
        """
        Compute attention mask for specific distance scale
        
        Args:
            distances: [B, N, N] pairwise distances
            scale_idx: which scale to compute mask for
        
        Returns:
            mask: [B, N, N] binary mask
        """
        min_dist, max_dist = self.distance_bins[scale_idx]
        mask = (distances >= min_dist) & (distances < max_dist)
        return mask.float()
    
    def forward(
        self,
        pair_features: torch.Tensor,  # [B, N, N, D]
        distances: torch.Tensor,       # [B, N, N]
        atom_mask: Optional[torch.Tensor] = None  # [B, N]
    ) -> torch.Tensor:
        """
        Multi-scale geometric attention
        
        Args:
            pair_features: pairwise features
            distances: pairwise distances
            atom_mask: valid atoms mask
        
        Returns:
            attended_features: [B, N, N, D]
        """
        B, N, _, D = pair_features.shape
        
        # Compute attention at each scale
        scale_outputs = []
        scale_info = {}
        
        for i, scale_attn in enumerate(self.scale_attentions):
            # Get distance mask for this scale
            dist_mask = self.compute_distance_mask(distances, i)
            
            # Apply atom mask if provided
            if atom_mask is not None:
                pair_mask = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)
                dist_mask = dist_mask * pair_mask
            
            # Apply scale-specific attention
            scale_out = scale_attn(pair_features, dist_mask)
            scale_outputs.append(scale_out)
            
            # Store statistics
            scale_info[f'scale_{i}_coverage'] = dist_mask.sum() / (B * N * N)
        
        # Fuse multi-scale features
        # Method 1: Learned weighted sum
        weighted_sum = sum(
            w * out for w, out in zip(
                F.softmax(self.scale_weights, dim=0), 
                scale_outputs
            )
        )
        
        # Method 2: Concatenate and project
        concatenated = torch.cat(scale_outputs, dim=-1)
        fused = self.scale_fusion(concatenated)
        
        # Combine both methods
        output = weighted_sum + fused
        
        return output


class ScaleSpecificAttention(nn.Module):
    """
    Attention mechanism for a specific distance scale
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.1,
        scale_name: str = "scale"
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale_name = scale_name
        self.scale = self.head_dim ** -0.5
        
        # Q, K, V projections
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        
        # Geometric bias (distance-dependent)
        self.distance_bias_net = nn.Sequential(
            nn.Linear(1, num_heads),
            nn.Softplus()
        )
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        
    def forward(
        self,
        x: torch.Tensor,          # [B, N, N, D]
        distance_mask: torch.Tensor  # [B, N, N]
    ) -> torch.Tensor:
        B, N, _, D = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, N, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(3, 0, 4, 1, 2, 5)  # [3, B, H, N, N, d]
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention scores
        # For pairs, we do attention across one dimension
        # Attend from i to all j's
        attn = torch.einsum('bhikd,bhjkd->bhijk', q, k) * self.scale  # [B, H, N, N, N]
        
        # Average over the last dimension to get [B, H, N, N]
        attn = attn.mean(dim=-1)
        
        # Apply distance mask
        attn = attn.masked_fill(distance_mask.unsqueeze(1) == 0, float('-inf'))
        
        # Softmax
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        # Simplified: average pool v across one dimension
        v_pooled = v.mean(dim=3)  # [B, H, N, d]
        
        # Attend
        out = torch.einsum('bhij,bhjd->bhid', attn, v_pooled)  # [B, H, N, d]
        
        # Reshape and project
        out = out.reshape(B, N, 1, D).expand(B, N, N, D)
        out = self.out_proj(out)
        
        # Residual
        out = self.norm(x + out)
        
        return out


def test_multiscale():
    """
    Test multi-scale attention
    """
    print("\nTesting Multi-Scale Attention...")
    
    B, N, D = 2, 20, 128
    
    # Create model
    model = MultiScaleGeometricAttention(
        dim=D,
        num_heads=8,
        distance_bins=[(0, 2), (2, 5), (5, 10)]
    )
    
    # Random inputs
    pair_features = torch.randn(B, N, N, D)
    distances = torch.rand(B, N, N) * 10  # 0-10 Å
    
    # Forward pass
    output = model(pair_features, distances)
    
    print(f"  Input shape: {pair_features.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    assert output.shape == pair_features.shape
    print("  ✓ Multi-scale attention test PASSED!")
    
    return True


if __name__ == "__main__":
    test_multiscale()
