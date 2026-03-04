"""
PAIRMAP: A Unified Geometry-Aware Pairwise-Map Framework
整合 Equivariant Pair + Multi-Scale Attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict

from models.equivariant_pair_layers import EquivariantPairStack
from models.multiscale_attention import MultiScaleGeometricAttention
from models.evoformer.triangle import PairStack


class PAIRMAP(nn.Module):
    """
    Complete PAIRMAP model integrating:
    1. Equivariant pair representations
    2. Multi-scale geometric attention
    3. Triangle multiplicative updates (from your existing code)
    """
    
    def __init__(
        self,
        # Pair representation
        pair_dim: int = 128,
        atom_feature_dim: int = 79,
        
        # Equivariant layers
        num_equivariant_layers: int = 3,
        equivariant_hidden_dim: int = 128,
        
        # Multi-scale attention
        use_multiscale: bool = True,
        num_attention_heads: int = 8,
        distance_bins: list = None,
        
        # Triangle updates
        num_triangle_blocks: int = 2,
        
        # Output
        output_dim: int = 1,
        hidden_dims: int = 300,
        
        # Config
        dropout: float = 0.1,
        use_3d_coords: bool = True
    ):
        super().__init__()
        
        self.pair_dim = pair_dim
        self.use_3d_coords = use_3d_coords
        self.use_multiscale = use_multiscale
        
        if distance_bins is None:
            distance_bins = [(0, 2), (2, 5), (5, 10)]
        
        # Input embedding
        self.pair_embedding = nn.Sequential(
            nn.Linear(atom_feature_dim * 2, pair_dim),
            nn.LayerNorm(pair_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Equivariant pair layers (Innovation 1)
        if use_3d_coords:
            self.equivariant_stack = EquivariantPairStack(
                num_layers=num_equivariant_layers,
                scalar_dim=pair_dim,
                vector_dim=16,
                hidden_dim=equivariant_hidden_dim,
                edge_dim=0
            )
        
        # Multi-scale geometric attention (Innovation 2)
        if use_multiscale:
            self.multiscale_attention = MultiScaleGeometricAttention(
                dim=pair_dim,
                num_heads=num_attention_heads,
                distance_bins=distance_bins,
                dropout=dropout
            )
        
        # Triangle multiplicative updates (existing)
        self.triangle_stack = nn.ModuleList([
            PairStack(d_pair=pair_dim, p_drop=dropout)
            for _ in range(num_triangle_blocks)
        ])
        
        # Pooling and output
        self.pair_pooling = nn.Sequential(
            nn.Linear(pair_dim, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dims, hidden_dims),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims, output_dim)
        )
        
    def forward(
        self,
        atom_features_i: torch.Tensor,  # [B, N, D]
        atom_features_j: torch.Tensor,  # [B, N, D]
        coords: Optional[torch.Tensor] = None,  # [B, N, 3]
        distances: Optional[torch.Tensor] = None,  # [B, N, N]
        atom_mask: Optional[torch.Tensor] = None   # [B, N]
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass
        
        Args:
            atom_features_i/j: atom features for pairs
            coords: 3D coordinates (optional)
            distances: pairwise distances (optional)
            atom_mask: valid atom mask
        
        Returns:
            output: prediction
            info: auxiliary information
        """
        B, N, D = atom_features_i.shape
        
        # Step 1: Create initial pair representation
        # T_ij = concat(feat_i, feat_j)
        feat_i = atom_features_i.unsqueeze(2).expand(B, N, N, D)
        feat_j = atom_features_j.unsqueeze(1).expand(B, N, N, D)
        pair_features = torch.cat([feat_i, feat_j], dim=-1)  # [B, N, N, 2D]
        
        pair_features = self.pair_embedding(pair_features)  # [B, N, N, pair_dim]
        
        info = {}
        
        # Step 2: Equivariant pair updates (if 3D coords available)
        if self.use_3d_coords and coords is not None:
            pair_features, updated_coords = self.equivariant_stack(
                scalar_pairs=pair_features,
                coords=coords,
                mask=atom_mask
            )
            info['updated_coords'] = updated_coords
            info['coord_change'] = torch.norm(updated_coords - coords, dim=-1).mean()
        
        # Step 3: Multi-scale geometric attention
        if self.use_multiscale and distances is not None:
            pair_features = self.multiscale_attention(
                pair_features=pair_features,
                distances=distances,
                atom_mask=atom_mask
            )
        
        # Step 4: Triangle multiplicative updates
        for triangle_block in self.triangle_stack:
            pair_features = triangle_block(pair_features)
        
        # Step 5: Pooling
        # Average over all pairs
        if atom_mask is not None:
            pair_mask = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)
            pair_features = pair_features * pair_mask.unsqueeze(-1)
            pooled = pair_features.sum(dim=[1, 2]) / pair_mask.sum(dim=[1, 2], keepdim=True).unsqueeze(-1)
        else:
            pooled = pair_features.mean(dim=[1, 2])
        
        pooled = self.pair_pooling(pooled)  # [B, hidden_dims]
        
        # Step 6: Output
        output = self.output_head(pooled)  # [B, output_dim]
        
        return output, info


def test_pairmap():
    """
    Test complete PAIRMAP model
    """
    print("\nTesting Complete PAIRMAP Model...")
    
    B, N, D = 2, 20, 79
    
    # Create model
    model = PAIRMAP(
        pair_dim=128,
        atom_feature_dim=D,
        num_equivariant_layers=2,
        num_triangle_blocks=1,
        use_multiscale=True,
        use_3d_coords=True,
        output_dim=1
    )
    
    # Random inputs
    atom_features = torch.randn(B, N, D)
    coords = torch.randn(B, N, 3)
    distances = torch.cdist(coords, coords, p=2)
    mask = torch.ones(B, N).bool()
    
    # Forward pass
    output, info = model(
        atom_features_i=atom_features,
        atom_features_j=atom_features,
        coords=coords,
        distances=distances,
        atom_mask=mask
    )
    
    print(f"  Input features shape: {atom_features.shape}")
    print(f"  Coords shape: {coords.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Coordinate change: {info['coord_change']:.6f}")
    
    assert output.shape == (B, 1)
    print("  ✓ PAIRMAP model test PASSED!")
    
    return True


if __name__ == "__main__":
    from equivariant_pair_layers import test_equivariance
    from multiscale_attention import test_multiscale
    
    # Run all tests
    test_equivariance()
    test_multiscale()
    test_pairmap()
    
    print("\n" + "="*60)
    print("All PAIRMAP components working correctly!")
    print("="*60)
