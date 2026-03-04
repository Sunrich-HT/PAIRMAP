"""
E(3)-Equivariant Pair Message Passing
核心创新：对atom pairs进行等变更新，而非单个atoms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class EquivariantPairLayer(nn.Module):
    """
    E(3)-Equivariant layer for pair representations
    
    Key Innovation:
    - Traditional EGNN: updates node features h_i and coordinates x_i
    - Our method: updates PAIR features T_ij and relative vectors r_ij
    
    This preserves equivariance while operating on pairwise relationships
    """
    
    def __init__(
        self, 
        scalar_dim: int = 128,
        vector_dim: int = 16,
        hidden_dim: int = 128,
        edge_dim: int = 0,
        activation: str = 'silu',
        norm: bool = True,
        update_coords: bool = True
    ):
        super().__init__()
        
        self.scalar_dim = scalar_dim
        self.vector_dim = vector_dim
        self.hidden_dim = hidden_dim
        self.update_coords = update_coords
        
        # Scalar message network (invariant features)
        self.scalar_message_net = nn.Sequential(
            nn.Linear(2 * scalar_dim + vector_dim + edge_dim + 1, hidden_dim),
            nn.SiLU() if activation == 'silu' else nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU() if activation == 'silu' else nn.ReLU()
        )
        
        # Vector message network (equivariant features)
        self.vector_message_net = nn.Linear(hidden_dim, vector_dim)
        
        # Coordinate update network
        if update_coords:
            self.coord_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1, bias=False)
            )
        
        # Pair feature update
        self.pair_update_net = nn.Sequential(
            nn.Linear(scalar_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, scalar_dim)
        )
        
        self.norm_layer = nn.LayerNorm(scalar_dim) if norm else nn.Identity()
        
    def forward(
        self, 
        scalar_pairs: torch.Tensor,  # [B, N, N, scalar_dim]
        coords: torch.Tensor,         # [B, N, 3]
        edge_attr: Optional[torch.Tensor] = None,  # [B, N, N, edge_dim]
        mask: Optional[torch.Tensor] = None        # [B, N]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            scalar_pairs: invariant pair features
            coords: atomic coordinates
            edge_attr: optional edge attributes
            mask: atom mask
        
        Returns:
            updated_pairs: updated pair features
            updated_coords: updated coordinates (if update_coords=True)
        """
        B, N, _, D = scalar_pairs.shape
        
        # Compute relative vectors (equivariant)
        # r_ij = x_j - x_i
        coords_i = coords.unsqueeze(2)  # [B, N, 1, 3]
        coords_j = coords.unsqueeze(1)  # [B, 1, N, 3]
        r_ij = coords_j - coords_i      # [B, N, N, 3]
        
        # Compute distances (invariant)
        dist = torch.norm(r_ij, dim=-1, keepdim=True) + 1e-8  # [B, N, N, 1]
        
        # Normalized direction vectors
        dir_ij = r_ij / dist  # [B, N, N, 3]
        
        # Build scalar messages (invariant)
        # Include: T_ij, T_ji, distance, vector magnitudes
        scalar_i = scalar_pairs  # [B, N, N, D]
        scalar_j = scalar_pairs.transpose(1, 2)  # [B, N, N, D]
        
        # Placeholder for vector features (for future extension)
        vector_norm = torch.zeros(B, N, N, self.vector_dim).to(scalar_pairs.device)
        
        # Concatenate all invariant features
        message_input = [scalar_i, scalar_j, vector_norm, dist]
        if edge_attr is not None:
            message_input.append(edge_attr)
        
        message_input = torch.cat(message_input, dim=-1)
        
        # Compute messages
        scalar_message = self.scalar_message_net(message_input)  # [B, N, N, H]
        
        # Update coordinates (equivariant)
        updated_coords = coords
        if self.update_coords:
            # Compute coordinate updates: Δx_i = Σ_j φ(m_ij) * (x_j - x_i)
            coord_weights = self.coord_mlp(scalar_message)  # [B, N, N, 1]
            
            # Apply mask if provided
            if mask is not None:
                mask_ij = mask.unsqueeze(1) * mask.unsqueeze(2)  # [B, N, N]
                coord_weights = coord_weights * mask_ij.unsqueeze(-1)
            
            # Aggregate coordinate updates
            coord_updates = (coord_weights * r_ij).sum(dim=2)  # [B, N, 3]
            updated_coords = coords + coord_updates
        
        # Update pair features (invariant)
        pair_update_input = torch.cat([scalar_pairs, scalar_message], dim=-1)
        pair_updates = self.pair_update_net(pair_update_input)
        updated_pairs = self.norm_layer(scalar_pairs + pair_updates)
        
        return updated_pairs, updated_coords


class EquivariantPairStack(nn.Module):
    """
    Stack of equivariant pair layers
    """
    
    def __init__(
        self,
        num_layers: int = 4,
        scalar_dim: int = 128,
        vector_dim: int = 16,
        hidden_dim: int = 128,
        edge_dim: int = 0
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            EquivariantPairLayer(
                scalar_dim=scalar_dim,
                vector_dim=vector_dim,
                hidden_dim=hidden_dim,
                edge_dim=edge_dim if i == 0 else 0,  # Only first layer uses edge features
                update_coords=(i % 2 == 0)  # Alternate coordinate updates
            )
            for i in range(num_layers)
        ])
        
    def forward(
        self,
        scalar_pairs: torch.Tensor,
        coords: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        for i, layer in enumerate(self.layers):
            edge_input = edge_attr if i == 0 else None
            scalar_pairs, coords = layer(
                scalar_pairs, coords, edge_input, mask
            )
        
        return scalar_pairs, coords


def test_equivariance():
    """
    Test E(3)-equivariance property
    """
    print("Testing E(3)-Equivariance...")
    
    # Create random rotation matrix
    def random_rotation():
        theta = torch.rand(1) * 2 * math.pi
        axis = F.normalize(torch.randn(3), dim=0)
        K = torch.tensor([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        R = torch.eye(3) + torch.sin(theta) * K + (1 - torch.cos(theta)) * torch.matmul(K, K)
        return R
    
    # Initialize
    layer = EquivariantPairLayer(scalar_dim=32, vector_dim=8, hidden_dim=64)
    
    # Random inputs
    B, N = 2, 10
    scalar_pairs = torch.randn(B, N, N, 32)
    coords = torch.randn(B, N, 3)
    
    # Forward pass
    out_pairs1, out_coords1 = layer(scalar_pairs, coords)
    
    # Apply rotation
    R = random_rotation()
    coords_rotated = torch.matmul(coords, R.T)
    
    # Forward pass with rotated coords
    out_pairs2, out_coords2 = layer(scalar_pairs, coords_rotated)
    
    # Check equivariance
    out_coords2_expected = torch.matmul(out_coords1, R.T)
    coord_error = torch.abs(out_coords2 - out_coords2_expected).max()
    
    # Check invariance of pair features
    pair_error = torch.abs(out_pairs1 - out_pairs2).max()
    
    print(f"  Coordinate equivariance error: {coord_error:.6f}")
    print(f"  Pair feature invariance error: {pair_error:.6f}")
    
    if coord_error < 1e-4 and pair_error < 1e-4:
        print("  ✓ Equivariance test PASSED!")
    else:
        print("  ✗ Equivariance test FAILED!")
    
    return coord_error < 1e-4 and pair_error < 1e-4


if __name__ == "__main__":
    test_equivariance()
