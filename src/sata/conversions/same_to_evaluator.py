"""
Convert SAME reconstructed representations to evaluator input format.

This module provides functions to convert the output from SAME model's
reconstruction (via out_post_fwd) to the format required by the FID evaluator.

The evaluator expects:
    - x: Joint positions [nFrame, nJ, 3]
    - edges: Edge connectivity [nE, 2] containing [parent_idx, child_idx]

Usage:
    from sata.conversions.same_to_evaluator import convert_to_evaluator_input
    
    # After getting out from out_post_fwd
    out, gt = out_post_fwd(...)
    
    # Convert to evaluator format
    result = convert_to_evaluator_input(out, tgt_batch, use_relative_repr=False)
    # result contains {'x': x, 'edges': edges}
"""

import torch
import numpy as np
from typing import Dict, Union
from torch_geometric.data import Batch


def compute_relative_representation(p: torch.Tensor) -> torch.Tensor:
    """
    Compute relative representation from absolute joint positions.
    
    This converts absolute joint positions to:
    - Root node (index 0): linear velocity (position difference from previous frame)
      First frame's root velocity is set to 0
    - Other nodes: position relative to root node
    
    Args:
        p: Absolute joint positions [nFrame, nJ, 3]
        
    Returns:
        x: Relative representation [nFrame, nJ, 3]
    """
    nFrame, nJ, _ = p.shape
    x = torch.zeros_like(p)
    
    # Root node: linear velocity
    x[0, 0, :] = 0.0
    if nFrame > 1:
        x[1:, 0, :] = p[1:, 0, :] - p[:-1, 0, :]
    
    # Other nodes: position relative to root
    root_pos = p[:, 0:1, :]  # [nFrame, 1, 3]
    x[:, 1:, :] = p[:, 1:, :] - root_pos
    
    return x


def convert_to_evaluator_input(
    out: Dict,
    tgt_batch: Batch,
    use_relative_repr: bool = False,
    return_tensor: bool = False,
) -> Dict[str, Union[np.ndarray, torch.Tensor]]:
    """
    Convert out_post_fwd output to evaluator input format.
    
    Args:
        out: Output dict from out_post_fwd, must contain 'p' key
        tgt_batch: Target skeleton graph batch (for extracting edges)
        use_relative_repr: If True, convert to relative representation
        return_tensor: If True, return torch.Tensor; otherwise numpy array
        
    Returns:
        Dict containing:
            - 'x': Joint positions [nFrame, nJ, 3]
            - 'edges': Edge connectivity [nE, 2]
    """
    assert 'p' in out, "Output dict must contain 'p' (joint positions)"
    
    # Get joint positions from out_post_fwd result
    p = out['p']  # [nFrame, nJ, 3] or [nFrame, nB, nJ, 3]
    
    # Handle batched case - take first sample
    if p.dim() > 3:
        p = p[:, 0, :, :]  # [nFrame, nJ, 3]
    
    # Convert to target format
    if use_relative_repr:
        x = compute_relative_representation(p)
    else:
        x = p
    
    # Extract edges: edge_index is [2, nE], transpose to [nE, 2]
    edges = tgt_batch.edge_index.cpu().numpy().T.astype(np.int64)
    
    # Prepare result
    if return_tensor:
        result = {
            'x': x,
            'edges': torch.from_numpy(edges).to(x.device),
        }
    else:
        result = {
            'x': x.detach().cpu().numpy().astype(np.float32),
            'edges': edges,
        }
    
    return result


__all__ = [
    'convert_to_evaluator_input',
    'compute_relative_representation',
]
