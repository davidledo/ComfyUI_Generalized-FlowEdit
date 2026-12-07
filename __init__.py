"""ComfyUI-DiT-FlowEdit: FlowEdit nodes for flow-matching DiTs.

Implements inversion-free image editing as described in
"FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models"
(Kulikov et al., 2412.08629), structured after logtd's ComfyUI-Fluxtapoz and
ComfyUI-HunyuanLoom FlowEdit nodes. Works with any rectified-flow model in
ComfyUI that forwards ``transformer_options`` through its blocks.
"""

from .nodes.flowedit_advanced import DiTFlowEditSamplerAdvancedNode
from .nodes.flowedit_nodes import (
    DiTFlowEditGuiderCFGNode,
    DiTFlowEditGuiderNode,
    DiTFlowEditSamplerNode,
)
from .nodes.model_pred_nodes import DiTFlowEditReverseModelPredNode


NODE_CLASS_MAPPINGS = {
    "DiTFlowEditReverseModelPred": DiTFlowEditReverseModelPredNode,
    "DiTFlowEditGuider": DiTFlowEditGuiderNode,
    "DiTFlowEditGuiderCFG": DiTFlowEditGuiderCFGNode,
    "DiTFlowEditSampler": DiTFlowEditSamplerNode,
    "DiTFlowEditSamplerAdvanced": DiTFlowEditSamplerAdvancedNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DiTFlowEditReverseModelPred": "DiT-FlowEdit Reverse Model Pred",
    "DiTFlowEditGuider": "DiT-FlowEdit Guider",
    "DiTFlowEditGuiderCFG": "DiT-FlowEdit Guider CFG",
    "DiTFlowEditSampler": "DiT-FlowEdit Sampler",
    "DiTFlowEditSamplerAdvanced": "DiT-FlowEdit Sampler (Advanced)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
