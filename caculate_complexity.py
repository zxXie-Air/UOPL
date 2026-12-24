"""UOPL B4.1, batch 1, 512x512 RGB. fvcore counts one MAC as one FLOP.

Only supported operators and the attention handlers below contribute to FLOPs.
"""
import argparse
import math
import warnings
from collections import Counter
from pathlib import Path

import cv2
import torch
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape

from _bootstrap import PROJECT_ROOT
from detectron2.modeling import build_model
from uopl.config import build_cfg

RUN = PROJECT_ROOT / "outputs" / (
    "dino_semantic_r50_scale_bidir_stable_area_aspect_bs16_iter20000_"
    "hvflip_joint1000_warmup500_steps10k15k_from_coco_seed42"
)
IMAGE = PROJECT_ROOT / "data/MaomingPond/images/val/F49F026024__000001.png"


def msda_flops(inputs, outputs):
    # Four bilinear interpolation MACs and one weighted accumulation per sample.
    channels = get_shape(inputs[0])[-1]
    batch, queries, heads, levels, points, _ = get_shape(inputs[3])
    return Counter(ms_deform_attn=5 * batch * queries * heads * levels * points * channels)


def sdpa_flops(inputs, outputs):
    q, k, v = map(get_shape, inputs[:3])
    return Counter(sdpa=math.prod(q[:-2]) * q[-2] * k[-2] * (q[-1] + v[-1]))


def mha_flops(inputs, outputs):
    q, k, v = map(get_shape, inputs[:3])
    assert q == k == v
    batch, length, dim = q
    return Counter(mha=batch * length * dim * (4 * dim + 2 * length))


class JointPrediction(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        output = self.model([dict(image=image[0], height=512, width=512)])[0]
        instances = output["instances"]
        return instances.pred_boxes.tensor, instances.scores, output["semantic"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=RUN / "config.yaml")
    parser.add_argument("--weights", type=Path, default=RUN / "model_best_joint_3000.pth")
    parser.add_argument("--image", type=Path, default=IMAGE)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()

    cfg = build_cfg(str(args.config))
    model = build_model(cfg)
    model.load_state_dict(torch.load(args.weights, map_location="cpu")["model"], strict=True)
    params = sum(p.numel() for p in model.parameters())
    raw = cv2.imread(str(args.image))
    if raw is None or raw.shape != (512, 512, 3) or cfg.INPUT.FORMAT != "RGB":
        raise ValueError("Expected a 512x512 image and an RGB model configuration")
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).float().to(model.device)

    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="torch.meshgrid:.*")
        analysis = FlopCountAnalysis(JointPrediction(model).eval(), image)
        analysis.tracer_warnings("none").uncalled_modules_warnings(False).unsupported_ops_warnings(False)
        analysis.set_op_handle("prim::PythonOp.MSDeformAttnFunction", msda_flops)
        analysis.set_op_handle("aten::scaled_dot_product_attention", sdpa_flops)
        analysis.set_op_handle("aten::_native_multi_head_attention", mha_flops)
        flops = analysis.total()

    print(f"Params: {params / 1e6:.6f} M")
    print(f"FLOPs:  {flops / 1e9:.6f} G")
    if args.details:
        print("FLOPs by operator:", dict(analysis.by_operator()))
        print("Excluded operator calls:", dict(analysis.unsupported_ops()))


if __name__ == "__main__":
    main()
