"""Exports the weights of a timm CoAtNet network for Pretraining/ConvertTimm.wls.

    python Pretraining/ExportTimm.py coatnet_0_rw_224.sw_in1k runs/timm

Needs PyTorch, timm and h5py. Writes <out>/<model>.h5 holding every tensor of the network's
state dict under its timm name, the ImageNet class names, and a reference: a fixed random
input and the logits timm computes for it, which the converted network must reproduce.
"""
import json
import os
import sys

import h5py
import numpy as np
import timm
import torch
from timm.data import ImageNetInfo


def class_names():
    """Short ImageNet-1k class names, made unique where two classes share one."""
    info = ImageNetInfo()
    names = [info.index_to_description(i).split(",")[0] for i in range(1000)]
    names[134], names[517] = "crane (bird)", "crane (machine)"
    names[639] = "tank suit"   # 638 and 639 are both "maillot"
    assert len(set(names)) == 1000
    return names


def main(name, out):
    model = timm.create_model(name, pretrained=True).eval()
    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name + ".h5")
    with h5py.File(path, "w") as f:
        for key, value in model.state_dict().items():
            if value.dtype.is_floating_point:   # leaves out num_batches_tracked
                f.create_dataset("weights/" + key, data=value.float().numpy())
        f.create_dataset("reference/input", data=x.numpy())
        f.create_dataset("reference/logits", data=logits.numpy())
        f.attrs["model"] = name
        f.attrs["classes"] = json.dumps(class_names())
        f.attrs["config"] = json.dumps({k: v for k, v in model.pretrained_cfg.items() if isinstance(v, (str, int, float, tuple, list))})
        f.attrs["timm"] = timm.__version__
    print(path, sum(p.numel() for p in model.parameters()), "parameters")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
