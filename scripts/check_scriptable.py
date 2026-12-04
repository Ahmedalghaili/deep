"""Verify which candidate backbones survive torch.jit.script + save/load and match eager outputs."""
import sys, os, time, io, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from dr.models import build_model

names = sys.argv[1:] or ["resnet50", "densenet121", "efficientnet_b3", "tf_efficientnetv2_s",
                         "convnext_tiny", "convnext_small", "swin_tiny_patch4_window7_224"]
res = {}
for n in names:
    try:
        m = build_model({"backbone": n, "head": "ce"}, pretrained=False).eval()
        m.tta = 2
        x = torch.randn(2, 3, 512, 512)
        with torch.no_grad():
            ref = m(x)
            s = torch.jit.script(m); buf = io.BytesIO(); torch.jit.save(s, buf); buf.seek(0)
            out = torch.jit.load(buf)(x)
        err = (ref - out).abs().max().item()
        res[n] = {"ok": err < 1e-3, "max_abs_diff": err, "params_M": sum(p.numel() for p in m.parameters()) / 1e6}
    except Exception as e:
        res[n] = {"ok": False, "error": str(e).splitlines()[0][:200]}
    print(n, res[n], flush=True)
