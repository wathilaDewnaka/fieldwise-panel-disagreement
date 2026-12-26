"""Network-predicted level, step 1 (needs the saved weights): one CPU forward pass of the
seed-42 LIDC-IDRI networks of P_emd and H_fld over each fold's test nodules, without
dropout sampling and without retraining. Each field's predicted five-level histogram
gives the level estimate (its mean). Writes paper/predictions/lidc_network_levels_s42.npz,
which network_level.py reads; the per-item file is released, the weights are not.

    NET_WEIGHTS=<run folder>/checkpoints python network_level_infer.py
"""
import json, sys, numpy as np, torch
from pathlib import Path
from torch.utils.data import DataLoader
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import os
from field_disagreement import build_model, model_input_spec
from backend.domains.adapter import PatchDataset
from backend.notebooks.shared.evaluate import predict_full
torch.set_num_threads(8)
RUN = Path(os.environ.get("NET_WEIGHTS", ROOT / "data/weights/lidc_seed42"))
DATA = ROOT / "data/processed/lidc_report"
out = {}
for arm, width in (("H_fld", 42), ("P_emd", 35)):
    for k in range(5):
        r = json.loads((RUN / f"resnet50_{arm}_fold{k}.result.json").read_text())
        files = r["test_files"]
        size, norm = model_input_spec("resnet50")
        ds = PatchDataset(DATA, files, train=False, img_size=size, normalize=norm,
                          shift_frac=0.2, shift_seed=0)
        dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        m = build_model("resnet50", pretrained=False, feat_stage="layer3", opinion_head=True, n_ratings=5,
                        dispersion_head=width)
        sd = torch.load(RUN / f"resnet50_{arm}_fold{k}.best.pt", map_location="cpu")
        # the saved weights hold layer3 as `feature_layer`; this network keeps it as cnn.6
        sd = {("cnn.6." + kk[len("feature_layer."):] if kk.startswith("feature_layer.") else kk): v for kk, v in sd.items()}
        m.load_state_dict(sd)
        m.eval()
        p = predict_full(m, dl, "cpu", 0, 42)
        D = np.asarray(p["dispersion"], float)
        logits = D[:, -35:].reshape(-1, 7, 5)
        q = np.exp(logits - logits.max(-1, keepdims=True)); q /= q.sum(-1, keepdims=True)
        lvl = (q * np.arange(1, 6)).sum(-1)
        sd = np.sqrt((q * (np.arange(1, 6) - lvl[..., None]) ** 2).sum(-1))
        stored = np.asarray(r["test_panel_disp_fields"], float)
        mine = D[:, :7] if arm == "H_fld" else sd
        c = np.mean([np.corrcoef(mine[:, j], stored[:, j])[0, 1] for j in range(7)])
        print(arm, k, len(files), "match r=%.6f maxabs=%.2e" % (c, np.abs(mine - stored).max()),
              "auc-prob match", np.abs(np.asarray(p["probs"]).ravel() - np.asarray(r["test_probs"])).max(), flush=True)
        out[f"{arm}_{k}_files"] = np.array(files)
        out[f"{arm}_{k}_level"] = lvl
        out[f"{arm}_{k}_sd"] = sd
        out[f"{arm}_{k}_disp"] = D[:, :7] if arm == "H_fld" else sd
np.savez(ROOT / "paper/predictions/lidc_network_levels_s42.npz", **out)
