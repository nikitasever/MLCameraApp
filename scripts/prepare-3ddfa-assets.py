#!/usr/bin/env python3
"""
Download official cleardusk/3DDFA_V2 (MIT) weights & BFM v3 configs and compile
compact, ready-to-bundle Android assets inside android/app/src/main/assets/:
  1. mb1_120x120.onnx     (~13.0 MB) — MobileNetV1 62-dim 3DMM regressor (FP32, opset 13)
  2. bfm_v3_compact.bin   (~12.4 MB) — 38,365-vertex / 76,073-triangle BFM v3 basis
                                       (int16 per-column quantized shape/exp bases,
                                        outward CCW triangles, ordered outer & mouth loops)

Run automatically in CI before Gradle assembleRelease, or manually on a dev machine.
"""

import math
import os
import pickle
import struct
import sys
import urllib.request
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

REPO_RAW = "https://raw.githubusercontent.com/cleardusk/3DDFA_V2/master"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(ROOT_DIR, "android", "app", "src", "main", "assets")
CACHE_DIR = os.path.join(ROOT_DIR, ".cache", "3ddfa_v2")


# Exact MobileNetV1 architecture from cleardusk/3DDFA_V2/models/mobilenet_v1.py
class DepthWiseBlock(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1):
        super().__init__()
        inplanes, planes = int(inplanes), int(planes)
        self.conv_dw = nn.Conv2d(
            inplanes, inplanes, kernel_size=3, padding=1, stride=stride, groups=inplanes, bias=False
        )
        self.bn_dw = nn.BatchNorm2d(inplanes)
        self.conv_sep = nn.Conv2d(inplanes, planes, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_sep = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn_dw(self.conv_dw(x)))
        out = self.relu(self.bn_sep(self.conv_sep(out)))
        return out


class MobileNetV1(nn.Module):
    def __init__(self, widen_factor: float = 1.0, num_classes: int = 62):
        super().__init__()
        w = widen_factor
        self.conv1 = nn.Conv2d(3, int(32 * w), kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(int(32 * w))
        self.relu = nn.ReLU(inplace=True)

        self.dw2_1 = DepthWiseBlock(32 * w, 64 * w)
        self.dw2_2 = DepthWiseBlock(64 * w, 128 * w, stride=2)
        self.dw3_1 = DepthWiseBlock(128 * w, 128 * w)
        self.dw3_2 = DepthWiseBlock(128 * w, 256 * w, stride=2)
        self.dw4_1 = DepthWiseBlock(256 * w, 256 * w)
        self.dw4_2 = DepthWiseBlock(256 * w, 512 * w, stride=2)
        self.dw5_1 = DepthWiseBlock(512 * w, 512 * w)
        self.dw5_2 = DepthWiseBlock(512 * w, 512 * w)
        self.dw5_3 = DepthWiseBlock(512 * w, 512 * w)
        self.dw5_4 = DepthWiseBlock(512 * w, 512 * w)
        self.dw5_5 = DepthWiseBlock(512 * w, 512 * w)
        self.dw5_6 = DepthWiseBlock(512 * w, 1024 * w, stride=2)
        self.dw6 = DepthWiseBlock(1024 * w, 1024 * w)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(int(1024 * w), num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dw2_1(x)
        x = self.dw2_2(x)
        x = self.dw3_1(x)
        x = self.dw3_2(x)
        x = self.dw4_1(x)
        x = self.dw4_2(x)
        x = self.dw5_1(x)
        x = self.dw5_2(x)
        x = self.dw5_3(x)
        x = self.dw5_4(x)
        x = self.dw5_5(x)
        x = self.dw5_6(x)
        x = self.dw6(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def download_file(rel_path: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    dst = os.path.join(CACHE_DIR, os.path.basename(rel_path))
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"[cache] {os.path.basename(rel_path)} ({os.path.getsize(dst):,} B)")
        return dst
    url = f"{REPO_RAW}/{rel_path}"
    print(f"[download] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "MLCameraApp-CI/1.0"})
    tmp = dst + ".tmp"
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dst)
    print(f"[saved] {dst} ({os.path.getsize(dst):,} B)")
    return dst


def export_onnx(pth_path: str, onnx_out: str) -> None:
    model = MobileNetV1(widen_factor=1.0, num_classes=62)
    try:
        ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(pth_path, map_location="cpu")
    state_dict = ckpt["state_dict"]
    model_dict = model.state_dict()
    loaded = 0
    for k, v in state_dict.items():
        kc = k.replace("module.", "")
        if kc in model_dict:
            model_dict[kc] = v
            loaded += 1
        if kc in ("fc_param.bias", "fc_param.weight"):
            model_dict[kc.replace("_param", "")] = v
            loaded += 1
    assert loaded >= 130, f"Unexpectedly few weights loaded: {loaded}"
    model.load_state_dict(model_dict)
    model.eval()

    dummy = torch.zeros(1, 3, 120, 120, dtype=torch.float32)
    with torch.no_grad():
        ref_out = model(dummy).numpy()

    export_kwargs = dict(
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        do_constant_folding=True,
    )
    # Force legacy TorchScript exporter on PyTorch >=2.6 so a single self-contained .onnx is written
    try:
        torch.onnx.export(model, (dummy,), onnx_out, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy,), onnx_out, **export_kwargs)

    # Verify with onnxruntime if installed
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_out, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(ref_out - ort_out)))
        print(f"[verify] ONNX OK: {os.path.getsize(onnx_out):,} B, max_diff={max_diff:.2e}")
        assert max_diff < 1e-3, f"ONNX output mismatch: {max_diff}"
    except ImportError:
        print(f"[onnx] Exported {onnx_out} ({os.path.getsize(onnx_out):,} B)")


def extract_boundary_loops(tris_outward: np.ndarray, u_xyz: np.ndarray):
    """Extract ordered outer perimeter loop (579v) and mouth loop (78v) from outward CCW triangles."""
    half_edges = set()
    for a, b, c in tris_outward:
        ai, bi, ci = int(a), int(b), int(c)
        half_edges.add((ai, bi))
        half_edges.add((bi, ci))
        half_edges.add((ci, ai))

    b_next = {}
    for u_v, v_v in half_edges:
        if (v_v, u_v) not in half_edges:
            b_next[u_v] = v_v

    visited = set()
    loops = []
    for start in list(b_next.keys()):
        if start in visited:
            continue
        loop = []
        cur = start
        while cur not in visited:
            visited.add(cur)
            loop.append(cur)
            cur = b_next[cur]
        assert cur == start, f"Boundary loop not closed (len={len(loop)})"
        loops.append(loop)

    loops.sort(key=len, reverse=True)
    assert len(loops) >= 2, f"Expected outer + mouth loops, got {len(loops)}"

    outer = loops[0]
    mouth = loops[1]

    # Rotate outer loop so index 0 is top-center forehead (highest Y near X=0)
    top_idx = max(range(len(outer)), key=lambda i: float(u_xyz[outer[i], 1]) - 0.5 * abs(float(u_xyz[outer[i], 0])))
    outer = outer[top_idx:] + outer[:top_idx]

    # Verify outer loop direction: looking from +Z (front), index increases toward -X (left temple)
    # Check angle of outer[10] vs outer[0]: X should become negative (left side of face)
    if u_xyz[outer[15], 0] > u_xyz[outer[0], 0]:
        outer = [outer[0]] + list(reversed(outer[1:]))

    return np.array(outer, dtype=np.uint16), np.array(mouth, dtype=np.uint16)


def build_bfm_compact(bfm_pkl: str, tri_pkl: str, param_pkl: str, bin_out: str) -> None:
    with open(bfm_pkl, "rb") as f:
        bfm = pickle.load(f, encoding="latin1")
    with open(tri_pkl, "rb") as f:
        tri_raw = pickle.load(f, encoding="latin1")
    with open(param_pkl, "rb") as f:
        pms = pickle.load(f, encoding="latin1")

    u = np.asarray(bfm["u"], dtype=np.float32).reshape(-1)  # 115095
    w_shp = np.asarray(bfm["w_shp"], dtype=np.float32)[:, :40]  # (115095, 40)
    w_exp = np.asarray(bfm["w_exp"], dtype=np.float32)[:, :10]  # (115095, 10)
    kps_raw = np.asarray(bfm["keypoints"], dtype=np.int64).reshape(-1)
    keypoints = (kps_raw[0::3] // 3).astype(np.uint16)  # 68 vertex indices
    assert len(keypoints) == 68

    num_verts = u.shape[0] // 3
    assert num_verts == 38365, f"Unexpected num_verts={num_verts}"

    # tri_raw has shape (3, 76073); transpose to (76073, 3) and swap (b, c) for outward CCW winding
    tri = np.asarray(tri_raw, dtype=np.int32)
    if tri.shape[0] == 3:
        tri = tri.T
    tri = np.ascontiguousarray(tri[:, [0, 2, 1]], dtype=np.uint16)
    num_tris = tri.shape[0]
    assert num_tris == 76073, f"Unexpected num_tris={num_tris}"

    u_xyz = u.reshape(num_verts, 3)
    # Verify outward winding on sample triangles
    center = u_xyz.mean(axis=0)
    sample = tri[::20]
    v0 = u_xyz[sample[:, 0]]
    v1 = u_xyz[sample[:, 1]]
    v2 = u_xyz[sample[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    outward = np.sum(normals * ((v0 + v1 + v2) / 3.0 - center), axis=1)
    outward_ratio = float(np.mean(outward > 0))
    print(f"[bfm] outward winding ratio: {outward_ratio:.3f}")
    assert outward_ratio > 0.90, f"Winding check failed: {outward_ratio}"

    outer_loop, mouth_loop = extract_boundary_loops(tri, u_xyz)
    print(f"[bfm] loops: outer={len(outer_loop)}, mouth={len(mouth_loop)}")

    param_mean = np.asarray(pms["mean"], dtype=np.float32).reshape(62)
    param_std = np.asarray(pms["std"], dtype=np.float32).reshape(62)

    # Quantize w_shp and w_exp per column into int16 (column-major layout [dim, numVerts*3])
    def quantize_cols(mat: np.ndarray):
        mat_t = np.ascontiguousarray(mat.T, dtype=np.float32)  # (K, 115095)
        max_abs = np.max(np.abs(mat_t), axis=1).astype(np.float32)
        scales = np.where(max_abs > 1e-12, max_abs / 32767.0, 1.0).astype(np.float32)
        q = np.clip(np.round(mat_t / scales[:, None]), -32767, 32767).astype(np.int16)
        return scales, q

    w_shp_scales, w_shp_q = quantize_cols(w_shp)
    w_exp_scales, w_exp_q = quantize_cols(w_exp)

    with open(bin_out, "wb") as f:
        # Header (32 bytes)
        f.write(b"BFM3")
        f.write(
            struct.pack(
                "<7I",
                1,  # version
                num_verts,
                num_tris,
                40,  # shapeDim
                10,  # expDim
                len(outer_loop),
                len(mouth_loop),
            )
        )
        f.write(param_mean.astype("<f4").tobytes())
        f.write(param_std.astype("<f4").tobytes())
        f.write(u.astype("<f4").tobytes())
        f.write(w_shp_scales.astype("<f4").tobytes())
        f.write(w_shp_q.astype("<i2").tobytes())
        f.write(w_exp_scales.astype("<f4").tobytes())
        f.write(w_exp_q.astype("<i2").tobytes())
        f.write(tri.astype("<u2").tobytes())
        f.write(outer_loop.astype("<u2").tobytes())
        f.write(mouth_loop.astype("<u2").tobytes())
        f.write(keypoints.astype("<u2").tobytes())

    print(f"[bfm] Wrote {bin_out} ({os.path.getsize(bin_out):,} B)")


def main() -> int:
    os.makedirs(ASSETS_DIR, exist_ok=True)
    onnx_out = os.path.join(ASSETS_DIR, "mb1_120x120.onnx")
    bfm_out = os.path.join(ASSETS_DIR, "bfm_v3_compact.bin")

    if os.path.exists(onnx_out) and os.path.getsize(onnx_out) > 1_000_000 and \
       os.path.exists(bfm_out) and os.path.getsize(bfm_out) > 5_000_000 and \
       "--force" not in sys.argv:
        print("[skip] 3DDFA-V2 assets already present.")
        return 0

    pth_fp = download_file("weights/mb1_120x120.pth")
    bfm_fp = download_file("configs/bfm_noneck_v3.pkl")
    tri_fp = download_file("configs/tri.pkl")
    param_fp = download_file("configs/param_mean_std_62d_120x120.pkl")

    export_onnx(pth_fp, onnx_out)
    build_bfm_compact(bfm_fp, tri_fp, param_fp, bfm_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
