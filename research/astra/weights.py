"""Run from the project root with numpy. No model code is executed."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
root = out.parents[1]
result = {}


def read(i):
    (p,) = (root / f"traces/run{i}").glob("patch-*/*/vae/patch.safetensors")
    man = json.loads((p.parent / "manifest.json").read_text())
    m = json.loads((p.parents[1] / "manifest.json").read_text())
    assert m["tree"] == man["tree"]
    arr = {}
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        H = json.loads(f.read(n))
    for a in man["tensors"]:
        k = a["name"]
        h = H[k]
        assert a["dtype"] == h["dtype"] == "F32" and h["shape"] == a["shape"]
        v = np.memmap(
            p, "<f4", "r", offset=n + 8 + h["data_offsets"][0], shape=tuple(a["shape"])
        )
        assert sha256(v).hexdigest() == a["sha256"]
        arr[k] = v
    assert len(H) - 1 == len(arr) == 194
    for name, h in m["result_hashes"].items():
        x = arr[name.removeprefix("vae.")]
        bits = x.view("<u4")
        # Exact bfloat16 representation of finite F32, round to nearest even.
        b = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
        check = sha256(f"bfloat16|{tuple(x.shape)}|".encode())
        check.update(b)
        assert h == "sha256:" + check.hexdigest(), name
    result[i] = {
        "manifest": str(p.parent.relative_to(root)),
        "tracked": len(m["result_hashes"]),
        "verified": len(arr),
        "values": sum(x.size for x in arr.values()),
    }
    return arr


d, e, f = map(read, [3, 4, 5])
for name, A, B in [("3_to_4", d, e), ("4_to_5", e, f)]:
    outrows = {}
    for k, v in A.items():
        w = B[k]
        if np.array_equal(v, w):
            continue
        x = w - v
        row = {
            "shape": list(x.shape),
            "changed": int((x != 0).sum()),
            "temporal_counts": (x != 0).sum((0, 1, 3, 4)).tolist(),
            "relative_frobenius": float(np.linalg.norm(x) / np.linalg.norm(v)),
        }
        if name == "4_to_5":
            assert not x[:, :, :2].any()
            M = x[:, :, 2].reshape(len(x), -1).astype(float)
            lam = np.linalg.eigvalsh(M @ M.T)[::-1].clip(0)
            cum = np.cumsum(lam) / lam.sum()
            row.update(
                first=float(cum[0]),
                r90=int(np.searchsorted(cum, 0.9) + 1),
                r99=int(np.searchsorted(cum, 0.99) + 1),
            )
            if k == "encoder.conv_out.weight":
                Q = f["quant_conv.weight"][:16, :, 0, 0, 0].astype(float)
                R = np.linalg.pinv(Q) @ Q
                row["fraction_sq_in_mean_subspace"] = float(
                    1 - ((M - R @ M) ** 2).sum() / (M**2).sum()
                )
                for label, t in [("4", v), ("5", w)]:
                    F = t[:, :, 2].reshape(len(t), -1).astype(float)
                    row["whole_" + label + "_fraction_sq_in_mean_subspace"] = float(
                        1 - ((F - R @ F) ** 2).sum() / (F**2).sum()
                    )
                row["quant_rank"] = int(np.linalg.matrix_rank(Q))
        outrows[k] = row
    result[name] = outrows
    print(name, sum(r["changed"] for r in outrows.values()))
    for k, x in outrows.items():
        print(
            k,
            x["temporal_counts"],
            round(x["relative_frobenius"], 5),
            x.get("r90"),
            x.get("r99"),
            x.get("fraction_sq_in_mean_subspace"),
        )
print(result[3], result[4], result[5])
(out / "weights.json").write_text(json.dumps(result, indent=2) + "\n")
