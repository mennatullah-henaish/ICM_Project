"""
Run every method of the project on COCO val2017 in one pass, on a GPU if one is available.

For each image: compute its Jacobian once, encode it with every method and every level,
run the frozen detector on each decoded version, and keep only the boxes and the bpp.
Progress is saved every N images, so a stopped run continues where it left off.

Usage (from the project folder, with the icm environment active):
    python src/run_all.py --subset          # 200-image check: must match the notebook
    python src/run_all.py                   # all 5000 images
Results: results_full/summary.csv (or results_subset/summary.csv)
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch, torchvision
from PIL import Image
from scipy.fft import dctn, idctn
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import io

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IMG_DIR = DATA / "val2017"
ANN = DATA / "annotations" / "instances_val2017.json"

JPEG_Q = [10, 20, 30, 50, 70, 90]
BASES = [16, 32, 48, 64, 96, 128, 192]
CAND = np.array([0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0])   # same 7 candidates as the notebook
N_S = 8                                                    # sketch size
TAUS = [1.0, 4.0]                                          # Jacobian-RDO settings to run

# every configuration that is run on every image: (method, parameter)
CONFIGS = ([("original", 0)] + [("jpeg", q) for q in JPEG_Q] + [("fixed", s) for s in BASES]
           + [("sse_rdo", s) for s in BASES]
           + [(f"jac_rdo_tau{t:g}", s) for t in TAUS for s in BASES])

# ---------------------------------------------------------------- codec (same as the notebook)
def to_blocks(y):
    h, w = y.shape
    H, W = -(-h // 8) * 8, -(-w // 8) * 8
    yp = np.pad(y, ((0, H - h), (0, W - w)), mode="edge")
    return yp.reshape(H // 8, 8, W // 8, 8).swapaxes(1, 2), (h, w)

def from_blocks(blocks, shape):
    h, w = shape
    R, C = blocks.shape[:2]
    return blocks.swapaxes(1, 2).reshape(R * 8, C * 8)[:h, :w]

def entropy_bits(q):
    bits = 0.0
    for k in range(q.shape[1]):
        _, counts = np.unique(q[:, k], return_counts=True)
        bits += -(counts * np.log2(counts / counts.sum())).sum()
    return bits

def block_bits(q):
    N = q.shape[0]
    bits = np.zeros(N)
    for k in range(64):
        _, inv, counts = np.unique(q[:, k], return_inverse=True, return_counts=True)
        bits += -np.log2(counts[inv] / N)
    return bits

def codec_fixed(y, step):
    blocks, shape = to_blocks(y - 128.0)
    C = dctn(blocks, axes=(2, 3), norm="ortho")
    q = np.round(C / step)
    rec = idctn(q * step, axes=(2, 3), norm="ortho")
    y_hat = np.clip(from_blocks(rec, shape) + 128, 0, 255)
    return y_hat, entropy_bits(q.reshape(-1, 64)) / (shape[0] * shape[1])

def codec_rdo(y, base_step, G=None, tau=0.0):
    """G=None: SSE-RDO. Otherwise Jacobian-RDO with D = ||G err||^2 + tau*SSE."""
    blocks, shape = to_blocks(y - 128.0)
    R_, C_ = blocks.shape[:2]
    C = dctn(blocks, axes=(2, 3), norm="ortho").reshape(-1, 64)
    N = C.shape[0]
    lam = 0.115 * (1 + tau) * base_step ** 2 if G is not None else 0.115 * base_step ** 2
    D = np.zeros((len(CAND), N)); R = np.zeros((len(CAND), N)); REC = np.zeros((len(CAND), N, 64))
    for j, f in enumerate(CAND):
        s = base_step * f
        q = np.round(C / s)
        REC[j] = q * s
        err = C - REC[j]
        sse = (err ** 2).sum(axis=1)
        if G is None:
            D[j] = sse
        else:
            D[j] = (np.einsum("nsk,nk->ns", G, err) ** 2).sum(axis=1) + tau * sse
        R[j] = block_bits(q)
    choice = np.argmin(D + lam * R, axis=0)
    idx = np.arange(N)
    rec = REC[choice, idx].reshape(R_, C_, 8, 8)
    _, counts = np.unique(choice, return_counts=True)
    bits = R[choice, idx].sum() - (counts * np.log2(counts / N)).sum()
    y_hat = np.clip(from_blocks(idctn(rec, axes=(2, 3), norm="ortho"), shape) + 128, 0, 255)
    return y_hat, bits / (shape[0] * shape[1])

def jpeg_luma(y_img, quality):
    buf = io.BytesIO()
    y_img.save(buf, format="JPEG", quality=quality)
    bpp = 8 * buf.getbuffer().nbytes / (y_img.width * y_img.height)
    buf.seek(0)
    return np.array(Image.open(buf).convert("L"), dtype=np.float64), bpp

# ---------------------------------------------------------------- detector and Jacobian
def sketched_G(model, device, y, cb, cr, seed=0):
    """Sketched RPN Jacobian per 8x8 block in the DCT domain, normalised: (N, n_s, 64)."""
    yt = torch.tensor(y, dtype=torch.float32, device=device, requires_grad=True)
    cbt = torch.tensor(cb, dtype=torch.float32, device=device)
    crt = torch.tensor(cr, dtype=torch.float32, device=device)
    r = yt + 1.402 * (crt - 128)
    g = yt - 0.344136 * (cbt - 128) - 0.714136 * (crt - 128)
    b = yt + 1.772 * (cbt - 128)
    rgb = torch.stack([r, g, b]) / 255.0
    images, _ = model.transform([rgb])
    feats = model.backbone(images.tensors)
    objectness, deltas = model.rpn.head(list(feats.values()))
    outputs = objectness + deltas
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for k in range(N_S):
        total = 0
        for f in outputs:
            signs = (torch.randint(0, 2, f.shape, generator=gen).float() * 2 - 1).to(device)
            total = total + (signs * f).sum()
        grad, = torch.autograd.grad(total, yt, retain_graph=(k < N_S - 1))
        rows.append(grad.detach().cpu().numpy())
    Js = np.stack(rows)
    h, w = Js.shape[1:]
    H, W = -(-h // 8) * 8, -(-w // 8) * 8
    Jp = np.pad(Js, ((0, 0), (0, H - h), (0, W - w)))
    blocks = Jp.reshape(N_S, H // 8, 8, W // 8, 8).transpose(1, 3, 0, 2, 4)
    G = dctn(blocks, axes=(3, 4), norm="ortho").reshape(-1, N_S, 64)
    return G / np.sqrt(np.mean((G ** 2).sum(axis=1)))

@torch.no_grad()
def detect_batch(model, device, rgb_images, batch=8):
    """Run the detector on a list of PIL RGB images; return one (k, 6) array per image."""
    outs = []
    for i in range(0, len(rgb_images), batch):
        xs = [torchvision.transforms.functional.to_tensor(im).to(device) for im in rgb_images[i:i + batch]]
        for o in model(xs):
            b = o["boxes"].cpu().numpy()
            arr = np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1],
                                   o["scores"].cpu().numpy(), o["labels"].cpu().numpy()])
            outs.append(arr.astype(np.float32))
    return outs

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", action="store_true", help="only the 200 images of subset_ids.json")
    ap.add_argument("--save-every", type=int, default=100)
    args = ap.parse_args()

    out_dir = ROOT / ("results_subset" if args.subset else "results_full")
    out_dir.mkdir(exist_ok=True)
    ckpt = out_dir / "checkpoint.npz"

    coco = COCO(str(ANN))
    if args.subset:
        ids = json.load(open(ROOT / "results" / "subset_ids.json"))
    else:
        ids = sorted(coco.getImgIds())                       # all 5000 images

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| images:", len(ids), "| configurations:", len(CONFIGS))
    weights = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)                              # frozen: gradients only for the image

    # resume
    dets = {c: [] for c in CONFIGS}; bpps = {c: [] for c in CONFIGS}; times = {c: [] for c in CONFIGS}
    done = 0
    if ckpt.exists():
        z = np.load(ckpt, allow_pickle=True)
        dets, bpps, times, done = z["dets"].item(), z["bpps"].item(), z["times"].item(), int(z["done"])
        print("Resuming after", done, "images")

    t_start = time.time()
    for n in range(done, len(ids)):
        image_id = ids[n]
        info = coco.loadImgs(image_id)[0]
        img = Image.open(IMG_DIR / info["file_name"]).convert("RGB")
        y_img, cb_img, cr_img = img.convert("YCbCr").split()
        y = np.array(y_img, dtype=np.float64)
        cb, cr = np.array(cb_img, dtype=np.float64), np.array(cr_img, dtype=np.float64)

        t = time.time()
        G = sketched_G(model, device, y, cb, cr)
        jac_time = time.time() - t

        rgb_list = []
        for (method, p) in CONFIGS:
            t = time.time()
            if method == "original":
                rgb_list.append(img); bpp = 0.0
            else:
                if method == "jpeg":
                    y_hat, bpp = jpeg_luma(y_img, p)
                elif method == "fixed":
                    y_hat, bpp = codec_fixed(y, p)
                elif method == "sse_rdo":
                    y_hat, bpp = codec_rdo(y, p)
                else:
                    tau = float(method.split("tau")[1])
                    y_hat, bpp = codec_rdo(y, p, G, tau)
                y_new = Image.fromarray(np.round(y_hat).astype(np.uint8), mode="L")
                rgb_list.append(Image.merge("YCbCr", (y_new, cb_img, cr_img)).convert("RGB"))
            bpps[(method, p)].append(bpp)
            times[(method, p)].append(time.time() - t + (jac_time if method.startswith("jac") else 0.0))

        for (method, p), arr in zip(CONFIGS, detect_batch(model, device, rgb_list)):
            dets[(method, p)].append(np.column_stack([np.full(len(arr), image_id, np.float32), arr]))

        if (n + 1) % args.save_every == 0 or n + 1 == len(ids):
            np.savez(ckpt, dets=np.array(dets, dtype=object), bpps=np.array(bpps, dtype=object),
                     times=np.array(times, dtype=object), done=n + 1)
            el = time.time() - t_start
            left = el / (n + 1 - done) * (len(ids) - n - 1)
            print(f"{n + 1}/{len(ids)} images | {el / 60:.0f} min so far | about {left / 60:.0f} min left")

    # evaluate every configuration on all images
    rows = []
    for (method, p) in CONFIGS:
        all_dets = np.concatenate(dets[(method, p)])
        ev = COCOeval(coco, coco.loadRes(all_dets), "bbox")
        ev.params.imgIds = ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
        rows.append({"method": method, "param": p, "bpp": round(float(np.mean(bpps[(method, p)])), 3),
                     "mAP": round(ev.stats[0], 3), "AP50": round(ev.stats[1], 3),
                     "AP_small": round(ev.stats[3], 3), "AP_medium": round(ev.stats[4], 3),
                     "AP_large": round(ev.stats[5], 3),
                     "s_per_img": round(float(np.mean(times[(method, p)])), 3)})
        print(rows[-1])
    import csv
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("Saved", out_dir / "summary.csv")

if __name__ == "__main__":
    main()
