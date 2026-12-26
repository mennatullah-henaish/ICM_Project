# Image Coding for Machines: Compressing for a Frozen Vision Model

CSE681 — Advanced Digital Image and Video Processing · Solo project · Mennatullah Hesham Mohammed

Most images are now analysed by neural networks, but codecs spend their bits to keep pixel error low.
This project tests whether a codec can spend its bits where an object detector needs them,
following the feature-preserving rate–distortion optimization of
Fernández-Menduiña, Pavez and Ortega (arXiv:2504.02216).

I built a small block-DCT codec for the luma channel in which every 8×8 block chooses its
quantization step by minimizing `D + λ·R`:

- **SSE-RDO**: `D` is the squared pixel error (baseline).
- **Jacobian-RDO**: `D = ||G·ε||² + τ·||ε||²`, where `G` is a sketched Jacobian of the detector's
  region proposal network (8 random ±1 rows), computed once per image from the original.

Everything is evaluated with a frozen Faster R-CNN (MobileNetV3-Large FPN, torchvision) on COCO val2017,
as detection mAP against luma bits per pixel.

## Main results (all 5000 COCO val2017 images)

| Method | mAP @ 0.5 bpp | mAP @ 1.0 bpp | BD-rate vs SSE-RDO, bases 16–64 | BD-rate vs SSE-RDO, all rates |
|---|---|---|---|---|
| No compression | 0.328 | 0.328 | — | — |
| JPEG (real file size) | 0.281 | 0.313 | not comparable | not comparable |
| Fixed step | 0.249 | 0.302 | — | −12.1% |
| SSE-RDO | 0.234 | 0.287 | 0 (reference) | 0 (reference) |
| Jacobian-RDO, τ = 1 | 0.238 | 0.293 | −5.4% | −0.9% |
| Jacobian-RDO, τ = 4 | 0.236 | 0.290 | −3.6% | −0.6% |

mAP at 0.5 and 1.0 bpp is interpolated linearly between measured points. Negative BD-rate = fewer bits
for the same mAP.

- Jacobian-RDO needs about 4–5% fewer bits than SSE-RDO at medium and high rates (about 0.24–1.25 bpp),
  but loses slightly below about 0.15 bpp, where its first-order approximation is least accurate.
- The codec with one fixed step was better for the detector than both RDO versions.
- The uncompressed mAP (0.328) matches the box mAP that torchvision reports for this detector on
  COCO val2017 (32.8).

## Repository contents

| Path | Contents |
|---|---|
| `notebooks/01_detector_baseline.ipynb` | All experiments on a fixed 200-image subset, step by step, with explanations |
| `src/run_all.py` | Runs every method on all 5000 images (or the 200-image subset) in one pass, with resume |
| `results/` | 200-image results: curves, BD-rates, ablation of τ, and all figures |
| `results_subset/summary.csv` | 200-image results from `run_all.py` (check that it matches the notebook) |
| `results_full/summary.csv` | Results on all 5000 images |
| `report/` | Milestone reports (proposal, progress report, final report) |

## How to reproduce

1. Create the environment (Python 3.11), install PyTorch from pytorch.org (CPU or CUDA build), then
   `pip install -r requirements.txt`.
2. Download COCO val2017 images and the 2017 annotations from https://cocodataset.org/#download and unzip
   them into `data/`, so that `data/val2017/` and `data/annotations/instances_val2017.json` exist.
3. Either open the notebook and run the cells in order (200 images, laptop CPU), or run:
   ```
   python src/run_all.py --subset   # 200 images
   python src/run_all.py            # all 5000 images; a GPU is recommended
   ```
   The detector weights are downloaded by torchvision on first use.

## Notes and limitations

- Only the luma channel is compressed; chroma is kept from the original and not counted in the rate.
- The rate of my codec is an entropy estimate (ideal adaptive code length), not a real bitstream,
  so it cannot be compared directly with JPEG file sizes.
- The 200-image subset gave a different ranking of τ = 1 and τ = 4 than the full set, so small
  differences between settings should not be over-read.
- COCO images are used for academic research under the COCO terms of use.
