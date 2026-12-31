"""Count and measure particles in one TEM image with SAM 2.
Change the three values below, then run:  python measure_particles.py
"""
import csv
import numpy as np

IMAGE = "my_tem_image.png"
NM_PER_PIXEL = 0.50      # from your scale bar: length in nm / length in pixels
MIN_NM, MAX_NM = 20, 1000  # size range that makes sense for your sample


def measure(masks, nm_per_pixel, min_nm, max_nm):
    """Return the diameter (nm) of every whole particle. Each particle is counted once."""
    found = []
    for m in masks:
        s = np.asarray(m["segmentation"], dtype=bool)
        d = 2 * np.sqrt(s.sum() / np.pi) * nm_per_pixel
        if min_nm <= d <= max_nm:
            found.append((float(d), s))
    found.sort(key=lambda x: x[0], reverse=True)  # largest first

    diameters = []
    covered = None
    for d, s in found:
        if covered is None:
            covered = np.zeros_like(s)
        if (s & covered).sum() > 0.5 * s.sum():
            continue  # a part of a larger particle, for example its core
        covered |= s
        if s[0].any() or s[-1].any() or s[:, 0].any() or s[:, -1].any():
            continue  # cut by the image edge
        diameters.append(d)
    return diameters


def find_masks(path):
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                       "checkpoints/sam2.1_hiera_large.pt", device=device)
    image = np.array(Image.open(path).convert("RGB"))
    return SAM2AutomaticMaskGenerator(model).generate(image)


if __name__ == "__main__":
    d = measure(find_masks(IMAGE), NM_PER_PIXEL, MIN_NM, MAX_NM)
    with open("particles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["particle", "diameter_nm"])
        w.writerows([i + 1, round(x, 1)] for i, x in enumerate(d))
    if d:
        print(f"{len(d)} particles, median {np.median(d):.0f} nm")
    else:
        print("No particles found. Check the scale and the size range.")
