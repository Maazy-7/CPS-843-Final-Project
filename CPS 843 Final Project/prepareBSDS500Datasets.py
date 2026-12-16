# Convert individual BSDS500 human boundary annotations to lossless PNG images.
import argparse
from pathlib import Path
import cv2
import numpy as np
from scipy.io import loadmat

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path, help="BSDS500/data directory containing images and groundTruth")
args = parser.parse_args()

for split in ("val", "test"):
    source = args.root / "groundTruth" / split
    destination = args.root / "ground_truth" / split
    destination.mkdir(parents=True, exist_ok=True)
    files = sorted(source.glob("*.mat"))
    if not files:
        raise RuntimeError(f"No MATLAB annotations in {source}")
    count = 0
    for path in files:
        annotations = loadmat(path, simplify_cells=True)["groundTruth"]
        if isinstance(annotations, dict):
            annotations = [annotations]
        for i, annotation in enumerate(np.asarray(annotations, dtype=object).ravel()):
            boundary = annotation["Boundaries"]
            if hasattr(boundary, "toarray"):
                boundary = boundary.toarray()
            mask = (np.asarray(boundary) != 0).astype(np.uint8) * 255
            output = destination / f"{path.stem}_{i}.png"
            if not cv2.imwrite(str(output), mask):
                raise RuntimeError(f"Cannot write {output}")
            count += 1
    print(f"{split}: {len(files)} images, {count} boundary maps")
