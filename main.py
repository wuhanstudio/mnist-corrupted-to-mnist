import struct
from pathlib import Path

import numpy as np

mnist_c_root = Path("mnist_c")
output_root = Path("mnist_c_output")

def save_mnist_images(filename, images):
    """
    images: (N, H, W), uint8
    """
    images = images.astype(np.uint8)
    N, H, W = images.shape
    with open(filename, "wb") as f:
        f.write(struct.pack(">IIII", 2051, N, H, W))
        f.write(images.tobytes())


def save_mnist_labels(filename, labels):
    """
    labels: (N,), uint8
    """
    labels = labels.astype(np.uint8)
    N = labels.shape[0]
    with open(filename, "wb") as f:
        f.write(struct.pack(">II", 2049, N))
        f.write(labels.tobytes())

for corruption_dir in sorted(mnist_c_root.iterdir()):
    if not corruption_dir.is_dir():
        continue

    train_images_path = corruption_dir / "train_images.npy"
    train_labels_path = corruption_dir / "train_labels.npy"

    test_images_path = corruption_dir / "test_images.npy"
    test_labels_path = corruption_dir / "test_labels.npy"

    # Training data
    if not train_images_path.exists() or not train_labels_path.exists():
        print(f"Skipping {corruption_dir.name} (missing files)")
        continue

    images = np.load(train_images_path)   # (N, 28, 28), uint8
    images = np.squeeze(images, axis=-1)

    labels = np.load(train_labels_path)   # (N,), uint8

    print(
        f"{corruption_dir.name} (train): "
        f"images {images.shape}, "
        f"labels {labels.shape}"
    )

    out_dir = output_root / corruption_dir.name
    out_dir.mkdir(exist_ok=True)

    save_mnist_images(
        out_dir / f"{corruption_dir.name}-train-images-idx3-ubyte",
        images
    )
    save_mnist_labels(
        out_dir / f"{corruption_dir.name}-train-labels-idx1-ubyte",
        labels
    )

    print(f"Saved {corruption_dir.name}")

    # Testing data
    if not test_images_path.exists() or not test_labels_path.exists():
        print(f"Skipping {corruption_dir.name} (missing files)")
        continue

    images = np.load(test_images_path)   # (N, 28, 28), uint8
    images = np.squeeze(images, axis=-1)

    labels = np.load(test_labels_path)   # (N,), uint8

    print(
        f"{corruption_dir.name} (test): "
        f"images {images.shape}, "
        f"labels {labels.shape}"
    )

    save_mnist_images(
        out_dir / f"{corruption_dir.name}-t10k-images-idx3-ubyte",
        images
    )
    save_mnist_labels(
        out_dir / f"{corruption_dir.name}-t10k-labels-idx1-ubyte",
        labels
    )
    print(f"Saved {corruption_dir.name}")
