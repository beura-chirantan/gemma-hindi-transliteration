"""Verify the two released PEFT files and extract only those files."""

import argparse
import hashlib
import zipfile
from pathlib import Path

DIGESTS = {
    "adapter_model.safetensors": "1ed50f27b275f4bfe84491ca001550bcaa132ad45336cabf90c5dbdecf267a29",
    "adapter_config.json": "4419b52f4c720e4ae0a46af1bf681b0ee251ac0dad7d230d5065323afc9ae96b",
}


def extract(archive, destination):
    with zipfile.ZipFile(archive) as z:
        blobs = {name: z.read("selected/" + name) for name in DIGESTS}
    for name, blob in blobs.items():
        if hashlib.sha256(blob).hexdigest() != DIGESTS[name]:
            raise ValueError(f"Unexpected adapter release file: {name}")
        path = destination / name
        if path.exists() and path.read_bytes() != blob:
            raise FileExistsError(path)
    destination.mkdir(exist_ok=True, parents=True)
    for name, blob in blobs.items():
        (destination / name).write_bytes(blob)
    print("Verified fine-tuned adapter at", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("weights/selected"))
    args = parser.parse_args()
    extract(args.archive, args.destination)
