import time
import numpy as np
from src.stage import setup, WORK, write
from src.descriptors import extended


def main():
    train, val = setup()
    start = time.perf_counter()
    for name, (images, _) in (("val", val), ("train", train)):
        cache = WORK / f"{name}_extended.npy"
        if cache.exists():
            continue
        rows = []
        for i in range(0, len(images), 64):
            rows.append(extended(images[i:i+64]))
            if i % 2048 == 0:
                print(name, i, rows[0].shape)
        temp = WORK / "descriptor_partial.npy"
        np.save(temp, np.vstack(rows))
        temp.replace(cache)
    write(WORK / "descriptors.json", {"elapsed": time.perf_counter() - start})


if __name__ == "__main__":
    main()
