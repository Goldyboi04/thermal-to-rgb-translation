import os
import shutil
from sklearn.model_selection import train_test_split

KAIST_ROOT = "C:/Users/dhruv/OneDrive/Documents/TtoRGB/kaist"
OUTPUT_ROOT = "C:/Users/dhruv/OneDrive/Documents/TtoRGB/dataset"

paths = {
    "rgb_train": os.path.join(OUTPUT_ROOT, "train", "rgb"),
    "thermal_train": os.path.join(OUTPUT_ROOT, "train", "thermal"),
    "rgb_test": os.path.join(OUTPUT_ROOT, "test", "rgb"),
    "thermal_test": os.path.join(OUTPUT_ROOT, "test", "thermal")
}

for p in paths.values():
    os.makedirs(p, exist_ok=True)

pairs = []

for set_dir in sorted(os.listdir(KAIST_ROOT)):
    set_path = os.path.join(KAIST_ROOT, set_dir)
    if not os.path.isdir(set_path):
        continue

    for seq in sorted(os.listdir(set_path)):
        seq_path = os.path.join(set_path, seq)
        vis = os.path.join(seq_path, "visible")
        lwir = os.path.join(seq_path, "lwir")

        if not os.path.exists(vis) or not os.path.exists(lwir):
            continue

        for fname in sorted(os.listdir(vis)):
            if os.path.exists(os.path.join(lwir, fname)):
                pairs.append((
                    os.path.join(vis, fname),
                    os.path.join(lwir, fname)
                ))

print("Total aligned pairs:", len(pairs))

pairs = pairs[:5000]

train_pairs, test_pairs = train_test_split(
    pairs, test_size=0.2, random_state=42
)

def copy_pairs(pairs, rgb_dst, thermal_dst, start_idx):
    for i, (rgb, thermal) in enumerate(pairs):
        name = f"{start_idx + i:06d}.png"
        shutil.copy(rgb, os.path.join(rgb_dst, name))
        shutil.copy(thermal, os.path.join(thermal_dst, name))

copy_pairs(train_pairs, paths["rgb_train"], paths["thermal_train"], 0)
copy_pairs(test_pairs, paths["rgb_test"], paths["thermal_test"], len(train_pairs))
