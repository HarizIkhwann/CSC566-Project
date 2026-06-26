"""
create_test_split.py
────────────────────
Carves out a hold-out test set from the existing val/ directory.

Current layout:  dataset/train/  (~80 %)   dataset/val/  (~20 %)
After script:    dataset/train/  (~80 %)   dataset/val/  (~10 %)   dataset/test/  (~10 %)

Strategy
────────
- Takes exactly 50 % of each class in val/ and MOVES those files to test/.
- Uses a fixed random seed so the split is reproducible.
- Never touches the train/ directory.
- Prints a before/after summary table.
"""

import os
import random
import shutil

# ── Config ──────────────────────────────────────────────────────────────────────
VAL_DIR   = "dataset/val"
TEST_DIR  = "dataset/test"
SPLIT     = 0.50        # fraction of val/ to move into test/
SEED      = 42

random.seed(SEED)

print("=" * 60)
print("  Test Split Creator")
print(f"  Moving {SPLIT*100:.0f}% of each val/ class -> test/")
print("=" * 60)

# -- Safety check ----------------------------------------------------------------
if os.path.exists(TEST_DIR) and any(
    os.listdir(os.path.join(TEST_DIR, d))
    for d in os.listdir(TEST_DIR)
    if os.path.isdir(os.path.join(TEST_DIR, d))
):
    print("\nWARNING: test/ already contains files. Aborting to avoid duplicating data.")
    print("   Delete or empty the test/ directory first if you want to re-run.\n")
    raise SystemExit(1)

# -- Per-class split --------------------------------------------------------------
classes = sorted(
    d for d in os.listdir(VAL_DIR)
    if os.path.isdir(os.path.join(VAL_DIR, d))
)

print(f"\n{'Class':<20} {'Val before':>10} {'Moved to test':>14} {'Val after':>10}")
print("-" * 58)

total_moved = 0

for cls in classes:
    src_dir  = os.path.join(VAL_DIR,  cls)
    dst_dir  = os.path.join(TEST_DIR, cls)
    os.makedirs(dst_dir, exist_ok=True)

    files = sorted(os.listdir(src_dir))   # sort for determinism
    random.shuffle(files)

    n_move = round(len(files) * SPLIT)
    to_move = files[:n_move]

    for fname in to_move:
        shutil.move(
            os.path.join(src_dir, fname),
            os.path.join(dst_dir, fname)
        )

    val_after = len(files) - n_move
    total_moved += n_move
    print(f"{cls:<20} {len(files):>10} {n_move:>14} {val_after:>10}")

print("-" * 58)
print(f"\nDone. {total_moved} images moved to {TEST_DIR}/")
print(f"   Seed used: {SEED}  (re-run with same seed for identical split)\n")
