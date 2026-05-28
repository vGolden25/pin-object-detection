import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fix():
    nested = ROOT / "runs" / "detect" / "runs"
    if not nested.exists():
        print("✅  No nested runs folder found — nothing to fix.")
        return

    print(f"Found nested runs folder: {nested}")

    # Move any weight files from the nested location to the correct place
    for best in nested.rglob("best.pt"):
        # e.g.  runs/detect/runs/detect/waste_v1/weights/best.pt
        # we want runs/detect/waste_v1/weights/best.pt
        # Strip the leading "runs/detect/" from the relative path inside nested
        rel = best.relative_to(nested / "detect")  # waste_v1/weights/best.pt
        dest = ROOT / "runs" / "detect" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(best, dest)
            print(f"  Moved: {best.relative_to(ROOT)}  →  {dest.relative_to(ROOT)}")
        else:
            print(f"  Already exists at correct location: {dest.relative_to(ROOT)}")

    # Remove the nested folder
    shutil.rmtree(nested)
    print(f"\n✅  Removed nested folder: {nested.relative_to(ROOT)}")
    print(f"   Weights are now at:  runs/detect/waste_v1/weights/")


if __name__ == "__main__":
    fix()
