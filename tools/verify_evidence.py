"""Reconstruct the archived S31 runs in a temporary folder, without a device."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    archive = ROOT / "evidence"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("hard", "soft"):
            for ext in (".json", ".elf.json", ".time", ".uart"):
                shutil.copyfile(archive / (name + ext), work / (name + ext))
        for case in "ABC":
            filename = f"host-{case}.pinn"
            shutil.copyfile(archive / filename, work / filename)
        subprocess.run([sys.executable, str(ROOT / "s31-bench/check.py"), tmp], check=True)
        for p in work.glob("*.pinn"):
            if p.read_bytes() != (archive / p.name).read_bytes():
                raise ValueError(f"PIN1 mismatch in {p.name}")
        if (work / "curves.csv").read_text() != (archive / "curves.csv").read_text():
            raise ValueError("Checkpoint mismatch")
        stored = json.loads((archive / "summary.json").read_text())
        result = json.loads((work / "summary.json").read_text())
        for case in "ABC":
            comp = result["comparison"][case]
            if not all(comp[k] for k in ("same_weights", "same_checkpoints", "host_same")):
                raise ValueError(f"Mismatch in {case}")
        if stored["comparison"] != result["comparison"]:
            raise ValueError("Summary mismatch")
        print("Verified 6 board runs and 3 host models. No serial port opened.")


if __name__ == "__main__":
    main()
