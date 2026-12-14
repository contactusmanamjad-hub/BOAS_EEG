"""Verify the integrity of released publication artifacts."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parents[1] / "results"
entries = (root / "SHA256SUMS").read_text().splitlines()

for entry in entries:
    expected, name = entry.split(maxsplit=1)
    path = root / name
    if not path.is_file():
        raise SystemExit(f"Missing file: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Checksum mismatch: {name}")

print(f"PASS: {len(entries)} publication artifacts verified.")
