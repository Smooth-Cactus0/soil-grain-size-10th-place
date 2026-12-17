"""Peek into downloaded external zips on hades: python3 ext_peek.py <dir> [n]"""
import sys
import zipfile
from pathlib import Path

d = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
for z in sorted(d.glob("*.zip")):
    try:
        zf = zipfile.ZipFile(z)
    except Exception as e:  # still downloading
        print(z.name, "not ready:", type(e).__name__)
        continue
    infos = [i for i in zf.infolist() if not i.is_dir()]
    print(f"{z.name}: {len(infos)} files, {sum(i.file_size for i in infos) / 1e6:.0f} MB")
    for i in infos[:n]:
        print("   ", i.filename, i.file_size)
