"""Regenerate solver.tar.gz from two unpacked, pinned upstream trees."""

import gzip
import hashlib
import io
import re
import sys
import tarfile
from pathlib import Path

here = Path(__file__).resolve().parent
pm, stim = map(Path, sys.argv[1:])
roots = {"pymatching": pm / "src", "stim": stim / "src"}
for project, root in [("PyMatching", pm), ("Stim", stim)]:
    (here / f"LICENSE-{project}").write_bytes((root / "LICENSE").read_bytes())

# Only these two circuit functions are referenced by the Stim DEM implementation.
circuit = stim / "src/stim/circuit"
helpers = (
    b"// Extracted from Stim circuit.cc and circuit_instruction.cc for this build.\n"
)
for name, first, last in [("circuit", 981, 988), ("circuit_instruction", 357, 376)]:
    lines = (circuit / f"{name}.cc").read_bytes().splitlines(keepends=True)
    helpers += b"".join(lines[:14] + lines[first - 1 : last])

files = {"stim/circuit/dem_helpers.cc": helpers}
pending = [
    (here / "solver.cc").read_bytes(),
    (here / "stim.h").read_bytes(),
    b'#include "pymatching/sparse_blossom/search/search_graph.cc"',
]
while pending:
    for raw in re.findall(
        rb'^#include "((?:pymatching|stim)/[^"]+)"', pending.pop(), re.M
    ):
        path = raw.decode()
        if path not in files:
            files[path] = (roots[path.split("/")[0]] / path).read_bytes()
            pending.append(files[path])

archive = here / "solver.tar.gz"
with (
    archive.open("wb") as output,
    gzip.GzipFile(
        filename="", mode="wb", fileobj=output, mtime=0, compresslevel=9
    ) as compressed,
    tarfile.open(fileobj=compressed, mode="w") as tar,
):
    for path, data in sorted(files.items()):
        entry = tarfile.TarInfo(path)
        entry.size = len(data)
        tar.addfile(entry, io.BytesIO(data))
print(hashlib.sha256(archive.read_bytes()).hexdigest())
