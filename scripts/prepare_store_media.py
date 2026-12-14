"""Reuse measured v3 costs for a reduced-tier trial with its own execution reference."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from check_store_execution import _ANSI
from store_reference import check_calibration, compare, read_profile

from kvcompass_ascend.config import Config, strict_json

RECEIPT = "media-reference.json"
_SIZE = re.compile(r"\bock\.mmc\.local_service\.(hbm|dram)\.size\s+is\s+([^,;\s]+)")


def read_allocations(path):
    """Return aligned MemCache (HBM, DRAM) bytes, excluding max.* and requested sizes."""
    values = {"hbm": set(), "dram": set()}
    with Path(path).open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if ".size" not in line:
                continue
            for name, value in _SIZE.findall(_ANSI.sub("", line)):
                if not re.fullmatch("[0-9]+", value):
                    raise ValueError(f"invalid MemCache {name} byte allocation")
                values[name].add(int(value))
    for name, sizes in values.items():
        if len(sizes) != 1:
            raise ValueError(f"missing or inconsistent MemCache {name} allocation")
    return next(iter(values["hbm"])), next(iter(values["dram"]))


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(work, reference, output):
    """Only rebind pool capacity. The actual ranks must still pass normal runtime checks."""
    work, reference, output = Path(work), Path(reference), Path(output)
    if output.is_symlink() or output.resolve() == work.resolve() or (work / RECEIPT).exists():
        raise ValueError("use an original calibration and a separate output directory")
    active = work / "active.json"
    bootstrap = work / "bootstrap" / "vllm.log"
    source = active.read_bytes()
    original = read_profile(bootstrap)
    check_calibration(original, active)
    cfg = Config.load(active)
    if not (cfg.ssd_enabled and cfg.engine_state_offload and cfg.affinity_enabled):
        raise ValueError("expected an active three-tier calibration")
    target = read_profile(reference)
    # read_profile requires one consistent, strictly positive pool size.
    compare(dict(original, pool_blocks=target["pool_blocks"]), target)
    derived = source
    if original["pool_blocks"] != target["pool_blocks"]:
        data = strict_json(source.decode("utf-8"))
        data["engine_contract"]["pool_blocks"] = target["pool_blocks"]
        derived = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()

    receipt = dict(
        schema="store-media-reference-v1",
        recalibrated=False,
        source_active_sha256=hashlib.sha256(source).hexdigest(),
        source_bootstrap_sha256=_digest(bootstrap),
        reference_sha256=_digest(reference),
        derived_active_sha256=hashlib.sha256(derived).hexdigest(),
        source_pool_blocks=original["pool_blocks"],
        pool_blocks=target["pool_blocks"],
    )
    manifest = (json.dumps(receipt, indent=2) + "\n").encode()
    log = Path("bootstrap/vllm.log")
    if output.exists() and any(output.iterdir()):
        if not (
            (output / RECEIPT).is_file()
            and (output / RECEIPT).read_bytes() == manifest
            and (output / "active.json").is_file()
            and (output / "active.json").read_bytes() == derived
            and (output / log).is_file()
            and _digest(output / log) == receipt["reference_sha256"]
        ):
            raise ValueError("output differs from the requested inputs; use a new directory")
        return receipt

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        (stage / log.parent).mkdir()
        shutil.copyfile(reference, stage / log)
        if _digest(stage / log) != receipt["reference_sha256"]:
            raise ValueError("reference changed while copying")
        (stage / "active.json").write_bytes(derived)
        check_calibration(target, stage / "active.json")
        (stage / RECEIPT).write_bytes(manifest)
        stage.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="original v3 calibration directory")
    parser.add_argument("--reference", type=Path, required=True, help="same-mode offonly deploy.log")
    parser.add_argument("--output", type=Path, required=True, help="separate trial directory")
    args = parser.parse_args()
    try:
        receipt = prepare(args.work, args.reference, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
