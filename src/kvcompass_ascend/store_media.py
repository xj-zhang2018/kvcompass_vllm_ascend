"""Restrict physical media while keeping the 0.30 Store observation protocol.

The existing ssd_enabled bit negotiates a *wire format*, including MTP
lookahead, not the physical placement of every key. Unset means the original
three-tier implementation, with no new config, RPC fields or policy.
"""

import hashlib
import json
import os
import re
from pathlib import Path

MODE_ENV = "KVCOMPASS_STORE_MEDIA_MODE"
DIGEST_ENV = "KVCOMPASS_STORE_MEDIA_SHA256"
LOCAL = "local-hbm"
SHM = "host-shm"
SHM_FULL = "host-shm-ssd"
LEGACY = ("hbm", "hbm-dram")
BUSINESS = (LOCAL, SHM, SHM_FULL)
REDUCED = (*LEGACY, *BUSINESS)
DRAM_16 = 16 * 1024**3
FULL = "hbm-dram-ssd"


def _size(value):
    match = re.fullmatch(r"(\d+)\s*(B|KB|MB|GB|TB)?", value.upper())
    if not match:
        raise ValueError("invalid MemCache allocation size")
    return int(match[1]) * 1024 ** ("B", "KB", "MB", "GB", "TB").index(match[2] or "B")


def pool_config(path, mode):
    """Read only the embedded-pool settings. Do not source the config or alter the pool."""
    if mode == LOCAL:
        # No pool, no backend, no external evidence. Never open an inherited MMC file.
        return business_fields(LOCAL)
    if mode not in (*REDUCED, FULL):
        raise ValueError("unknown store media mode")
    prefix = "ock.mmc.local_service."
    names = ("hbm.size", "dram.size", "max.hbm.size", "max.dram.size", "storage.enabled", "protocol")
    values = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            key, sep, value = line.partition("#")[0].partition("=")
            key = key.strip()
            name = key.removeprefix(prefix)
            if not sep or not key.startswith(prefix) or name not in names:
                continue
            if name in values:
                raise ValueError(f"duplicate MemCache setting: {name}")
            values[name] = value.strip()
    if mode in (SHM, SHM_FULL):
        if values.get("protocol") != "host_shm":
            raise ValueError("host-shm requires host_shm")
    elif values.get("protocol") != "device_rdma":
        raise ValueError("expected the verified MemCache device_rdma protocol")
    storage = values.get("storage.enabled", "").lower()
    if storage != ("true" if mode in (FULL, SHM_FULL) else "false"):
        raise ValueError(f"storage.enabled missing or inconsistent with {mode}")
    sizes = {}
    for medium in ("hbm", "dram"):
        name = medium + ".size"
        if name not in values and not (mode in (FULL, SHM, SHM_FULL) and medium == "hbm"):
            raise ValueError(f"missing {name} for {mode}")
        size = _size(values.get(name, "0"))
        maximum = _size(values.get("max." + name, str(size)))
        if maximum != size:
            raise ValueError(f"require a fixed {name} and matching max.{name}")
        sizes[medium + "_bytes"] = size
    if mode in (SHM, SHM_FULL):
        if sizes != {"hbm_bytes": 0, "dram_bytes": DRAM_16}:
            raise ValueError("host-shm requires 16 GiB DRAM and no MemCache HBM")
        return business_fields(mode)
    if (sizes["hbm_bytes"] > 0) != (mode != FULL) or (sizes["dram_bytes"] > 0) != (mode != "hbm"):
        raise ValueError(f"MemCache hbm.size or dram.size inconsistent with {mode}")
    # Fingerprint only the selected pool parameters, not private addresses or credentials.
    fields = dict(
        mode=mode, **sizes, storage=storage == "true", media=int(mode == FULL), protocol=values["protocol"]
    )
    return dict(fields, config_sha256=receipt_digest(fields))


def receipt_digest(fields):
    """Bind the same pool parameters on both arms, independent of the trial label."""
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def business_fields(mode):
    if mode not in BUSINESS:
        raise ValueError("not a local-hbm or host-shm business profile")
    fields = dict(
        mode=mode,
        hbm_bytes=0,
        dram_bytes=0 if mode == LOCAL else DRAM_16,
        storage=mode == SHM_FULL,
        media=None if mode == LOCAL else 0,
        protocol="none" if mode == LOCAL else "host_shm",
    )
    return dict(fields, config_sha256=receipt_digest(fields))


def validate_business_fields(fields):
    expected = business_fields(fields.get("mode"))
    for key, value in expected.items():
        if key not in fields or type(fields[key]) is not type(value) or fields[key] != value:
            raise ValueError("inconsistent business media field: " + key)


def media_scope():
    """Bind both API and EngineCore to the launcher's independently checked pool."""
    mode, digest = os.getenv(MODE_ENV), os.getenv(DIGEST_ENV)
    if mode is None and digest is None:
        return {}
    if mode not in REDUCED or not digest:
        raise ValueError("invalid reduced Store mode or missing physical configuration receipt")
    if (
        pool_config(None if mode == LOCAL else os.environ["MMC_LOCAL_CONFIG_PATH"], mode)["config_sha256"]
        != digest
    ):
        raise ValueError("physical store configuration changed since launch")
    return dict(store_media_mode=mode, store_media_config_sha256=digest)


def allowed_media(scope):
    if not scope or scope["store_media_mode"] == SHM_FULL:
        return frozenset(("GPU", "CPU", "SSD"))
    return frozenset(("GPU", "CPU") if scope["store_media_mode"] in ("hbm-dram", SHM) else ("GPU",))
