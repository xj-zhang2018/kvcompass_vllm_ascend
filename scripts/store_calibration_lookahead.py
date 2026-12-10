"""Keep identical MTP measurement prompts while limiting the external hit to the target prefix."""

import asyncio
import json
import time
from pathlib import Path

from store_calibration_pool import (
    STORE_KEY,
    StorePool,
    digest,
    expected_siblings,
    owned_keys,
    prefix_ownership,
    snapshot_with_epoch,
)

from kvcompass_ascend.config import Config
from kvcompass_ascend.store_tiers import _key_batches


def fixture_guard(layout):
    """Extra matching tokens a 0.30 Full Attention group needs before the final logit."""
    alignment = layout["cache_geometry"]["hit_alignment_tokens"]
    eagle_ids = set(layout["eagle_full_group_ids"])
    return max(
        (min(alignment, g["block_size"]) for g in layout["groups"] if g["group_idx"] in eagle_ids),
        default=0,
    )


def prepare_lookahead(config_path, tokens_path, manifest_path, rank, hit_tokens):
    cfg = Config.load(config_path)
    tokens = json.loads(Path(tokens_path).read_text())
    seed = json.loads(Path(manifest_path).read_text())
    prefix, tail = seed["keys"], seed["tail_keys"]
    if (
        not cfg.engine_state_offload
        or cfg.ssd_enabled
        or not cfg.engine_contract
        or seed["schema"] != 1
        or seed["model"] != cfg.served_model
        or seed["config_sha256"] != cfg.fingerprint()
        or seed["rank"] != rank
        or not 0 <= rank < cfg.workers
        or seed["hit_tokens"] != hit_tokens
        or not 0 < hit_tokens < len(tokens)
        or seed["prompt_sha256"] != digest(tokens)
        or not prefix
        or prefix != sorted(set(prefix))
        or tail != sorted(set(tail))
        or set(prefix).intersection(tail)
        or seed["keys_sha256"] != digest(prefix)
        or seed["tail_keys_sha256"] != digest(tail)
        or seed["cold_seed_new_keys_sha256"] != digest(sorted(prefix + tail))
    ):
        raise ValueError(
            "need the original cold-seed manifest, exact prompt, rank and measurement configuration"
        )
    epoch, contract, nodes = asyncio.run(snapshot_with_epoch(cfg, rank))
    if epoch != seed["engine_epoch"] or contract != cfg.engine_contract:
        raise ValueError("the seed and the live EngineCore do not have the same epoch and layout")
    model, groups, ends = prefix_ownership(contract, nodes, tokens)
    if seed["store_model"] != model:
        raise ValueError("the physical store model differs from the seed")
    sealed_tail = set(tail)
    if expected_siblings(tail, contract["store_key_prefixes"]) != sealed_tail:
        raise ValueError("incomplete physical shard set in the seed tail")
    with StorePool() as pool:
        if seed["endpoint"] != pool.endpoint:
            raise ValueError("the seed belongs to another MetaService")
        # A seed proves these keys were absent before this fixture's first request.
        # A later request can write the very same guard pages again. Recheck their
        # group, native hash, depth and current namespace before each removal.
        deadline = time.monotonic() + 60
        quiet_since = time.monotonic()
        while time.monotonic() < deadline:
            present = pool.all_keys()
            ours = owned_keys(present, model, groups, ends)
            current_tail = {key for key in ours if ends[STORE_KEY.fullmatch(key)["hash"]] > hit_tokens}
            if current_tail != sealed_tail.intersection(present):
                raise ValueError("unproven or unexpected fixture tail; refusing to modify the external pool")
            if current_tail:
                # MemCache 1.3 RemoveKey removes all replicas of exactly the listed
                # physical keys. Nothing at or below the measured prefix is removed.
                for batch in _key_batches(sorted(current_tail)):
                    reply = pool.client.post(pool.base + "/memory/evict", json={"chunk_hashes": batch})
                    reply.raise_for_status()
                    if reply.json().get("status") != "success":
                        raise ValueError("MemCache failed to remove the fixture's guard pages")
                quiet_since = time.monotonic()
            elif not tail or time.monotonic() - quiet_since >= 2:
                return
            time.sleep(0.25)
    raise TimeoutError("fixture guard pages continued to reappear in the isolated pool")
