"""Explicit configuration, independent of Ascend's process environment."""

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


def finite_number(value, name, *, minimum=0, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (positive and value == minimum):
        raise ValueError(f"{name} outside its permitted range")


def positive_int(value, name, *, maximum=None):
    if type(value) is not int or value <= 0 or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be a positive integer within bounds")


def strict_json(text):
    def reject(value):
        raise ValueError(f"non-finite JSON number: {value}")

    return json.loads(text, parse_constant=reject)


@dataclass
class Config:
    upstream: str = "http://127.0.0.1:8811"
    served_model: str = "qwen3.8"
    namespace: str = "qwen3.5-9b:weights-v1:tp2:default-kv:text"
    workers: int = 4
    event_base_port: int = 5557
    replay_base_port: int = 6557
    event_host: str = "127.0.0.1"
    topic: str = "kvcompass"
    # Empty until actual engine cache groups have been identified on the server.
    group_modes: dict[int, str] = field(default_factory=dict)
    cuts: list[int] = field(default_factory=lambda: [256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    # fixed reproduces paper levels; observed also indexes verified checkpoint endpoints.
    cut_mode: str = "fixed"
    affinity_enabled: bool = False
    cpu_enabled: bool = False
    index_backend: str = "exact"
    original_root: str | None = None
    native_build_dir: str | None = None
    index_capacity: int = 65536
    max_nodes_per_rank: int = 131072
    # Verified single-host state snapshots; legacy PUB remains an explicit compatibility mode.
    engine_state_enabled: bool = True
    engine_state_offload: bool = False  # AscendStore async offload; external medium evidence is opt-in.
    engine_state_host: str = "127.0.0.1"
    engine_state_base_port: int = 7557
    engine_state_period_s: float = 0.1
    engine_state_timeout_s: float = 2.0
    engine_contract: dict | None = None
    native_filter_bits: int = 0
    hbm_load_mode: str = "off"
    hbm_load_model: dict | None = None
    # Reclaim metadata after verified stream inactivity, not a periodic directory reset.
    metadata_ttl_s: float = 120.0
    event_ttl_s: float = 5.0
    metrics_period_s: float = 0.1
    metrics_ttl_s: float = 2.0
    beta_ms_per_token: list[float] = field(default_factory=lambda: [0.1] * 4)
    gamma_ms_per_token: float = 0.0  # DRAM to HBM, ms per token
    network_ms: list[float] = field(default_factory=lambda: [0.0] * 4)
    queue_ms_per_request: float = 10.0
    running_ms_per_request: float = 1.0
    # Experimental API-local legacy workload proxy; phase counts remain physical.
    prefill_reservation_release: str = "first_token"
    load_model: str = "legacy"
    phase_load_model: dict | None = None
    # Experimental admission for the API-local legacy policy; native owns fallback.
    affinity_admission_enabled: bool = False
    # None keeps only relative-reuse admission, without a request-count cutoff.
    affinity_max_inflight_skew: int | None = 2
    # Opt-in V7: compare with the actual native choice and preserve its KV-pressure preference.
    affinity_native_pressure_guard: bool = False
    # Opt-in V8: require a positive unpriced single-request gain over the native choice.
    affinity_native_gain_guard: bool = False
    lambda_max: float = 8.0
    tau_ms: float = 100.0
    belief_alpha: float = 0.2
    policy: str = "kvcompass"
    request_timeout_s: float = 1800.0
    # Prompt shipping is an optional HBM extension; disabled in the baseline.
    migration_enabled: bool = False
    migration_hot_k: int = 3
    migration_window_s: float = 1.0
    migration_cooldown_s: float = 30.0
    migration_idle_s: float = 2.0
    migration_max_tokens: int = 8192
    ssd_enabled: bool = False
    ssd_gamma_ms_per_token: float = 0.0  # End-to-end SSD to HBM, including staging

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = strict_json(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("configuration must be a JSON object")
        modes = raw.get("group_modes", {})
        if not isinstance(modes, dict) or any(not isinstance(k, str) or not k.isdecimal() for k in modes):
            raise ValueError("group_modes keys must be nonnegative integer strings")
        raw["group_modes"] = {int(k): v for k, v in modes.items()}
        if len(raw["group_modes"]) != len(modes):
            raise ValueError("duplicate numeric group IDs")
        obj = cls(**raw)
        obj.validate()
        return obj

    def validate(self) -> None:
        from .load_model import validate_model

        positive_int(self.workers, "workers", maximum=16)
        for name in (
            "affinity_enabled",
            "cpu_enabled",
            "ssd_enabled",
            "migration_enabled",
            "engine_state_enabled",
            "engine_state_offload",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if not isinstance(self.namespace, str) or not self.namespace.strip():
            raise ValueError("namespace must be nonempty")
        if not isinstance(self.served_model, str) or not self.served_model.strip():
            raise ValueError("served_model must be nonempty")
        if self.engine_state_host not in ("127.0.0.1", "localhost"):
            raise ValueError("engine state protocol supports this host's loopback only")
        for name in ("event_base_port", "replay_base_port", "engine_state_base_port"):
            positive_int(getattr(self, name), name, maximum=65536 - self.workers)
        for name in ("index_capacity", "max_nodes_per_rank", "migration_hot_k", "migration_max_tokens"):
            positive_int(getattr(self, name), name)
        if type(self.native_filter_bits) is not int or self.native_filter_bits not in (0, 8, 12, 16, 24, 32):
            raise ValueError("native_filter_bits must be 0/8/12/16/24/32")
        if self.index_backend != "native" and self.native_filter_bits:
            raise ValueError("membership filter applies only to native")
        if self.ssd_enabled and not (
            self.cpu_enabled and self.engine_state_offload and self.index_backend == "exact"
        ):
            raise ValueError("SSD routing requires CPU routing, offload EngineState and the exact index")
        if self.engine_state_offload and (
            not self.engine_state_enabled
            or self.hbm_load_mode != "off"
            or self.hbm_load_model is not None
            or (self.cpu_enabled and not self.ssd_enabled)
            or self.migration_enabled
        ):
            raise ValueError(
                "offload EngineState requires engine_state_enabled and HBM progress off, with migration off; "
                "CPU routing requires tier-aware offload"
            )
        if self.engine_contract is not None:
            from .engine_state import validate_contract

            validate_contract(self.engine_contract, self)
        if self.hbm_load_mode not in ("off", "observe", "active"):
            raise ValueError("hbm_load_mode must be off/observe/active")
        if self.hbm_load_mode != "off" and (
            not self.engine_state_enabled
            or self.load_model != "legacy"
            or self.prefill_reservation_release != "first_token"
            or self.affinity_admission_enabled
            or self.policy != "kvcompass"
            or not self.affinity_enabled
            or self.cpu_enabled
            or self.migration_enabled
        ):
            raise ValueError(
                "HBM progress model requires verified engine state and first-token legacy baseline"
            )
        if self.hbm_load_model is not None or self.hbm_load_mode == "active":
            from .engine_load import validate_engine_model

            validate_engine_model(self)
        validate_model(self)
        if self.prefill_reservation_release not in ("first_token", "completion"):
            raise ValueError("prefill_reservation_release must be first_token or completion")
        if self.prefill_reservation_release == "completion" and (
            self.load_model != "legacy" or self.policy != "kvcompass"
        ):
            raise ValueError("completion reservation requires the legacy kvcompass policy")
        if type(self.affinity_admission_enabled) is not bool:
            raise ValueError("affinity_admission_enabled must be boolean")
        if type(self.affinity_native_pressure_guard) is not bool:
            raise ValueError("affinity_native_pressure_guard must be boolean")
        if type(self.affinity_native_gain_guard) is not bool:
            raise ValueError("affinity_native_gain_guard must be boolean")
        if self.affinity_native_gain_guard and (
            not self.affinity_admission_enabled
            or self.affinity_native_pressure_guard
            or self.affinity_max_inflight_skew is not None
            or self.prefill_reservation_release != "first_token"
        ):
            raise ValueError(
                "native gain guard requires admission on, skew null, first_token and pressure guard off"
            )
        if self.affinity_native_pressure_guard and (
            not self.affinity_admission_enabled
            or self.affinity_max_inflight_skew is not None
            or self.prefill_reservation_release != "first_token"
        ):
            raise ValueError("native pressure guard requires admission on, skew null and first_token release")
        if self.affinity_max_inflight_skew is not None and (
            type(self.affinity_max_inflight_skew) is not int or self.affinity_max_inflight_skew < 0
        ):
            raise ValueError("affinity_max_inflight_skew must be null or a nonnegative integer")
        if self.affinity_admission_enabled and (self.load_model != "legacy" or self.policy != "kvcompass"):
            raise ValueError("affinity admission currently requires the legacy kvcompass policy")
        if (
            not isinstance(self.cuts, list)
            or not self.cuts
            or any(type(c) is not int or c <= 0 for c in self.cuts)
            or self.cuts != sorted(set(self.cuts))
        ):
            raise ValueError("cuts must be positive, sorted, unique token lengths")
        if self.cut_mode not in ("fixed", "observed"):
            raise ValueError("cut_mode must be fixed or observed")
        if not isinstance(self.group_modes, dict) or any(
            type(g) is not int or g < 0 or m not in ("full", "checkpoint")
            for g, m in self.group_modes.items()
        ):
            raise ValueError("group_modes must map group IDs to full or checkpoint")
        if self.affinity_enabled and not self.group_modes:
            raise ValueError("identify every runtime cache group before enabling affinity")
        if self.index_backend not in ("exact", "native"):
            raise ValueError("index_backend must be exact or native")
        if self.policy not in (
            "internal",
            "kvcompass",
            "kvcompass_no_price",
            "kvcompass_no_belief",
            "round_robin",
            "least_load",
            "prefix_only",
        ):
            raise ValueError("unknown policy")
        for name in ("beta_ms_per_token", "network_ms"):
            values = getattr(self, name)
            if not isinstance(values, list) or len(values) != self.workers:
                raise ValueError(f"{name} needs one nonnegative finite value per worker")
            for value in values:
                finite_number(value, name)
        if min(self.beta_ms_per_token) <= 0:
            raise ValueError("beta and tau must be positive")
        if self.hbm_load_mode != "off" and len(set(self.beta_ms_per_token)) != 1:
            raise ValueError("HBM progress costs require the existing shared beta control")
        for name in (
            "event_ttl_s",
            "metadata_ttl_s",
            "metrics_ttl_s",
            "metrics_period_s",
            "request_timeout_s",
            "queue_ms_per_request",
            "index_capacity",
            "max_nodes_per_rank",
            "tau_ms",
            "engine_state_period_s",
            "engine_state_timeout_s",
            "migration_window_s",
            "migration_cooldown_s",
            "migration_idle_s",
        ):
            finite_number(getattr(self, name), name, positive=True)
        for name in ("running_ms_per_request", "gamma_ms_per_token", "lambda_max"):
            finite_number(getattr(self, name), name)
        finite_number(self.ssd_gamma_ms_per_token, "ssd_gamma_ms_per_token", positive=self.ssd_enabled)
        finite_number(self.belief_alpha, "belief_alpha", positive=True)
        if not math.isfinite(self.running_ms_per_request) or self.running_ms_per_request < 0:
            raise ValueError("running_ms_per_request must be finite and nonnegative")
        if not 0 < self.belief_alpha <= 1 or self.lambda_max < 0 or self.gamma_ms_per_token < 0:
            raise ValueError("invalid belief/capacity/reload parameters")
        if self.cpu_enabled and self.gamma_ms_per_token <= 0:
            raise ValueError("CPU tier requires a measured positive gamma_ms_per_token")
        if self.migration_enabled and not self.affinity_enabled:
            raise ValueError("migration requires verified cache discovery")
        if (
            not isinstance(self.upstream, str)
            or urlsplit(self.upstream).scheme not in ("http", "https")
            or not urlsplit(self.upstream).hostname
        ):
            raise ValueError("upstream must be an HTTP URL")

    def to_dict(self) -> dict:
        result = asdict(self)
        # Keep canonical fingerprints of existing first-token controls unchanged.
        if self.prefill_reservation_release == "first_token":
            result.pop("prefill_reservation_release")
        if not self.affinity_native_pressure_guard:
            result.pop("affinity_native_pressure_guard")
        if not self.affinity_native_gain_guard:
            result.pop("affinity_native_gain_guard")
        defaults = dict(
            engine_state_enabled=True,
            engine_state_offload=False,
            ssd_enabled=False,
            ssd_gamma_ms_per_token=0.0,
            engine_state_host="127.0.0.1",
            engine_state_base_port=7557,
            engine_state_period_s=0.1,
            engine_state_timeout_s=2.0,
            engine_contract=None,
            native_filter_bits=0,
            hbm_load_mode="off",
            hbm_load_model=None,
        )
        for name, value in defaults.items():
            if result[name] == value:
                result.pop(name)
        return result

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def latency_cuts(
    round_trip_ms: float, beta_ms: float, block_size: int, levels: int = 6, local_minimum: int = 256
) -> list[int]:
    """Offline region-pair cut construction; round upward to legal cache boundaries."""
    if beta_ms <= 0 or block_size <= 0 or levels <= 0 or round_trip_ms < 0:
        raise ValueError("invalid cut calibration")
    if round_trip_ms == 0:
        return sorted({math.ceil(local_minimum * 2**i / block_size) * block_size for i in range(levels)})
    first = math.ceil(round_trip_ms / beta_ms / block_size) * block_size
    return sorted({math.ceil(first * (1 + i / 2) / block_size) * block_size for i in range(levels)})


def with_shared_beta(cfg: Config) -> Config:
    """Single-factor experiment for homogeneous DP replicas, using existing measured priors."""
    cfg.validate()
    if not (
        cfg.load_model == "legacy"
        and cfg.phase_load_model is None
        and cfg.policy == "kvcompass"
        and cfg.index_backend == "exact"
        and cfg.hbm_load_mode == "off"
        and cfg.hbm_load_model is None
        and cfg.affinity_enabled
        and cfg.prefill_reservation_release == "first_token"
        and not cfg.affinity_admission_enabled
        and not cfg.cpu_enabled
        and not cfg.migration_enabled
    ):
        raise ValueError("shared beta requires a legacy exact V1 control with admission/CPU/migration off")
    candidate = copy.deepcopy(cfg)
    mean = math.fsum(cfg.beta_ms_per_token) / cfg.workers
    candidate.beta_ms_per_token = [mean] * cfg.workers
    candidate.validate()
    return candidate


def with_completion_reservation(cfg: Config) -> Config:
    """Change only reservation lifetime from an already shared-beta V5 control."""
    cfg.validate()
    # Reuse the V5 scope checks without silently pooling another beta vector.
    with_shared_beta(cfg)
    if len(set(cfg.beta_ms_per_token)) != 1:
        raise ValueError("completion experiment requires an already shared beta vector")
    candidate = copy.deepcopy(cfg)
    candidate.prefill_reservation_release = "completion"
    candidate.validate()
    return candidate


def with_native_pressure_guard(cfg: Config) -> Config:
    """Derive the conservative V7 branch from an unchanged shared-beta V5 control."""
    with_shared_beta(cfg)
    if len(set(cfg.beta_ms_per_token)) != 1:
        raise ValueError("native pressure experiment requires an already shared beta vector")
    candidate = copy.deepcopy(cfg)
    candidate.affinity_admission_enabled = True
    candidate.affinity_max_inflight_skew = None
    candidate.affinity_native_pressure_guard = True
    candidate.validate()
    return candidate


def with_native_gain_guard(cfg: Config) -> Config:
    """Derive V8 from V5; keep backend, beta, prices, belief and reservation lifetime fixed."""
    with_shared_beta(cfg)
    if len(set(cfg.beta_ms_per_token)) != 1:
        raise ValueError("native gain experiment requires an already shared beta vector")
    candidate = copy.deepcopy(cfg)
    candidate.affinity_admission_enabled = True
    candidate.affinity_max_inflight_skew = None
    candidate.affinity_native_gain_guard = True
    candidate.validate()
    return candidate
