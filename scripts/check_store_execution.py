"""Compare target execution settings recorded by vLLM 0.30, separately from the draft model."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

_STARTUP_BYTES = 16 << 20
_MARKERS = (b"KVCOMPASS_LAYOUT ", b"V1 LLM engine", b"non-default args:")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_V1 = re.compile(r"Initializing a V1 LLM engine\b.*?\bwith config:\s*")
_GRAPH = re.compile(
    r"(?:<?CUDAGraphMode\.)?(NONE|FULL_DECODE_ONLY|FULL_AND_PIECEWISE|PIECEWISE|FULL)(?=:|$)", re.I
)
_STATE_ERROR = re.compile(r"KVCompass state rank (\d{1,5}):\s*(.*)")
_FIELDS = ("enforce_eager", "cudagraph_mode", "speculative_enforce_eager", "num_speculative_tokens")
_REPR_KEYS = {*_FIELDS, "speculative_config", "compilation_config", "num_spec_tokens"}


def _fields(text, keys=_REPR_KEYS):
    """Read only outer keys from repr strings, including enum values and nested constructors."""
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1]
    elif text.startswith(("SpeculativeConfig(", "CompilationConfig(")) and text.endswith(")"):
        text = text[text.index("(") + 1 : -1]
    result = {}
    depth = start = 0
    quoted, escaped = None, False
    for index, char in enumerate(text + ","):
        if quoted:
            if not escaped and char == quoted:
                quoted = None
            escaped = char == "\\" and not escaped
        elif char in "'\"":
            quoted = char
        elif char in "([{<":
            depth += 1
        elif char in ")]}>":
            depth -= 1
        elif char == "," and not depth:
            match = re.fullmatch(r"""\s*['"]?(\w+)['"]?\s*[:=]\s*(.*)""", text[start:index])
            if match and match[1] in keys:
                result[match[1]] = match[2].strip()
            start = index + 1
    return result


def _settings(config):
    spec = config.get("speculative_config", "")
    draft = _fields(spec)
    compile_args = _fields(config.get("compilation_config", ""))
    graph = _GRAPH.match(compile_args.get("cudagraph_mode", "").strip("'\">"))
    count = draft.get("num_speculative_tokens", draft.get("num_spec_tokens", ""))
    if spec in ("None", "null"):
        count = "0"
    flags = {"true": True, "false": False}
    return {
        "enforce_eager": flags.get(config.get("enforce_eager", "").lower()),
        "cudagraph_mode": graph[1].upper() if graph else None,
        "speculative_enforce_eager": flags.get(draft.get("enforce_eager", "").lower()),
        "num_speculative_tokens": int(count) if count.isdecimal() else None,
    }


def _record(line):
    if "KVCOMPASS_LAYOUT " in line:
        try:
            layout, _ = json.JSONDecoder().raw_decode(line.split("KVCOMPASS_LAYOUT ", 1)[1].lstrip())
        except ValueError:
            return None
        if isinstance(layout, dict) and isinstance(layout.get("execution"), dict):
            fields = layout["execution"]
            graph = fields.get("cudagraph_mode")
            if isinstance(graph, str) and (match := _GRAPH.match(graph)):
                fields["cudagraph_mode"] = match[1].upper()
            if "num_speculative_tokens" in fields and fields["num_speculative_tokens"] is None:
                fields["num_speculative_tokens"] = 0
            return "layout", fields
    elif match := _V1.search(line):
        return "v1", _settings(_fields(line[match.end() :]))
    elif "non-default args:" in line:
        return "args", _settings(_fields(line.split("non-default args:", 1)[1]))
    return None


def read_execution(path):
    """Return a bounded, non-sensitive startup summary. Missing evidence is never an eager default."""
    record = dict.fromkeys(_FIELDS)
    sources = set()
    try:
        with Path(path).open("rb") as log:
            while log.tell() < _STARTUP_BYTES and (line := log.readline(1 << 20)):
                if not any(key in line for key in _MARKERS):
                    continue
                entry = _record(_ANSI.sub("", line.decode("utf-8", errors="replace").strip()))
                if not entry:
                    continue
                source, fields = entry
                for field in _FIELDS:
                    value = fields.get(field)
                    if value is None:
                        continue
                    if field == "cudagraph_mode":
                        if not isinstance(value, str) or not _GRAPH.fullmatch(value):
                            raise ValueError("unsupported cudagraph_mode")
                    elif field == "num_speculative_tokens":
                        if type(value) is not int or value < 0:
                            raise ValueError("invalid speculative token count")
                    elif type(value) is not bool:
                        raise ValueError(f"invalid {field}")
                    if record[field] is not None and value != record[field]:
                        raise ValueError(f"conflicting {field} in startup log")
                    record[field] = value
                    sources.add(source)
    except OSError:
        raise ValueError("cannot read vLLM startup log") from None
    eager, graph = record["enforce_eager"], record["cudagraph_mode"]
    if graph and graph != "NONE":
        if eager:
            raise ValueError("conflicting eager and graph settings")
        record["enforce_eager"] = eager = False
    if eager is None or (not eager and graph == "NONE"):
        raise ValueError("unknown target execution mode in vLLM startup log")
    return {"mode": "eager" if eager else "graph", **record, "sources": sorted(sources)}


def execution_differences(reference, actual):
    return [
        key
        for key in _FIELDS
        if None not in (reference.get(key), actual.get(key)) and reference[key] != actual[key]
    ]


# Match known failures only. Unknown text may contain private endpoints, request IDs or model paths.
_ERRORS = {
    "tier_evidence_stale": ("tier_evidence_stale", "expired or missing MemCache", "expired MemCache"),
    "invalid_blocks": ("connector reported invalid blocks",),
    "admission": ("cache admission",),
    "revision_gap": ("revision_gap", "invalid_revision", "engine revision", "engine watermark"),
    "epoch_changed": ("epoch_changed", "engine epoch changed"),
    "snapshot": ("snapshot",),
    "capacity": ("capacity exceeded", "token budget exceeded", "response exceeds limit"),
    "timeout": ("timed out", "TimeoutError", "exceeded TTL"),
}


def summarize_errors(path):
    counts, ranks = Counter(), defaultdict(Counter)
    with Path(path).open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if "KVCompass state rank " not in line:
                continue
            if not (match := _STATE_ERROR.search(_ANSI.sub("", line))):
                continue
            rank, reason = match.groups()
            error = next((key for key, terms in _ERRORS.items() if any(t in reason for t in terms)), "other")
            counts[error] += 1
            ranks[rank][error] += 1
    return {"total": sum(counts.values()), "by_reason": counts, "by_rank": ranks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--compare", nargs="+", action="extend", default=[], type=Path)
    parser.add_argument("--mode-only", action="store_true", help="print just the reference mode on success")
    parser.add_argument("--summarize-errors", action="store_true", help="also scan the full logs by reason")
    args = parser.parse_args()

    def inspect(path):
        try:
            details = read_execution(path)
        except ValueError as exc:
            details = {"mode": None, "error": str(exc)}
        if args.summarize_errors:
            try:
                details["state_errors"] = summarize_errors(path)
            except OSError:
                details["error"] = "cannot read state errors"
        return details

    reference = inspect(args.reference)
    comparisons = []
    passed = "error" not in reference
    for index, path in enumerate(args.compare, 1):
        row = inspect(path)
        known = "error" not in row and "error" not in reference
        differences = execution_differences(reference, row) if known else None
        row.update(index=index, matches=known and not differences, differences=differences)
        comparisons.append(row)
        passed &= row["matches"]
    if not args.mode_only:
        print(json.dumps(dict(passed=passed, reference=reference, comparisons=comparisons), indent=2))
    elif passed:
        print(reference["mode"])
    else:
        print(reference.get("error", "execution settings differ or are unknown"), file=sys.stderr)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
