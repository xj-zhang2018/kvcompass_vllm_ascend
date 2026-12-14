"""Report known HYBM and AscendStore errors without printing raw log content."""

import argparse
import re
from collections import Counter
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_CLOCK = re.compile(r"(?:^|[\s\[T])((?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9])(?=[\s.,\]])")
_RDMA = re.compile(r"\b(WriteRemoteAsync|ReadRemoteAsync|CorrectHostRegWr)\]?\s+failed\b(?!\s*=\s*0)")


# MemFabric 1.3 logs GetRegAddress's lookup base as "addr". Subsequent
# entries may use hexadecimal even for sizes, so only classify a single MR.
_REGION = re.compile(
    r"Input address not register,\s*size:\s*([0-9]{1,20}),\s*map:\s*"
    r"RegMemResult\(size=([0-9]{1,20}),\s*addr:\s*0x([a-fA-F0-9]{1,16}),"
)
_INPUT = re.compile(r"\binputAddr:\s*0x([a-fA-F0-9]{1,16})(?=\s|$|[,;])")


def _range_category(line):
    """Classify the printed interval only. Do not infer allocation history or rank."""
    region, target = _REGION.search(line), _INPUT.search(line)
    if (
        not region
        or not target
        or target.start() < region.end()
        or line.count("RegMemResult(") != 1
        or line.count("inputAddr:") != 1
    ):
        return "无法判别"
    length, capacity = int(region[1]), int(region[2])
    base, address = int(region[3], 16), int(target[1], 16)
    if not length or not capacity or max(base + capacity, address + length) > 2**64:
        return "无法判别"
    if address < base:
        return "起点在区间前"
    if address >= base + capacity:
        return "起点在区间后"
    if address + length > base + capacity:
        return "尾部越界"
    return "打印区间内"


def _markers(line):
    if "InitBm Internal create bm failed" in line or "HOST_SHM op type only supports" in line:
        yield "init_bm"
    elif "ERROR" in line and "[HYBM" in line and "rdma" not in line.lower() and "not register" not in line:
        yield "hybm_error"
    if "DirStore capacity exceeded" in line or (
        "BatchFlushToSsd" in line
        and any(int(n) < int(total) for n, total in re.findall(r"success=(\d+)/(\d+)", line))
    ):
        yield "ssd_write"
    if "not register" in line:
        if "GetRegAddress" in line and "Input address not register" in line:
            yield "GetRegAddress"
        if "rAddr not register" in line:
            yield "rAddr"
        if "lAddr not register" in line:
            yield "lAddr"
    if "failed" in line:
        yield from _RDMA.findall(line)
    if "Failed to put " in line and "keys out of" in line or "Failed to store KV cache for " in line:
        yield "put"
    if "Failed to get " in line and "keys out of" in line:
        yield "get"
    if "due to KV load failure" in line or "KV load failed for hybrid request" in line:
        yield "load_failure"


def scan_transport(path):
    """Stream once. One failed operation may generate several different log lines."""
    counts, first = Counter(), {}
    ranges = Counter()
    matched = 0
    nonempty = False
    if not path.is_file():
        raise ValueError("missing log")
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            nonempty = nonempty or bool(line.strip())
            if "\x1b" in line:
                line = _ANSI.sub("", line)
            markers = dict.fromkeys(_markers(line))
            if not markers:
                continue
            matched += 1
            if "GetRegAddress" in markers:
                ranges[_range_category(line)] += 1
            for key in markers:
                counts[key] += 1
                if key not in first:
                    clock = _CLOCK.search(line[:160])
                    first[key] = f"L{number}" + (f"({clock[1]})" if clock else "")
    if not nonempty:
        raise ValueError("empty log")
    issues = []
    if counts["init_bm"] or counts["hybm_error"]:
        issues.append("HYBM 共享内存初始化或传输失败")
    if counts["ssd_write"]:
        issues.append("SSD 容量不足或刷盘失败")
    if counts.keys() - {"put", "get", "load_failure", "init_bm", "hybm_error", "ssd_write"}:
        issues.append("HYBM RDMA 地址或传输失败")
    if counts["get"] or counts["load_failure"]:
        issues.append("KV 回载失败")
    if counts["put"]:
        issues.append("KV 外池写入失败")
    text = f"已知传输故障匹配 {matched} 行"
    if matched:
        text += "（各类行数@首行，非请求数） " + " ".join(
            f"{key}={count}@{first[key]}" for key, count in counts.items()
        )
    if ranges:
        text += "。MR 范围分类 " + " ".join(f"{key}={count}" for key, count in ranges.items())
    return text, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    try:
        text, issues = scan_transport(args.log)
    except (OSError, ValueError):
        parser.error("日志不可读或为空")
    print(text)
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
