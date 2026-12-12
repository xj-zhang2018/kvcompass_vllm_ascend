"""Read-only comparison of two completed v3 trials. Optionally require the throughput target."""

import argparse
import csv
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from store_reference import read_profile
from summarize_store_trial import V3_DATASETS, summarize


def dataset_digest(run):
    try:
        receipt = (run / "dataset.sha256").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    match = re.fullmatch(r"([0-9a-fA-F]{64})(?:[ \t]+[^\n]+)?\n?", receipt)
    return match[1].lower() if match else None


def metrics(run):
    # summarize already cross-checks these columns against AISBench's table.
    with (run / "result.rows.csv").open(encoding="utf-8", newline="") as stream:
        (row,) = [r for r in csv.reader(stream) if r]
    return tuple(Decimal(row[i]) for i in (9, 11, 14))


def compare(adaptive, offonly, dataset, *, require_throughput=False):
    if adaptive.samefile(offonly):
        return False, "两臂指向同一目录，无法对比"
    invalid = []
    for label, run in (("adaptive", adaptive), ("offonly", offonly)):
        valid, text = summarize(
            run,
            V3_DATASETS[dataset][1],
            512,
            offonly=label == "offonly",
            expected_concurrency=64,
            dataset_label=dataset,
        )
        if not valid:
            invalid.append(f"{label} 无效，{text.splitlines()[-1]}")
    if invalid:
        return False, "\n".join(invalid)

    issues = []
    a, b = read_profile(adaptive / "vllm.log"), read_profile(offonly / "deploy.log")
    diff = sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])
    if diff:
        issues.append("实际配置不同 " + "、".join(diff))
    hashes = dataset_digest(adaptive), dataset_digest(offonly)
    if None in hashes:
        missing = [name for name, h in zip(("adaptive", "offonly"), hashes) if h is None]
        issues.append("、".join(missing) + " 数据集 SHA-256 缺失或无效")
    elif hashes[0] != hashes[1]:
        issues.append("数据集 SHA-256 不一致")

    new, base = metrics(adaptive), metrics(offonly)
    change = [(n - b) * 100 / b for n, b in zip(new, base)]
    verdict = "仅趋势，非同口径" if issues else "执行配置和数据集摘要一致"
    lines = [f"【{dataset} 单轮，{verdict}】", *issues]
    for name, values in (("offonly", base), ("adaptive", new)):
        lines.append(f"{name}　TTFT {values[0]} ms，TPOT {values[1]} ms，吞吐 {values[2]} tok/s")
    lines.append(
        f"adaptive 相对 offonly　TTFT {change[0]:+.2f}%，TPOT {change[1]:+.2f}%，吞吐 {change[2]:+.2f}%"
    )
    if not issues:
        lines.append(
            f"吞吐 ≥ +3% {'达标' if change[2] >= 3 else '未达标'}，"
            f"TTFT ≤ -5% {'达标' if change[0] <= -5 else '未达标'}"
        )
    return not issues and (not require_throughput or change[2] >= 3), "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--offonly", type=Path, required=True)
    parser.add_argument("--dataset", choices=V3_DATASETS, required=True)
    parser.add_argument(
        "--require-throughput", action="store_true", help="also exit nonzero below +3%% output throughput"
    )
    args = parser.parse_args()
    try:
        passed, text = compare(
            args.adaptive, args.offonly, args.dataset, require_throughput=args.require_throughput
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError, InvalidOperation, csv.Error):
        raise SystemExit("无法读取两臂的完整记录，未计算收益") from None
    print(text)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
