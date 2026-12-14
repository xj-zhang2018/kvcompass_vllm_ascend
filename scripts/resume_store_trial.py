"""Review a v3 pair and optionally retry only the rejected adaptive arm once."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from compare_store_pair import compare, dataset_digest
from prepare_store_media import _digest
from store_media_check import LOCAL_CONFIG, V3_DRAM_BYTES, current, verify_business_calibration
from store_reference import check_calibration, read_profile
from summarize_store_trial import (
    V3_DATASETS,
    control_name,
    dataset_spec,
    epoch_health,
    load,
    media_receipt,
    summarize,
)

from kvcompass_ascend.config import Config
from kvcompass_ascend.store_media import BUSINESS, FULL, LEGACY, LOCAL, REDUCED

ROOT = Path(__file__).resolve().parents[1]


class Rejected(Exception):
    """Only fixed, non-sensitive explanations go in the shareable report."""


def require(ok, reason):
    if not ok:
        raise Rejected(reason)


def review(run, lines, hit, *, offonly=False):
    """Neither an improved audit nor a summary alone can turn a rejected run into a pass."""
    sha = (run / "commit.txt").read_text().strip()
    require(re.fullmatch("[0-9a-f]{40}", sha), "提交号缺失或格式异常")
    valid, summary = summarize(
        run, V3_DATASETS[hit][1], 512, offonly=offonly, commit=sha, expected_concurrency=64, dataset_label=hit
    )
    lines.append(summary)
    with (run / "summary.txt").open(encoding="utf-8") as stream:
        original = stream.readline().strip()
    exited = (run / "trial.exit").read_text().strip()
    name = control_name(media_receipt(run, offonly=True)) if offonly else "KVCompass adaptive"
    heading = f"【{name} {hit} {sha} 单轮】"
    passed = original == heading + "数据完整" and exited == "0"
    failed = original == heading + "无效" and exited == "1"
    require(passed or failed, "原始验收和退出码不一致，保留现场")
    if failed:
        lines.append("原始验收无效，保留原判定，排除本轮性能。")
    require(not passed or valid, "原验收与复核不一致，不自动重复测试")
    return passed and valid


def preflight(args, receipt):
    """Check old controls against the real launch inputs before any NPU work."""
    require(args.media not in LEGACY, "旧池内 HBM 模式仅可离线复核，不启动补测")
    require(args.ais and args.dataset, "补测需要 --ais 和 --dataset")
    require(
        all(
            p.is_file() and p.stat().st_size for p in (args.ais / "config.py", args.ais / "aisbench_test.py")
        ),
        "AISBench 客户端缺失",
    )
    try:
        spec = dataset_spec(args.dataset)
    except (OSError, ValueError):
        raise Rejected("补测数据集缺失或 JSONL 记录无效") from None
    require(spec == (args.hit, V3_DATASETS[args.hit][1]), "补测数据集与指定档位不符")
    require(_digest(args.dataset) == dataset_digest(args.offonly), "补测数据集与原对照 SHA-256 不一致")
    if args.media != LOCAL:
        for kind, default in (
            ("LOCAL", LOCAL_CONFIG),
            ("META", str(Path(LOCAL_CONFIG).with_name("mmc-meta.conf"))),
        ):
            launch_path = os.getenv(f"KVCOMPASS_TRIAL_MMC_{kind}") or default
            active_path = os.getenv(f"MMC_{kind}_CONFIG_PATH") or default
            require(
                Path(active_path).resolve() == Path(launch_path).resolve(),
                "当前 MemCache 配置路径与 v3 启动器不一致",
            )
    try:
        live = current(args.media)
    except (OSError, ValueError, ImportError):
        raise Rejected("无法核对物理配置或分配介质，请检查 MemCache 环境") from None
    require(live == receipt, "现场配置与原对照配置不一致")
    active = args.work / "active.json"
    if args.media in BUSINESS:
        try:
            verify_business_calibration(args.work, receipt)
        except (OSError, ValueError, KeyError, TypeError):
            raise Rejected("本模式标定回执、启动日志或配置不匹配") from None
    try:
        check_calibration(read_profile(args.offonly / "deploy.log"), active)
    except (OSError, ValueError, KeyError):
        raise Rejected("active.json 或 bootstrap 执行配置与原对照不匹配") from None
    require(
        Config.load(active).fingerprint() == load(args.adaptive, "benchmark-status.json")["config_sha256"],
        "原调度臂与当前校准配置指纹不同",
    )


def launch(args, run, output):
    # mkdir is the atomic reservation. A crash leaves it in place: never launch
    # again just because a report is missing or --output has changed.
    run.mkdir()
    cmd = [
        "bash",
        "scripts/start_store_v3.sh",
        "--media",
        args.media,
        "--stop-after-benchmark",
        run,
        args.ais.resolve(),
        args.dataset.resolve(),
    ]
    print(f"本轮调度目录 {run}", file=sys.stderr, flush=True)
    with (output / "launch.log").open("x", encoding="utf-8") as stream:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
    (run / "launcher.exit").write_text(f"{rc}\n")


def repair_result(run):
    """Distinguish final service readiness from losing a live view mid-run."""
    with (run / "journal.jsonl").open(encoding="utf-8") as stream:
        started, errors, resets, stale = epoch_health(json.loads(line) for line in stream if line.strip())
    require(started, "缺少派发记录，无法核验目录恢复")
    return errors, resets, stale


def process(args, run, output, lines):
    results = []
    for label, source in (("offonly", args.offonly), ("旧 adaptive", args.adaptive)):
        display = "native" if label == "offonly" and args.media == LOCAL else label
        lines.append(f"【复核 {display}】")
        try:
            require(source, "未找到唯一原目录，请显式传入 --offonly 和 --adaptive")
            results.append(review(source, lines, args.hit, offonly=label == "offonly"))
        except Rejected as exc:
            lines.append(str(exc))
            results.append(None)
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            lines.append("该臂缺少完整的原始运行记录或版本信息")
            results.append(None)
    require(results[0], "不能复用原对照，不启动压测")
    require(results[1] is not None, "旧调度臂无法判定，不启动压测")
    receipt = media_receipt(args.offonly, offonly=True)
    require(receipt and receipt["mode"] == args.media, "对照回执与指定模式不匹配")
    # The two business modes have exact physical layouts verified in media_receipt().
    if args.media not in BUSINESS:
        require(
            receipt["dram_bytes"] == (0 if args.media == "hbm" else V3_DRAM_BYTES)
            and (receipt["hbm_bytes"] == 0 if args.media == FULL else receipt["hbm_bytes"] > 0)
            and receipt["media"] == int(args.media == FULL)
            and receipt["storage"] is (args.media == FULL)
            and receipt["protocol"] == "device_rdma",
            "纯卸载回执与指定模式不匹配，凡使用 DRAM 须为 16 GiB",
        )
    require(media_receipt(args.adaptive) == dict(receipt, arm="adaptive"), "原两臂物理配置不一致")
    digest = dataset_digest(args.offonly)
    require(digest and digest == dataset_digest(args.adaptive), "原两臂数据集摘要缺失或不一致")
    require(
        read_profile(args.offonly / "deploy.log") == read_profile(args.adaptive / "vllm.log"),
        "原两臂实际执行配置不同",
    )
    selected = args.adaptive
    if not results[1]:
        if not run.exists():
            require(args.run_if_needed, "仅离线复核，原调度臂无效，未启动服务")
            preflight(args, {k: v for k, v in receipt.items() if k != "arm"})
            launch(args, run, output)
        else:
            lines.append("已存在补测现场，只复核，不重复拉起。")
        lines.append(f"【补测 adaptive，跨次复用原 {control_name(receipt)}，非同期对照】")
        require((run / "launcher.exit").is_file(), "补测尚未结束或曾被中断，请保留现场")
        require(
            (run / "commit.txt").is_file() and (run / "trial.exit").is_file(),
            "补测未完成部署或压测，请在本机查看 launch.log",
        )
        valid = review(run, lines, args.hit)
        require(
            valid and (run / "launcher.exit").read_text().strip() == "0",
            "补测验收或停服失败，未计算收益，不重试",
        )
        require(
            load(run, "benchmark-status.json")["config_sha256"]
            == load(args.adaptive, "benchmark-status.json")["config_sha256"],
            "补测与原调度臂的实际校准指纹不同，未计算收益",
        )
        errors, resets, stale = repair_result(run)
        lines.append(f"补测目录复核（含预热）　异常/派发后重建/stale_events {errors}/{resets}/{stale}")
        require(not errors and not resets, "补测仍发生目录异常或整轮恢复，未计算收益，不自动重试")
        selected = run
    else:
        lines.append("原两臂均通过，不重复拉起。")
    passed, comparison = compare(selected, args.offonly, args.hit)
    lines.append(comparison)
    return passed


def find_run(args, supplied, arm):
    if supplied:
        return supplied.resolve()
    matches = [
        p.resolve()
        for prefix in ("", args.media + ".")
        for p in args.work.glob(f"{prefix}{args.hit}.{arm}.*")
        if p.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", choices=(*REDUCED, FULL), default=FULL)
    parser.add_argument("--hit", choices=V3_DATASETS, default="hit80")
    parser.add_argument("--offonly", type=Path, help="original offonly run (auto if unique in --work)")
    parser.add_argument("--adaptive", type=Path, help="original adaptive run (auto if unique in --work)")
    parser.add_argument("--work", type=Path, help="v3 calibration folder (defaults to adaptive parent)")
    parser.add_argument("--ais", type=Path)
    parser.add_argument("--dataset", type=Path, help="original JSONL file")
    parser.add_argument("--output", type=Path, help="local review directory")
    parser.add_argument("--brief", action="store_true", help="print concise text and keep the full report")
    parser.add_argument("--run-if-needed", action="store_true", help="requires an exclusive cold test pool")
    args = parser.parse_args()
    if not args.work and not args.adaptive:
        parser.error("需要 --work 或 --adaptive")
    args.work = (args.work or args.adaptive.parent).resolve()
    args.offonly = find_run(args, args.offonly, "offonly")
    args.adaptive = find_run(args, args.adaptive, "active")
    key = hashlib.sha256(f"{args.media}\0{args.offonly}\0{args.adaptive}".encode()).hexdigest()[:16]
    run = args.work / f"{args.hit}.resume.{key}"
    output = (args.output or args.work / f"{args.hit}.review.{key}").resolve()
    report = output / "report.txt"
    if (
        run.is_symlink()
        or any(
            source and path.is_relative_to(source)
            for path in (output, run)
            for source in (args.offonly, args.adaptive)
        )
        or output.is_relative_to(run)
    ):
        parser.error("需要独立的报告和补测目录，请勿写入原运行记录")
    output.mkdir(exist_ok=True)
    title = f"【{args.media} {args.hit} 单轮复核 {key}】"
    if report.exists():
        with report.open(encoding="utf-8") as stream:
            if stream.readline().strip() != title:
                parser.error("不能覆盖其他报告")
    print(f"汇总报告 {report}", file=sys.stderr, flush=True)
    lines = [title]
    passed = False
    try:
        passed = process(args, run, output, lines)
    except Rejected as exc:
        lines.append(str(exc))
    except Exception:
        # Never copy raw logs, exception messages, paths or identifiers into report.txt.
        lines.append("无法核验日志、数据集、执行配置或现场物理池，未计算收益。")
    finally:
        lines.append("配对复核通过" if passed else "配对未通过")
        text = "\n".join(lines) + "\n"
        if args.brief:
            # Keep verdicts and failures intact. Elide repetitive performance
            # details from the two original arms and supplemental breakdowns.
            for section in lines:
                if section.startswith(("【KVCompass adaptive ", "【offonly ", "【native ")):
                    for line in section.splitlines():
                        if line.startswith(
                            (
                                "【",
                                "请暂停",
                                "含预热　定长",
                                "业务命中",
                                "主动/原生",
                                "无原生快照",
                                "全程状态异常",
                                "非初始 bootstrap",
                                "状态日志行数",
                                "末次状态",
                                "派发时 stale_events",
                                "祖先补查",
                                "已知传输故障",
                            )
                        ):
                            print(line)
                else:
                    print(section)
        else:
            print(text, end="")
        with tempfile.NamedTemporaryFile(mode="w", dir=output, encoding="utf-8", delete=False) as stream:
            stream.write(text)
        Path(stream.name).replace(report)
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
