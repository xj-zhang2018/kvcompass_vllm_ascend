"""One single-host job: calibrate each selected profile, then collect matched pairs on 8811."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from business_pool import Pools, scratch_dir, stop_child
from compare_store_pair import compare, metrics
from prepare_store_media import _digest
from store_media_check import verify_business_calibration
from store_reference import business_profile, check_calibration, configure, read_profile
from summarize_store_trial import V3_DATASETS, dataset_spec

from kvcompass_ascend.store_media import BUSINESS, LOCAL, SHM_FULL, business_fields

ROOT = Path(__file__).resolve().parents[1]


def ensure_idle():
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", 8811))
        except OSError as exc:
            raise RuntimeError("8811 occupied, no foreign process will be stopped") from exc


def host_memory(meminfo, shm_bytes):
    rows = {
        line.split(":")[0]: line.split(":")[1].strip().split()[0]
        for line in meminfo.splitlines()
        if ":" in line
    }
    if int(rows["Hugepagesize"]) != 2048 or int(rows["HugePages_Total"]) < 200000 or shm_bytes < 512 * 2**30:
        raise RuntimeError(
            "host_shm needs the verified 200000 x 2 MiB hugepages and 512 GiB /dev/shm profile"
        )


def environment():
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("KVCOMPASS_") or k == "KVCOMPASS_TRIAL_OUTPUT_BASE"
    }
    for key in ("VLLM_PLUGINS", "KV_TRANSFER_CONFIG"):
        env.pop(key, None)
    profile = business_profile()
    env.update(
        MODEL_PATH=profile["model"],
        PYTHONHASHSEED="0",
        KVCOMPASS_BUSINESS_ARGS="1",
        KVCOMPASS_STORE_ROUTING="adaptive",
        PYTHONUNBUFFERED="1",
        no_proxy="localhost,127.0.0.1,.huawei.com",
        NO_PROXY="localhost,127.0.0.1,.huawei.com",
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    configure(profile, env)
    return env


def identify(override, family):
    if override:
        return Path(override).expanduser().resolve()
    base = Path("/softwarePlatform")
    suffix = "kvcompass/aisbench_auto_tools_prefix-main" if family == "ais" else "dataset/kvcompass"
    found = list({p.resolve() for p in base.glob("*/" + suffix) if p.is_dir()})
    if len(found) != 1:
        raise ValueError(f"supply --{family} or set {family.upper()} to its absolute directory")
    return found[0]


def preflight(args, pools, env):
    ensure_idle()
    if not Path(env["MODEL_PATH"]).is_dir():
        raise ValueError("verified model directory is unavailable")
    for tool in ("bash", "python", "vllm", "setsid", "curl", "timeout", "tar", "sha256sum"):
        if not shutil.which(tool):
            raise ValueError(f"missing {tool}")
    subprocess.run(
        [sys.executable, "-m", "kvcompass_ascend.installation", "--source-root", ROOT, "--quiet"],
        env=env,
        check=True,
    )
    datasets = {}
    if not args.calibrate_only and not args.serve:
        args.ais = identify(args.ais, "ais")
        args.data = identify(args.data, "data")
        if not all((args.ais / name).is_file() for name in ("aisbench_test.py", "config.py")):
            raise ValueError("invalid AISBench directory")
        cfg = args.ais / "config.py"
        if (
            cfg.is_symlink()
            or (args.ais / "aisbench_result.csv").is_symlink()
            or not any(line.startswith("OUTPUT_DIR = ") for line in cfg.read_text().splitlines())
        ):
            raise ValueError("AISBench requires a regular config.py with OUTPUT_DIR = ...")
        base = Path(env.get("KVCOMPASS_TRIAL_OUTPUT_BASE", "/root/matrix_outputs"))
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base):
            pass
        for hit in args.hits:
            folder, expected = V3_DATASETS[hit]
            path = args.data / folder / "gsm8k.jsonl"
            if dataset_spec(path) != (hit, expected):
                raise ValueError(f"invalid dataset for {hit}")
            datasets[hit] = path
    if any(m != LOCAL for m in args.modes):
        host_memory(Path("/proc/meminfo").read_text(), shutil.disk_usage("/dev/shm").total)
        pools.preflight(ssd=SHM_FULL in args.modes, reuse=args.reuse_idle_meta)
        for mode in args.modes:
            if mode != LOCAL:
                with pools.trial(mode, "check", env, check_only=True):
                    pass
        if not args.check_only:
            first_pool = next(m for m in args.modes if m != LOCAL)
            with pools.trial(first_pool, "preflight", env):
                pass
    return datasets


def run_owned(cmd, env, log):
    print("启动", log, flush=True)
    # Keep all compile artifacts local to this owned subprocess tree. Each
    # server (including bootstrap and measure) gets its own subdirectory.
    # Avoid /tmp on hosts with a small tmpfs or a noexec mount.
    base = Path(env.get("KVCOMPASS_TRIAL_OUTPUT_BASE", "/root/matrix_outputs"))
    base.mkdir(parents=True, exist_ok=True)
    with scratch_dir(base) as parent, log.open("x") as output:
        child = dict(env, KVCOMPASS_TRIAL_COMPILE_DIR=str(parent.resolve()))
        proc = subprocess.Popen(
            cmd, env=child, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            rc = proc.wait()
        finally:
            stop_child(proc, group=True)
        if rc:
            raise subprocess.CalledProcessError(rc, cmd)


def unique(parent, prefix):
    return Path(tempfile.mkdtemp(prefix=prefix + ".", dir=parent))


def fit(root, mode, pools, env):
    pointer = root / (mode + ".calibration")
    if pointer.exists():
        work = root / pointer.read_text().strip()
        if work.resolve().parent != root or not work.name.startswith(mode + "."):
            raise ValueError("invalid calibration directory")
    else:
        # first_run requires a path which has never existed.
        work = root / f"{mode}.{time.time_ns()}"
        label = work.name
        ensure_idle()
        with pools.trial(mode, label, env) as trial:
            run_owned(
                [sys.executable, "scripts/business_calibration.py", "--work", str(work), "--media", mode],
                trial,
                root / (label + ".fit.log"),
            )
            ensure_idle()
    verify_business_calibration(work, business_fields(mode))
    check_calibration(read_profile(work / "bootstrap/vllm.log"), work / "active.json")
    if not pointer.exists():
        pointer.write_text(work.name)
    return work


def trial(work, mode, hit, repeat, arm, args, ds, pools, env):
    label = f"{mode}.{hit}.r{repeat}.{arm}"
    folder = unique(work, label)
    cmd = ["bash", "scripts/start_store_v3.sh", "--media", mode]
    if arm == "offonly":
        cmd.append("--offonly")
    cmd.extend(["--stop-after-benchmark", str(folder), str(args.ais), str(ds)])
    ensure_idle()
    ident = f"{label}.{time.time_ns()}"
    with pools.trial(mode, ident, env) as selected:
        run_owned(cmd, selected, work / f"{folder.name}.launch.log")
        ensure_idle()
    return folder


def completed(work, receipt, hit):
    pair = json.loads(receipt.read_text())
    runs = {k: work / pair[k] for k in ("adaptive", "offonly")}
    if any(run.resolve().parent != work for run in runs.values()):
        raise ValueError("wrong result directory")
    valid, text = compare(runs["adaptive"], runs["offonly"], hit)
    if not valid:
        raise ValueError(text)
    return runs, text


def run_pair(work, mode, hit, repeat, args, ds, pools, env):
    label = f"{hit}.r{repeat}"
    receipt = work / f"{label}.passed.json"
    if receipt.exists():
        runs, result = completed(work, receipt, hit)
    else:
        order = ["offonly", "adaptive"]
        if repeat % 2 == 0:
            order.reverse()
        runs = {arm: trial(work, mode, hit, repeat, arm, args, ds, pools, env) for arm in order}
        valid, result = compare(runs["adaptive"], runs["offonly"], hit)
        if not valid:
            raise ValueError(result)
        (work / f"{label}.report.txt").write_text(
            "\n".join((runs[arm] / "summary.txt").read_text() for arm in ("offonly", "adaptive"))
            + "\n"
            + result
        )
        receipt.write_text(json.dumps({k: r.name for k, r in runs.items()}))
    brief = []
    for arm, run in runs.items():
        brief.extend(
            f"{arm if arm != 'offonly' or mode != LOCAL else 'native'} {line}"
            for line in (run / "summary.txt").read_text().splitlines()
            if line.startswith(
                (
                    "含预热　定长完成",
                    "含预热　输入",
                    "主动/原生",
                    "跨 DP 机会",
                    "无原生快照",
                    "已知传输故障匹配",
                    "目录复核",
                    "业务命中",
                    "MemCache 计数增量",
                    "压测窗口无 SSD 命中",
                    "本地 HBM",
                )
            )
        )
    return "\n".join([*brief, result]), [metrics(runs[k]) for k in ("offonly", "adaptive")]


def price_lines(costs):
    for tier, detail in costs["fit_quality"].items():
        source = {"receive_wait": "实测接收等待", "paired_ttft": "配对 TTFT 差"}[detail["price_source"]]
        rate = costs["gamma_ms_per_token" if tier == "dram" else "ssd_gamma_ms_per_token"]
        yield (
            f"{tier.upper()} 定价 {source} {rate:.7g} ms/token，"
            f"原始 TTFT 斜率 {detail['paired_slope_ms_per_token']:.7g}，"
            f"接收计时 {detail['receive_samples']}/{detail['external_samples']}"
        )


def calibration_failure(log):
    """Return only bounded categories and counts. Do not export URLs, IDs, keys or raw exceptions."""
    work = log.parent / log.name.removesuffix(".fit.log")
    marks = {
        "too many values to unpack": "编译工件参数数量不符",
        "no positive finite reload slope": "无有效正斜率和完整接收计时",
        "stale_or_unrelated_receive": "回载计时与请求或代际不符",
        "receive allocation outside": "分配时间不在请求窗口",
        "receive completion outside": "回载完成时间不在请求窗口",
        "failed_receive": "引擎回载失败",
        "ambiguous_receive": "回载确认不唯一",
        "preempted_receive": "回载发生抢占",
        "unsupported_operation": "检查 EngineCore 计时接口与代码版本",
        "partial, mixed, or missing": "各介质命中长度不符",
        "counters contradict": "命中或回温计数不符",
        "startup timed out": "服务启动超时",
    }
    matched = set()
    for path in (log, work / "bootstrap/vllm.log", work / "measure/vllm.log"):
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 262144))
            tail = stream.read().decode(errors="replace")
        matched.update(reason for key, reason in marks.items() if key in tail)
    if matched:
        yield "校准日志信号　" + "、".join(sorted(matched))
    samples = work / "samples.jsonl"
    if samples.is_file():
        counts = {"dram": [0, 0], "ssd": [0, 0]}
        with samples.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    tier = row.get("tier")
                    if tier in counts:
                        counts[tier][0] += int(bool(row.get("receive")))
                        counts[tier][1] += 1
                except (ValueError, TypeError, AttributeError):
                    yield "校准样本文件包含不完整记录"
                    break
        for tier, (timed, total) in counts.items():
            if total:
                yield f"{tier.upper()} 已保存接收计时 {timed}/{total}"


def write_report(root, lines, results):
    table = []
    for (mode, hit), pairs in results.items():
        means = [[statistics.mean(pair[arm][col] for pair in pairs) for col in range(3)] for arm in range(2)]
        delta = [(new / base - 1) * 100 for base, new in zip(*means)]
        table.append(
            f"{mode} {hit} 有效配对 {len(pairs)}　TTFT {delta[0]:+.2f}%　"
            f"TPOT {delta[1]:+.2f}%　吞吐 {delta[2]:+.2f}%"
        )
    output = "\n".join([*table, *lines]) + "\n"
    tmp = root / ".report.tmp"
    tmp.write_text(output)
    tmp.replace(root / "report.txt")


def can_extend(root, old, new, extend):
    if old["commit"] != new["commit"] or old["modes"] != new["modes"] or not new["datasets"]:
        return False
    if not old["datasets"]:
        return not extend
    return (
        extend
        and old["ais"] == new["ais"]
        and old["repeats"] <= new["repeats"]
        and old["datasets"].items() <= new["datasets"].items()
        and (root / "report.txt").read_text().strip().endswith("所选任务全部通过")
    )


def run(args):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    env = environment()
    pools = Pools(root)
    datasets = preflight(args, pools, env)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    plan = dict(
        commit=commit,
        modes=list(args.modes),
        hits=list(args.hits),
        datasets={k: _digest(v) for k, v in datasets.items()},
        repeats=args.repeats,
        ais={k: _digest(args.ais / k) for k in ("config.py", "aisbench_test.py")} if datasets else {},
    )
    print("预检完成", json.dumps(plan), flush=True)
    if args.check_only:
        return 0
    if args.serve:
        if json.loads((root / "matrix.json").read_text())["commit"] != commit:
            raise ValueError("service must use the measured commit")
        mode = args.serve
        if not (root / (mode + ".calibration")).is_file():
            raise ValueError("no sealed calibration for this mode")
        work = fit(root, mode, pools, env)
        service = unique(work, mode + ".serve")
        print("8811 foreground service", service, flush=True)
        with pools.trial(mode, f"{mode}.serve.{time.time_ns()}", env) as selected:
            run_owned(
                ["bash", "scripts/start_store_v3.sh", "--media", mode, "--foreground", service],
                selected,
                work / (service.name + ".launch.log"),
            )
        return 0
    manifest = root / "matrix.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old != plan and not can_extend(root, old, plan, args.extend):
            raise ValueError("different experiment in output directory, choose a new --root")
    elif args.extend:
        raise ValueError("--extend requires a completed quick matrix")
    elif any(root.iterdir()):
        raise ValueError("use an empty directory or an existing matching matrix")
    pending = root / ".matrix.tmp"
    pending.write_text(json.dumps(plan, indent=2))
    pending.replace(manifest)
    results = defaultdict(list)
    lines = [f"KVCompass {commit}　推理 8811　DP4 TP2　FULL_DECODE_ONLY　MTP3 草稿 eager"]
    failed = []
    write_report(root, lines, results)
    for mode in args.modes:
        try:
            work = fit(root, mode, pools, env)
            lines.append(f"{mode} 独立校准通过")
            if mode != LOCAL:
                costs = json.loads((work / "reload.json").read_text())
                lines.append(
                    f"回载 ms/token　DRAM {costs['gamma_ms_per_token']:.6g}　"
                    + (f"SSD {costs['ssd_gamma_ms_per_token']:.6g}" if mode == SHM_FULL else "SSD 关闭")
                )
                lines.extend(price_lines(costs))
            write_report(root, lines, results)
            for rep in range(1, args.repeats + 1):
                for hit, ds in datasets.items():
                    result, pair = run_pair(work, mode, hit, rep, args, ds, pools, env)
                    results[mode, hit].append(pair)
                    lines.append(f"{mode} {hit} r{rep}\n{result}")
                    write_report(root, lines, results)
        except (subprocess.CalledProcessError, ValueError, TimeoutError) as exc:
            failed.append(mode)
            lines.append(f"{mode} 未通过，停止该模式，详见相应校准或启动日志。错误类型 {type(exc).__name__}")
            if isinstance(exc, subprocess.CalledProcessError):
                recent = max(
                    root.glob(f"{mode}.*/{mode}.*.launch.log"), key=lambda p: p.stat().st_mtime, default=None
                )
                if exc.cmd[1] == "scripts/business_calibration.py":
                    recent = root / (Path(exc.cmd[exc.cmd.index("--work") + 1]).name + ".fit.log")
                    lines.extend(calibration_failure(recent))
                if recent:
                    lines.append(f"日志文件 {recent.name}")
                    print("失败日志", recent, file=sys.stderr, flush=True)
                    summary = recent.parent / recent.name.removesuffix(".launch.log") / "summary.txt"
                    if summary.is_file():
                        lines.append(summary.read_text())
            print(mode, str(exc), file=sys.stderr, flush=True)
            write_report(root, lines, results)
            ensure_idle()
    lines.append("未通过 " + ", ".join(failed) if failed else "所选任务全部通过")
    write_report(root, lines, results)
    print((root / "report.txt").read_text())
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--reuse-idle-meta",
        action="store_true",
        help="if an exclusive test MetaService is running, require empty segments and keys",
    )
    parser.add_argument("--ais", default=os.getenv("AIS"))
    parser.add_argument("--data", default=os.getenv("DATA"))
    parser.add_argument("--modes", nargs="+", choices=BUSINESS, default=list(BUSINESS))
    parser.add_argument("--hits", nargs="+", choices=V3_DATASETS, default=["hit80"])
    parser.add_argument("--repeats", type=int, default=1, help="independent pairs per mode and dataset")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-only", action="store_true")
    action.add_argument("--calibrate-only", action="store_true")
    action.add_argument("--extend", action="store_true", help="reuse an accepted smaller plan and add pairs")
    action.add_argument("--serve", choices=BUSINESS, help="run an already calibrated service in foreground")
    args = parser.parse_args()
    if args.serve:
        args.modes = [args.serve]
    if args.repeats < 1 or len(set(args.hits)) != len(args.hits) or len(set(args.modes)) != len(args.modes):
        parser.error("need unique modes, unique hits and positive repeats")
    os.chdir(ROOT)
    with open("/tmp/kvcompass-8811.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
