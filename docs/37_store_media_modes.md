# 在三种 MemCache 池中验证 KVCompass 调度

本手册使用 vLLM-Ascend 0.30、MemCache 1.3、同一模型的 v3 校准目录。推理端口 8811。主模型使用 FULL_DECODE_ONLY 图模式，MTP 草稿模型使用 3 个推测 token 和 enforce_eager=true。沿用 DP4、TP2、262144 最大长度、4096 批预算、128 序列上限、0.9 显存利用率和原图捕获尺寸。原 bootstrap 日志提供其余执行参数，实际执行与参考不符时会拒绝压测。

| 现场模式 | --media | 池 HBM | 池 DRAM | storage.enabled | batch_alloc 介质 | 可用于选路的证据 |
|---|---|---|---|---|---|---|
| 1 | hbm | 1 GiB | 0 | false | 0 | 各 DP 的本地 HBM 前缀、Prefill 和 Decode 负载、容量及在途进度 |
| 2 | hbm-dram | 1 GiB | 8 GiB | false | 0 | 上述能力加跨 DP 完整 DRAM 前缀和 DRAM 搬运压力 |
| 3 | hbm-dram-ssd | 0 | 16 GiB | true | 1 | 原三级 adaptive 选路 |

表中容量来自本轮实验配置，指 MemCache 分配，不包括 vLLM 本地 KV 块。容量可以变化，两臂使用的实际分配必须相同。所有模式保留 AscendStoreConnector、device_rdma、load_async=true、use_layerwise=false。仅 HBM 模式仍有池内 HBM，不等同于关闭 connector 的 native。

- vLLM 本地 HBM 命中可直接复用。池内 HBM 由连接器回载，单独统计可读键。没有独立测量其代价，所以不把这些副本计为本地命中或 DRAM 预测。混合分片只有在每个分片都具备可读 DRAM 副本时才预测 DRAM 回载。模式 1 的未知在途回载用对应 DP 的重算代价预留，完成即释放，不参与 DRAM/SSD 调价。
- 已有 `ssd_enabled` 字段保留分层事件格式、MTP 对齐及检查点完整性校验。物理开关以 MemCache 配置为准。显式指定模式会核对配置、后端调用参数、日志实际分配、调度臂状态和物理配置摘要。两个精简模式另行校验各 DP 的握手、每个候选和回载反馈。池内可读键按轮询和 DP 累计，可重复，不能当作命中量或写入量。
- `batch_alloc` 的介质参数只能验证该调用点。非逐层写入还经过 `batch_put_from_layers`。显式补测会检查写入及回载错误。未观察到可读副本时，先查写入和淘汰，不能据此宣称层间复用生效。
- 模式 1、2 复用原 v3 的计算代价和适用的 DRAM 代价。独立参考只允许随同档 offonly 实测变更 `engine_contract.pool_blocks`。没有重新 fit，模式 2 的 8 GiB 结果不能与旧 16 GiB 基线直接配对。首次校准见[三级部署](36_vllm_030_store_tiers.md)。

## 准备

在已安装本分支插件的原测试环境和仓库根目录运行。路径使用绝对路径。外部切换工具为测试机既有的 apply_tier_mode.sh。KVCompass 不修改 MemCache 配置、vLLM 源码或池内容。切换前确认独占测试池、8811 空闲且上一轮工作进程已退出。按现场流程备份配置和后端，保留发生异常时的恢复手段。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m kvcompass_ascend.installation --source-root "$PWD"
read -erp '原 v3 校准目录 ' V3
read -erp 'AISBench 客户端目录 ' AIS
read -erp '三个 32k 数据集的父目录 ' DATA
read -erp '现场 apply_tier_mode.sh 绝对路径 ' SWITCH
test -s "$V3/active.json"
test -s "$V3/bootstrap/vllm.log"
test -f "$SWITCH"
export MMC_LOCAL_CONFIG_PATH=/usr/local/memcache_hybrid/latest/config/mmc-local.conf
ORIGINAL=$(python scripts/store_media_check.py inspect --media hbm-dram-ssd)
echo "$ORIGINAL"
```

## 配对压测

示例选择模式 1 和 hit80。模式 2 设置 `N=2`，三级复测设置 `N=3`。其他两档用 `HIT=hit50` 或 `HIT=hit30`。每一轮先运行下面的选择步骤。现场切换脚本应按既有流程在正确目录执行，若只改了配置而未切换后端介质，inspect 会拒绝。核对容量后，按既有规程分别为两臂准备相同冷池及 MetaService，不向推理接口发送额外请求。

```bash
N=1
HIT=hit80
case "$N" in
  1) MODE=hbm ;;
  2) MODE=hbm-dram ;;
  3) MODE=hbm-dram-ssd ;;
  *) exit 2 ;;
esac
case "$HIT" in
  hit80) DS="$DATA/32k_228/gsm8k.jsonl" ;;
  hit50) DS="$DATA/32k_233_hit50_mean20/gsm8k.jsonl" ;;
  hit30) DS="$DATA/32k_190_hit30_mean20/gsm8k.jsonl" ;;
  *) exit 2 ;;
esac
bash scripts/bench_store_hit50.sh --check-dataset "$DS"
if curl --noproxy '*' -s --max-time 2 http://127.0.0.1:8811/health >/dev/null; then exit 1; fi
(cd "$(dirname "$SWITCH")" && bash "$SWITCH" "$N")
python scripts/store_media_check.py inspect --media "$MODE"
```

第一轮冷池准备完成后拉起纯卸载并测试。使用同一 connector 和参考执行参数，关闭 KVCompass 调度、Inspect 和 EngineState。显式的 `--stop-after-benchmark` 在本轮结束时只向本轮启动的子进程发送 TERM，超时会报错。不会重试、清池、切换配置或杀端口上的其他服务。

```bash
OFF=$(mktemp -d "$V3/$MODE.$HIT.offonly.XXXXXXXX")
bash scripts/start_store_v3.sh --media "$MODE" --offonly --stop-after-benchmark "$OFF" "$AIS" "$DS"
WORK=$V3
if [[ "$N" != 3 ]]; then
  WORK=$(mktemp -d "$V3/$MODE.$HIT.work.XXXXXXXX")
  python scripts/prepare_store_media.py --work "$V3" --reference "$OFF/deploy.log" --output "$WORK"
fi
```

确认上一轮已完全退出，在不改变物理配置的前提下重建相同冷池初态，再拉起调度、测试并配对。

```bash
RUN=$(mktemp -d "$WORK/$MODE.$HIT.active.XXXXXXXX")
bash scripts/start_store_v3.sh --media "$MODE" --stop-after-benchmark "$RUN" "$AIS" "$DS"
python scripts/compare_store_pair.py --adaptive "$RUN" --offonly "$OFF" --dataset "$HIT" | tee "$RUN/pair.txt"
cat "$OFF/summary.txt" "$RUN/summary.txt" "$RUN/pair.txt" > "$RUN/report.txt"
cat "$RUN/report.txt"
```

每轮固定并发 64、生成 512、静置 30 秒，先无推理验收再由 AISBench 预热。每轮使用新目录。两臂的存储模式、物理配置、执行参数和数据集摘要必须一致。压测异常、无主动调度、精简模式出现禁用层预测或反馈时暂停。未通过时回传报错和已有的 summary.txt。通过时仅回传 report.txt，保留两臂 evidence.tgz 在本机。单轮用于验证流程，正式结论每档至少三对，区分 TTFT、TPOT 和输出吞吐的增量。

## 恢复与单独拉起

所有测试进程退出后切回原三级配置，核对允许列表中的配置摘要，另按现场备份检查其余配置和后端。仅需恢复配置时到此为止。

```bash
(cd "$(dirname "$SWITCH")" && bash "$SWITCH" 3)
RESTORED=$(python scripts/store_media_check.py inspect --media hbm-dram-ssd)
echo "$RESTORED"
test "$RESTORED" = "$ORIGINAL"
```

只拉起三级常驻服务仍走原入口。在模式 1 或 2 单独常驻时使用同模式已准备好的 WORK 和 MODE，运行下列注释中的替代命令。不要同时启动两台服务。

```bash
RUN3=$(mktemp -d "$V3/active.XXXXXXXX")
bash scripts/start_store_v3.sh "$RUN3"
# RUN=$(mktemp -d "$WORK/active.XXXXXXXX")
# bash scripts/start_store_v3.sh --media "$MODE" "$RUN"
curl --noproxy '*' -fsS http://127.0.0.1:8811/health
curl --noproxy '*' -fsS http://127.0.0.1:8811/v1/models
```
