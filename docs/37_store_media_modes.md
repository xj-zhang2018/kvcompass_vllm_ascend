# 历史实验记录，旧池内 HBM 入口已停用

当前三种业务模式请使用 `docs/38_business_matrix.md`。下文仅供复核旧实验，禁止照此设置池内 HBM。


**三种模式共用一套调度和目录恢复逻辑。** 按实际池配置指定 `--media`，一次启动只绑定一种模式。模式 1 关闭 DRAM，模式 2 和 3 的本轮测试均固定 DRAM 16 GiB。不要使用会把 DRAM 调低的旧切换脚本。KVCompass 在显式 `--media` 测试中只读校验，不修改物理池。

本手册使用 vLLM-Ascend 0.30、MemCache 1.3、同一模型的 v3 校准目录。推理端口 8811。主模型使用 FULL_DECODE_ONLY 图模式，MTP 草稿模型使用 3 个推测 token 和 enforce_eager=true。沿用 DP4、TP2、262144 最大长度、4096 批预算、128 序列上限、0.9 显存利用率和原图捕获尺寸。原 bootstrap 日志提供其余执行参数，实际执行与参考不符时会拒绝压测。

| 现场模式 | --media | 池 HBM | 池 DRAM | storage.enabled | batch_alloc 介质 | 可用于选路的证据 |
|---|---|---|---|---|---|---|
| 1 | hbm | 1 GiB | 0 | false | 0 | 各 DP 的本地 HBM 前缀、Prefill 和 Decode 负载、容量及在途进度 |
| 2 | hbm-dram | 1 GiB | 16 GiB | false | 0 | 上述能力加跨 DP 完整 DRAM 前缀和 DRAM 搬运压力 |
| 3 | hbm-dram-ssd | 0 | 16 GiB | true | 1 | 原三级 adaptive 选路 |

表中容量来自本轮实验配置，指 MemCache 分配，不包括 vLLM 本地 KV 块。模式 2、3 的 DRAM 固定为 17179869184 字节。实际分配与配置不符会拒绝压测，历史非 16 GiB 结果可以单独查看。所有模式保留 AscendStoreConnector、device_rdma、load_async=true、use_layerwise=false。仅 HBM 模式仍有池内 HBM，不等同于关闭 connector 的 native。

- vLLM 本地 HBM 命中可直接复用。池内 HBM 由连接器回载，单独统计可读键。没有独立测量其代价，所以不把这些副本计为本地命中或 DRAM 预测。混合分片只有在每个分片都具备可读 DRAM 副本时才预测 DRAM 回载。模式 1 的未知在途回载用对应 DP 的重算代价预留，完成即释放，不参与 DRAM/SSD 调价。
- 已有 `ssd_enabled` 字段保留分层事件格式、MTP 对齐及检查点完整性校验。物理开关以 MemCache 配置为准。显式指定模式会核对配置、后端调用参数、日志实际分配、调度臂状态和物理配置摘要。两个精简模式另行校验各 DP 的握手、每个候选和回载反馈。池内可读键按轮询和 DP 累计，可重复，不能当作命中量或写入量。
- `batch_alloc` 的介质参数只能验证该调用点。非逐层写入调用 `batch_put_from_layers`，不通过此 `batch_alloc`。显式补测会检查写入及回载错误。未观察到可读副本时，先查写入和淘汰，不能据此宣称层间复用生效。
- 模式 1、2 复用原 v3 的计算代价和适用的 DRAM 代价。独立参考只允许随同档 offonly 实测变更 `engine_contract.pool_blocks`。没有重新 fit。模式 2 需同池、同容量的新 offonly。首次校准见[三级部署](36_vllm_030_store_tiers.md)。

## 目录压缩后的恢复

压缩会回收已被淘汰且没有存活后代的块描述。之后到达的检查点可能仍引用这个父块。Store 订阅端将没有完整内容链的分支隔离，继续处理删除和撤销，其他已验证前缀仍可选路。若订阅端曾压缩，则在同一引擎代际、同一轮增量追平时分批补查缺失的父块。每次至多查询 64 个哈希，和请求长度无关。补查只接受无驻留标记的描述符，不授予任何介质的命中。引擎也缺少时等待真实事件补齐，避免反复整库重建。快照过期、环、布局不符、增量断序和租约失效仍会阻止使用不可信的目录。

`quarantined_nodes` 统计各 DP 当前有介质但不能确认内容的节点。`stale_by_rank` 记录回退时是哪一个 DP 在追赶增量、恢复、等待续租或发生了其他失效。一条请求可能涉及多个 DP。旧日志只报告已知的故障分类，未记录的原因不按发生时间推断。

## 已有一对记录时只补失败的调度臂

在原 v3 仓库根目录和原 Python 环境运行。使用上次的两个绝对路径，`WORK` 默认取旧调度目录的父目录。模式 3 使用原校准目录，模式 1、2 使用对应 `prepare_store_media.py` 的输出。保留原始目录，包括 `benchmark-status.json`、`journal.jsonl`、`dataset.sha256` 和启动日志。无需上传文件。若只想离线复核，移除 `--run-if-needed`，此时也可省略 `--ais`、`--dataset`。原轮无效而未补测时返回非零。

下例直接处理模式 3 的 hit80。先按原流程准备独占冷池和空闲的 8811。已有可用的 `OFF`、`RUN`、`AIS` 和 `DS` 时不必重新输入。传给 `--adaptive` 的是原来无效的目录，重复执行时保持相同。还可指定 `--media hbm` 或 `--media hbm-dram`，数据档可选 `--hit hit50` 或 `--hit hit30`，必须匹配实际物理池和原始两臂。

```bash
(
  set -euo pipefail
  export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
  export MMC_LOCAL_CONFIG_PATH=/usr/local/memcache_hybrid/latest/config/mmc-local.conf
  [[ -n ${OFF:-} ]] || read -erp '原 offonly 目录 ' OFF
  [[ -n ${RUN:-} ]] || read -erp '原 adaptive 目录 ' RUN
  [[ -n ${AIS:-} ]] || read -erp 'AISBench 客户端目录 ' AIS
  [[ -n ${DS:-} ]] || read -erp '原 hit80 JSONL 文件 ' DS
  python -m kvcompass_ascend.installation --source-root "$PWD" --quiet
  python scripts/resume_store_trial.py --media hbm-dram-ssd --hit hit80 \
    --offonly "$OFF" --adaptive "$RUN" --ais "$AIS" --dataset "$DS" --run-if-needed --brief
)
```

工具核对原始判定、物理回执、数据集 SHA-256、执行配置和校准指纹。原对照有效且调度臂无效时，才调用原 `start_store_v3.sh --stop-after-benchmark` 补一次调度臂。原始无效结果始终排除。新一轮还检查全程状态异常和首次派发后的整目录重建。即使服务最后恢复，出现上述故障也不计算收益。结果中的跨次对照只用于回归判断。工具不会重复拉起同一对记录，异常中断也保留现场。复制终端简报即可，完整结果在 `WORK/hit80.review.<id>/report.txt`。若旧 offonly 失败或缺失，不能用本工具代替有效对照。

## 先查已有日志

无需重启。仅在测试机读取一轮 deploy.log 或 vllm.log，输出已知错误的类别、匹配行数、首个行号及可识别的时间。单区间日志会按访问起点在区间前、区间后、尾部越界或打印区间内汇总。多区间、缺字段时显示无法判别。输出不包含地址、原始行和请求 ID。退出码 1 表示匹配到故障，2 表示输入异常。未匹配到故障不能代替服务端定长与命中核对。

```bash
read -erp '要复核的日志绝对路径 ' LOG
python scripts/store_transport.py --log "$LOG"
```

- [MemFabric 1.3.0 的远端 MR 校验](https://gitcode.com/Ascend/memfabric_hybrid/blob/v1.3.0/src/hybm/csrc/transport/protocol/device/rdma/device_rdma_transport_manager.cpp#L829)要求一次访问范围被一个已注册区间覆盖。`rAddr not register` 确认远端校验失败，本身不能判断是否由淘汰引起。多行错误可能对应一次传输。
- [MemCache 1.3.0 的普通写分配](https://gitcode.com/Ascend/memcache/blob/v1.3.0/src/memcache/csrc/client/mmc_client_default.cpp#L280)默认使用 MEDIA_NONE，[全局分配器](https://gitcode.com/Ascend/memcache/blob/v1.3.0/src/memcache/csrc/meta_service/mmc_global_allocator.h#L66)选择已挂载的顶层介质。按[介质顺序](https://gitcode.com/Ascend/memcache/blob/v1.3.0/src/memcache/csrc/common/mmc_types.h#L147)，同时挂载两者时 HBM 排在 DRAM 前。不能假定加 DRAM 能规避远端 HBM 地址故障。

## 准备

在已安装本分支插件的原测试环境和仓库根目录运行。路径使用绝对路径。如果仍在模式 1，先按原备份恢复模式 3 的 16 GiB 配置、原后端及配套 MetaService。KVCompass 不修改 MemCache 配置、vLLM 源码或池内容。切换前确认独占测试池、8811 空闲且上一轮工作进程已退出。按现场流程备份配置和后端，保留发生异常时的恢复手段。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m kvcompass_ascend.installation --source-root "$PWD"
read -erp '原 v3 校准目录 ' V3
read -erp 'AISBench 客户端目录 ' AIS
read -erp '三个 32k 数据集的父目录 ' DATA
test -s "$V3/active.json"
test -s "$V3/bootstrap/vllm.log"
export MMC_LOCAL_CONFIG_PATH=/usr/local/memcache_hybrid/latest/config/mmc-local.conf
ORIGINAL=$(python scripts/store_media_check.py inspect --media hbm-dram-ssd)
echo "$ORIGINAL"
```

## 配对压测

首次测试或缺少有效对照时使用。按实际物理池指定 `MODE=hbm`、`MODE=hbm-dram` 或 `MODE=hbm-dram-ssd`。其他档使用 `HIT=hit50` 或 `HIT=hit30`。模式 1 的纯卸载已观察到远端 HBM 地址注册错误，模式 2 也可能经过同一传输路径，调度修复不能替代底层验证。下列命令不会切换池配置。按既有规程分别为两臂准备相同冷池及 MetaService，不向推理接口发送额外请求。

```bash
MODE=hbm-dram-ssd
HIT=hit80
case "$HIT" in
  hit80) DS="$DATA/32k_228/gsm8k.jsonl" ;;
  hit50) DS="$DATA/32k_233_hit50_mean20/gsm8k.jsonl" ;;
  hit30) DS="$DATA/32k_190_hit30_mean20/gsm8k.jsonl" ;;
  *) exit 2 ;;
esac
bash scripts/bench_store_hit50.sh --check-dataset "$DS"
if curl --noproxy '*' -s --max-time 2 http://127.0.0.1:8811/health >/dev/null; then exit 1; fi
python scripts/store_media_check.py inspect --media "$MODE"
```

第一轮冷池准备完成后拉起纯卸载并测试。使用同一 connector 和参考执行参数，关闭 KVCompass 调度、Inspect 和 EngineState。显式的 `--stop-after-benchmark` 在本轮结束时只向本轮启动的子进程发送 TERM，超时会报错。不会重试、清池、切换配置或杀端口上的其他服务。

```bash
OFF=$(mktemp -d "$V3/$MODE.$HIT.offonly.XXXXXXXX")
bash scripts/start_store_v3.sh --media "$MODE" --offonly --stop-after-benchmark "$OFF" "$AIS" "$DS"
WORK=$V3
if [[ "$MODE" != hbm-dram-ssd ]]; then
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

所有测试进程退出后保持或按原备份恢复三级配置，核对允许列表中的配置摘要，另按现场备份检查其余配置和后端。仅需恢复配置时到此为止。

```bash
RESTORED=$(python scripts/store_media_check.py inspect --media hbm-dram-ssd)
echo "$RESTORED"
test "$RESTORED" = "$ORIGINAL"
```

自动停服会复核最终日志。如有迟到的故障，原验收结果只作为停服前快照保留。停服后的调度复算会验证正常关闭事件、无待处理请求和相同进程的压测状态快照。

单独拉起三级常驻服务时显式指定模式以核对固定容量。不要同时启动两台服务。

```bash
RUN3=$(mktemp -d "$V3/active.XXXXXXXX")
bash scripts/start_store_v3.sh --media hbm-dram-ssd "$RUN3"
curl --noproxy '*' -fsS http://127.0.0.1:8811/health
curl --noproxy '*' -fsS http://127.0.0.1:8811/v1/models
```
