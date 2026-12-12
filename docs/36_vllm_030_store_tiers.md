# vLLM-Ascend 0.30 单机三级 KV 调度

`kvcompass_zxj` 将同一请求可复用的本地 NPU HBM 前缀和 MemCache DRAM、SSD 后缀纳入 DP 选路。AscendStore 和 MemCache 执行实际回载。推理 API 使用 8811。各 DP rank 的 EngineState 和 MemCache RPC/HTTP 使用各自的端口。三级服务从 EngineCore 本地 BlockPool 获取 HBM 事件，AscendStore 全局 KV 事件关闭，ZMQ publisher 使用 null。外池位置来自 MemCache 可读副本。

## 准备测试环境

在已加载 CANN、vLLM 0.30、vLLM-Ascend 0.30 和 MemCache 的同一个 Linux 容器执行。0.30 发布源码的 `requirements.txt` 固定 `memcache-hybrid==1.3.1` 和 `memfabric-hybrid==1.3.1`。范围包括单机内部 DP、单 API、`AscendStoreConnector`、`kv_both`、MemCache、异步非逐层回载、未压缩 Full Attention / Mamba、完整 SHA256 或 SHA256-CBOR、PCP=DCP=KVPP=1，无跨实例 TP 重排。模型使用 MTP 时，三个阶段须使用同一份 `SPECULATIVE_CONFIG`。[AscendStore 配置](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md)

首次校准使用**专用测试实例和独占 MemCache 池**。采样期间会重置该实例所有 DP rank 的本地 HBM 前缀，定向移动本轮新建的测试键；某些 MTP 布局还会删除这次冷预热写出的测试尾块。脚本将 measure 的开发接口绑定在容器回环地址。校准完成后，active 使用正式服务模式。

两个 MMC 配置须指向同一 MetaService。MetaService 的 HTTP metrics 地址要能从容器访问，LocalService 应已配置足够的 DRAM 和 SSD 容量。原部署已开启 SSD 时继续使用原配置。新配独占测试池时，请按现场硬件配置 `ock.mmc.local_service.dram.size`、`ock.mmc.local_service.storage.enabled`、UBS IO 的专用未挂载设备等参数。不要把数据盘或系统盘填入 `ubsio.disk.path`。MetaService 独立运行，LocalService 随 connector 加载。官方安装包默认的 MetaService 启动命令是 `/usr/local/memcache_hybrid/latest/aarch64-linux/bin/mmc_meta_service`，从已导出 `MMC_META_CONFIG_PATH` 的单独终端执行。已有 MetaService 直接复用。[安装运行](https://gitcode.com/Ascend/memcache/blob/v1.3.1/docs/zh/install_run.md) · [配置项](https://gitcode.com/Ascend/memcache/blob/v1.3.1/docs/zh/memcache_config.md)

先按交付消息中的分支和完整 SHA 切到指定版本。以下命令在算法仓库根目录执行。

```bash
python -m pip install --no-deps --no-build-isolation -e .
python -m kvcompass_ascend.installation --source-root "$PWD"
python - <<'PY'
from importlib.metadata import version
for name in ("vllm", "vllm-ascend", "memcache-hybrid", "memfabric-hybrid"):
    print(name, version(name))
PY

[[ -n ${MODEL_PATH:-} ]] || read -erp '模型目录绝对路径: ' MODEL_PATH
[[ -n ${MMC_LOCAL_CONFIG_PATH:-} ]] || read -erp 'mmc-local.conf 绝对路径: ' MMC_LOCAL_CONFIG_PATH
[[ -n ${MMC_META_CONFIG_PATH:-} ]] || read -erp 'mmc-meta.conf 绝对路径: ' MMC_META_CONFIG_PATH
export MODEL_PATH MMC_LOCAL_CONFIG_PATH MMC_META_CONFIG_PATH
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8}"
export DP_SIZE="${DP_SIZE:-4}" TP_SIZE="${TP_SIZE:-2}"
```

示例默认单机 DP4×TP2，需要 8 张卡；DP2×TP4 则分别导出 2 和 4。用 `DEVICE_IDS` 指定实际设备清单。保留原服务的模型长度、量化、内存占比、编译和 MTP 配置。脚本支持 `MAX_MODEL_LEN`、`MAX_NUM_BATCHED_TOKENS`、`MAX_NUM_SEQS`、`QUANTIZATION`、`GPU_MEMORY_UTILIZATION`、`EXECUTION_MODE`、`COMPILATION_CONFIG`、`SPECULATIVE_CONFIG` 和原有的 `KV_TRANSFER_CONFIG` JSON。其他 vLLM 参数在命令末尾用 `--` 传入，校准和正式运行两次传相同参数。

## 多 chunk 实机验收

在独占测试池、空闲 8811、与原测试相同的模型、MTP、DP/TP 和批预算上执行。下面保留现场的 4096 预算，给 5761 和 32769 token 请求各发一次冷请求，再各发一次本地缓存清空后的重放。校准和正式服务的指令见后两节。

```bash
export MAX_NUM_BATCHED_TOKENS=4096
export VERIFY="$PWD/logs/chunk-$(date +%Y%m%d-%H%M%S)"
python scripts/probe_chunked_store.py --work "$VERIFY" \
    --lengths 5761,32769 --min-replay 5120,32000
```

vLLM-Ascend 0.30 的 `kv_both` 在已有计算进度时会直接返回本步预算。对于 Full Attention + Mamba 的 align 布局，KVCompass 先保留原生调度决定，再把可能越过可复用公共页末端的纯文本 prefill 步缩短到该末端。较长的请求中，若中间步预算允许，调度器也会在本步可保存的最后一个公共页边界停下；保留策略只允许末尾回放页时，保持原来的中间步。这样 Mamba forward 在真实页边界产生状态，AscendStore 仍按原生块表异步写池。在并发下，一步也可能在已有物理页内完成边界而没有新分配块。此时给 AscendStore 的调度元数据会携带各组空增量，使它仍按原生流程提交保存。对启用了块内 checkpoint 的组，发送前核对实际状态深度，物理槽号本身不足以认定其页键。末尾 token 按原生流程计算。每个 rank 的 `KVCOMPASS_LAYOUT.store_checkpoint_split` 给出实际外池传输粒度和末尾必须保留的 token 数。

现场若传输粒度为 640 且尾部预留 1 token，5761 档应在 5760 留下各组共同 checkpoint，32769 档应在 32640 留下共同 checkpoint。更宽的多模块 MTP 预留窗口使用更早的安全页边界；外池只保留特定 checkpoint 时，还要满足原生保留策略。如果唯一允许落池的页位于预留窗口内，重放深度可能低于上述数值。验收继续执行指定的最低回载门槛。

每次验收都会从当前引擎重新采集布局，在新的 `--work` 目录生成本次 `measure.json`。可选 `--config "$OLD_WORK/measure.json"` 仅为环境中尚未设置的 DP、TP、服务别名提供默认值，旧布局、旧代价及旧请求样本均不参与验收。配置与当前引擎仍有差异时，脚本会在收到对应 rank 的布局后立即返回不一致的字段，请保留 bootstrap、measure 两阶段的日志。默认 `--rank 0`。推理请求使用一个输出 token，配置的最大模型长度须覆盖最长输入和输出。如果模型上限为 32768，可用 `--lengths 5761,32001 --min-replay 5120,30720`。每档的最低外部回载量由 `--min-replay` 指定，和需要写入的所有完整 Full Attention 页分别核验。

- `5761.json` 和 `32769.json` 记录实际 `cold_steps`，含每步调度 token 数和提交给 connector 的保存区间。批预算是上限，Mamba 对齐可能改变每步的实际长度。
- `after_cold.groups` 给出按组、物理分片验证的可读深度。Full 组要求全部可保存的完整页，缺失项记录在 `missing_full_pages`。Mamba 组记录真实 checkpoint 深度和未凑齐的分片。测试先写出冷请求的物理覆盖报告，再清本地 HBM。重放可能补写数据。
- `replay.local` 必须为 0，`replay.external` 必须与客户端命中一致，并达到指定下限。两次请求均以温度 0 生成一个 token，报告中的 `first_token_match` 必须为 true。在末尾预留允许时，`required_common_checkpoint_depth` 指定的完整边界必须出现在冷写后的跨组公共深度中。任一档失败会保留该档 JSON 和 `measure/vllm.log` 并退出。冷请求的物理键数、各组共同可恢复的 token 数、后续回载时间分别报告。
- 独立验收不会预热同一 prompt、主动迁移或删除外池键。探针临时开启 `KVCOMPASS_TRACE_STORE_STEPS=1`，仅记录请求 ID、rank 和保存计划，正式服务默认关闭逐步日志。

## 首次测量，无需预填 DRAM 或 SSD 价格

```bash
export WORK="$PWD/logs/store30-$(date +%Y%m%d-%H%M%S)"
python scripts/first_run_store_tiers.py --work "$WORK"
```

`--work` 指向新目录。程序先在 8811 启动 bootstrap 服务，从每个 EngineCore 实际布局提取分组、页大小、MTP 回看、模型与拓扑，测量各 rank 的冷 prefill 斜率 β，并为同构设备生成共享 β。随后退出该进程，在同一 8811 启动 measure 服务，保留真实 connector 和引擎完成反馈，通过原生 selector 派发。此时 `effective_active=false` 是预期状态。采样成功后自动退出测量服务并生成配置。

默认固定 rank 0、串行请求，使用三个按实际页几何取整的命中长度，每档三组配对。每组使用唯一 token 前缀。有 MTP 回看且含 Mamba 的夹具先用 L 加上引擎所需尾部 token 数的前缀建立目标状态（单 token 预留时为 L+1），再在同一 rank 预热完整回看请求，按组验证 L 处 Mamba 全部分片及所有必需的 Full 页。每阶段的 *.coverage.json 列出分组、深度、列出的分片数和可读数。三次计时使用同一份 token ID、rank、命中长度、剩余 prefill 和 1 个输出 token。MetaService 查询与介质准备均在 TTFT 计时区间以外。要覆盖业务长度，可加 `--lengths 8192,16384,32768 --repeats 5 --rank 0`，实际长度必须满足报告的对齐和模型上下文限制。若各 rank 的设备或 I/O 性能不同，应另选代表 rank 在新工作目录复测；目前配置给所有 rank 使用同一对回载系数。

| 样本 | 准备及验收 |
|---|---|
| HBM | 同一 rank 复用已预热前缀。引擎反馈 local=L、external=0，外池 GET 与回温计数无增量。 |
| DRAM | 清该测试实例的本地前缀，必要时仅预取本组测试键。所有必需分片有 READABLE DRAM 副本，实际 local=0、external=L，只观察到 DRAM 命中。 |
| SSD | 清本地前缀，对指定测试键调用带 `locations=["LocalCPUBackend"]` 的迁移接口，等待全部必要分片仅在 SSD 可读，再发请求。要求 local=0、external=L，SSD GET 与成功回温有增量。共享键在回温后可能出现随后的 DRAM 命中。 |

采集器按 DP rank 的 EngineState 验证原生 token 链、测试键归属及 TP/PP 分片。MTP 夹具会为同一测量前缀保留真实本地回看页，只清理已证明属于本轮的外部测试尾页。测量 HBM 冷态使用 `POST /reset_prefix_cache?reset_running_requests=false&reset_external=false`。实际命中不符、目标层不纯、MetaService 统计缺失、回温失败或混入其他流量时，查看报错和本轮日志，修正环境后重新采集。[vLLM 本地缓存重置接口](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/serve/dev/cache/api_router.py) · [MemCache API 与计数器](https://gitcode.com/Ascend/memcache/blob/v1.3.1/docs/zh/memcache_restful_api.md)

每个命中长度 L 先取配对差 `TTFT_DRAM − TTFT_HBM` 和 `TTFT_SSD − TTFT_HBM` 的中位数，再按当前调度器的 `额外毫秒 = γ × L` 拟合过原点斜率。SSD 数值已包含经 DRAM 中转到 HBM 的端到端开销。两个系数的单位都是 ms/token。查看各长度的残差、重复间的离散程度及自由截距诊断，以判断线性近似在目标业务长度上是否合适。

- `prefill.json` 是 β 的原始采样。
- `samples.jsonl` 是逐请求证据，包含 TTFT、命中 token 和计数器。
- `reload.json` 包含 `gamma_ms_per_token`、`ssd_gamma_ms_per_token`、配置指纹和 `fit_quality`。
- `active.json` 绑定测量配置和本次完整 EngineCore 布局。bootstrap/measure 启动日志分别在该阶段目录的 `vllm.log`，测量路由日志在 `measure/journal.jsonl`。

## 拉起正式服务和验证

使用上一步的 WORK，或将 WORK 指向之前同一模型、并行拓扑、MTP 和存储配置的已校准目录。

```bash
export KVCOMPASS_STORE_ROUTING=adaptive
export RUN=$(mktemp -d "$WORK/active.XXXXXXXX")
nohup python scripts/serve_store_tiers.py active \
    --config "$WORK/active.json" --run "$RUN" \
    >"$RUN/vllm.log" 2>&1 </dev/null &
echo "$!" >"$RUN/service.pid"
printf 'PID %s，运行目录 %s\n' "$(cat "$RUN/service.pid")" "$RUN"

python scripts/check_store_service.py --config "$WORK/active.json" --run "$RUN" \
    --expect-routing "$KVCOMPASS_STORE_ROUTING"
```

验证会等待 active readiness，检查 `/health` 和模型列表，向指定 rank 预热同一长前缀，再发送不固定 rank 的请求，对齐 dispatch 和 finish。成功应看到 `passed=true`、`routing_mode="active"`、同一 request ID 和实际执行 rank。日志中每个 rank 的 `tier_tokens` 按 HBM、DRAM、SSD 的顺序给出评分所用 token 当量；`reload_ms` 是预计耗时，实际外部命中总量由 finish 的 `external` 给出。物理 SSD 读和回温另见首次测量中的 SSD 样本。若未通过，最少保留本轮命令、版本、报错、`status.json`、`vllm.log` 末尾以及 `reload.json`（若已生成）。

缓存目录只覆盖各引擎已观察并保留的分组块。运行时的 `KVCOMPASS_MMC_MAX_BLOCKS`、`KVCOMPASS_MMC_POLL_S`、`KVCOMPASS_MMC_TTL_S` 分别控制观测窗口、轮询间隔和证据有效期。硬件、模型、分片、量化或回载通路变化后重新校准。校准得到的代价和实机端到端吞吐是两项独立结果。

## 共享目录、阶段负载与动态回载

在硬件、布局、模型、MTP、服务参数和池配置与原来一致的前提下，可直接用 64b369d 生成的三级 `active.json`。原有布局和权重校验仍在启动时执行。每次拉起使用单独的 RUN，配置指纹标识校准文件，`status.json` 和 journal 的 `start.store_routing` 另记实际策略。标准启动器在 bootstrap 和 measure 阶段强制使用 baseline。

| KVCOMPASS_STORE_ROUTING | 主动选路使用的证据 |
|---|---|
| baseline | 原有各 rank 独立目录、请求预留和静态回载系数 |
| directory | 增加同一池的跨 rank 外部前缀发现 |
| phases | 在 directory 上增加 EngineCore 进度、Decode 压力和计算与异步回载的重叠估计 |
| adaptive | 正式启动默认值，在 phases 上按介质估计并发回载代价 |

共享范围为同一 API 下布局、MetaService、分片键空间和哈希设置一致的 DP 实例。只采用单个来源完整可验证的外部链。目标 rank 的 HBM、MTP 回看和对齐单独核验。外部证据撤销后，较旧的同池观察暂时失效，等待重新确认。各引擎继续在后台查询本地观测窗口，实际读取由 AscendStore 执行。

阶段模型按请求 ID 对齐 API 预留与引擎进度。排队估计取剩余计算与异步回载工作的较大值，再加上解码压力，并保留原生在途量和指标下界。解码压力按序列数与上下文长度各半估算，使用连续纯 Decode 步间隔估算每序列代价，按排队 Prefill 所需批次数折算。缺失或过期的进度使用 API 预留，缓存目录失效仍走原生回退。

每种介质的价格为校准 γ 乘以 `1 + a × W/(W+N)`。W 为同池已预留或正在回载的相应介质 token 当量，N 为本次预计从该介质回载的量。没有竞争时使用原价。a 初值为 0，范围为 0 至 2。没有对应介质的有效反馈时保留该介质的实测校准价。仅对单一预测介质、外部长度吻合、存在竞争且无抢占的成功接收反馈更新一次。观测从异步分配成功到主机收到完成通知，包含调度与通知延迟。介质归属来自目录预测，实际 DRAM 和 SSD 物理读取请对照 MemCache 的计数器增量。

在 phases 和 adaptive 模式下，所有实例都没有可复用前缀、候选实例的原生负载更高且 Decode 压力没有优势时，保留原生路由，记录为 `cold_native_pressure`。明确配置的其他准入策略仍按原策略执行。

### 复用上一次 KVCompass 的实机参数

主模型执行模式与 MTP 草稿模型的 `enforce_eager` 分开核验。旧版 16 GB v3 KVCompass 的主模型使用 `FULL_DECODE_ONLY` 和 35 个捕获尺寸，MTP 使用 3 个草稿 token、草稿 eager。不要将 MTP 的 eager 设置复制到 `EXECUTION_MODE`。同一次 v3 的 offonly 有独立的 RoPE、媒体缓存及 CPU 绑定参数。复现 KVCompass 时以该臂本身的 bootstrap 和正式服务记录为准。

`KVCOMPASS_STORE_REFERENCE_LOG` 是可选的启动校验。它从用户指定的同一服务日志中读取模型别名、执行模式、图捕获尺寸、MTP、DP/TP、设备清单、批预算等已识别的设置。模型路径和两份 MMC 配置仍由部署环境提供。已有配置与参考冲突时提前报错。该功能适用于本次单机 0.30 非量化 MTP 配置，未指定参考日志时保留原启动入口。参考模式不能再追加任意 vLLM 参数。它不执行日志内的命令，不清理缓存，也不修改校准文件。

在原服务环境导出 MODEL_PATH、MMC_LOCAL_CONFIG_PATH、MMC_META_CONFIG_PATH、PYTHONHASHSEED 和 WORK 后运行。WORK 是同池校准目录。验证器读取该目录中 bootstrap/vllm.log 和 active.json。若同时保留了正式服务的启动日志，可以在第一条 Python 命令末尾附加 `--compare "$OLD_RUN/vllm.log"`。对照不一致时先核对差异字段，不要手改契约中的块数来绕过保护。

```bash
export KVCOMPASS_STORE_REFERENCE_LOG="$WORK/bootstrap/vllm.log"
python scripts/store_reference.py --reference "$KVCOMPASS_STORE_REFERENCE_LOG" \
    --check-env --config "$WORK/active.json"
export KVCOMPASS_STORE_ROUTING=adaptive
export RUN=$(mktemp -d "$WORK/active.XXXXXXXX")
setsid python scripts/serve_store_tiers.py active --config "$WORK/active.json" --run "$RUN" \
    >"$RUN/vllm.log" 2>&1 </dev/null &
echo "$!" >"$RUN/service.pid"
python scripts/check_store_service.py --config "$WORK/active.json" --run "$RUN" \
    --expect-routing "$KVCOMPASS_STORE_ROUTING" --before-benchmark
```

`--before-benchmark` 校验 readiness、真实进程的执行模式、每个 DP 的图模式及 MTP、KV 块数、模型和健康状态，成功写入 execution-verified.json。压测前不会注入额外推理请求。需要真实路由探测时去掉该参数，成功的非指定 rank 探测请求记入 service-probes.jsonl，审计逐条匹配其进程、配置、请求 ID 与派发时间。

### 外池刷新与恢复

每轮从启动时间计算刷新间隔。预计串行扫描不能在剩余有效期内完成时，每个实例至多同时进行两次只读批查询。`KVCOMPASS_MMC_QUERY_CONCURRENCY=1` 可限制为串行。刷新必须整轮完成并重新核验，TTL 仍从扫描开始计算。每个缓存组按父块到子块发布，按反向顺序撤销。

仅在已验证的同一引擎上，增量轮询发生暂时超时或目录过期时暂停该 rank 的证据，等待新鲜的目录和连续版本补齐。暂停期间不可用于主动路由。引擎重启、增量缺口、契约冲突和 connector 报告无效块仍按原保护处理。审计中的 `engine_state.failed_attempts_by_rank` 计入全部失败尝试，`epoch_invalidations` 区分暂停与清空，`engine_state.tier_refresh_by_rank` 记录最近一次可用的刷新耗时、批数、并行度和过期次数。

### 在已有业务测试后验收

等本轮请求完成且 journal 已刷出后运行。每个 RUN 对应一个服务进程，AISBENCH_LOG 指向同一轮 aisbench.stdout.log。以下示例对应 hit50 的 233 个业务请求。AISBench 的预热请求本身也使用 512 个输出 token，审计按预热与业务的时间窗口及成功数进行交叉核验。日志按本次实机的 UTC 解释，其他时区可指定 `--aisbench-timezone Asia/Shanghai`。没有 AISBench 预热的其他测试可以省略 `--aisbench-log`。

```bash
python scripts/audit_store_routing.py --run "$RUN" --aisbench-log "$AISBENCH_LOG" \
    --output-tokens 512 --expected-requests 233 \
    > "$RUN/routing-audit.json"
cat "$RUN/routing-audit.json"
```

`integrity.passed` 核对请求、时序、实际 rank、日志缺失和样本数。`coverage` 统计跨 rank 证据、实际匹配的进度和动态估价覆盖。`store_load.feedback_by_tier` 按 DRAM、SSD 顺序统计在线样本。`routing` 记录相对原生候选的改派与回退，`prediction` 比较本地和外部命中预测。覆盖为零时需检查工作负载是否产生对应机会。API 派发到首 token 的时间与客户端 TTFT 分开统计。验证净收益时，在相同起始缓存状态、请求顺序和并发下比较 baseline 和 adaptive，另留 offonly 作整体对照。

### Adaptive 的压力保护、分层反馈与在途前缀

本版沿用原 0.30 三级 active.json、布局检查和启动参数。模型、并行策略、池配置、布局与原校准一致时无需重新 fit。下列逻辑在默认的 adaptive 主动路由下生效，显式配置的其他准入实验保持独立。

- `decode_step_ms` 按 Decode 序列数和上下文长度估算一个调度步的压力。`decode_ms` 仍按前方 Prefill 批次数累计，用于预测排队开销。
- 原生候选有空间、目标连完整注意力新增页的估计需求都无法容纳时，回退原生。可用块数依据 0.30 的 BlockPool.get_usage 排除空块。外池回载也会占用 HBM。本地页复用按乐观估计处理，真实分配仍由引擎决定。无缓存净优势且原生负载分、等待数、KV 占用都更高，单步 Decode 压力也不低时，同样回退。未禁止等缓存时向 Prefill 队列更短的实例改派。
- HBM 置信度按 DP 维护，DRAM 和 SSD 按同一已验证外池分别维护。预测的本地命中范围与实测一致，且外池只涉及一个预测介质时，才用回载长度反馈更新该介质的置信度。混合介质、错误、已知抢占和过期代际的外池反馈不用于学习。实际物理介质仍需存储侧统计验证。
- 在途索引复用前缀哈希过程，以布局对齐和 MTP 回看为准。同一个 DP 有多个相似请求时，按实际已完成的最长公共段比较，避免仍在排队的精确匹配遮住已有进度的部分匹配。索引只保留未完成 Prefill 的有限摘要，首 token、抢占、取消、失败、退出或过期后清理。未验证同池、进度过旧、存在已验证命中、目标压力过大时不会利用在途前缀改派。已完成公共段可以按保守搬运估价参与选路，尚未就绪时使用下述较弱的预测。不会因此发布缓存证据、减少预留工作量、等待其他请求或发起预取。

### 新请求的联合评分与在途预测

- 选路先算原有队列、重算与回载成本。单步 Decode 估价乘以新请求预计还需计算的 token 数，再除以引擎实际单批 token 预算，得到新增干扰估计。保留小数批次，避免接近完整命中时多记一轮。旧队列中的干扰只记一次。仅凭 Decode 优势改派时，要求连同干扰在内的评分严格改善，回载估价不增加，已确认前缀和置信度加权后的复用量都不减少。
- 近端 HBM 估算按 DP 和代际核对引擎快照，使用已调度位置抵扣已分配页，计算在途 Prefill 尾段、近期等待入场、异步回载、下一步 Decode 跨页以及新请求的需求。按实际布局计入 MTP 前瞻和有元数据的 Mamba 状态。没有每组投机缓冲块数量时不凭草稿 token 数猜测块数。余量为负仅表示有风险，额外改派代价最多按缺口比例折算一批计算。不会因为这个估计单独强制转给失去长前缀的实例，原生容量保护保持独立。
- 在途生产者处于等待、派发晚于最新有效采样或已算进度尚未满足对齐时，只有冷请求才可提供预测。先按同实例其余队列、未完成搬运、公共段计算及 MTP 位置估算就绪时间，与当前最优实例和生产实例中较早的预计开算时间比较。若有余量，以公共段比例和时间余量比例折减可节省的搬运成本。只允许负载和容量安全的近似平分候选改派。新快照缺行、回载未确认、已有正式缓存证据或代际不匹配时禁止预测。日志中的 predicted 和 observed 区分预测与已观测计算进度，两者均不代表已落池。
- 在途索引按首个完整 SHA-256 摘要找候选，再对累计摘要二分查找最长公共段。目录键与对齐规则不变。沿用原选路时间预算，在 75% 时停止可选签名生成，90% 时停止额外评分和在途搜索，原有超时回退保留。截止时间为协作式检查，不能中断正在运行的单次系统调用或保证 P99。摘要提供分项耗时、实际采用的改派次数、预计空间不足及后续命中覆盖情况。命中覆盖不等于因果收益。

### 并发吞吐与剩余 Decode 工作量

本次只调整 adaptive 选路，沿用原有 0.30 校准、布局和服务参数。

- 每次派发从已有 API 计数中读取真正生成的 token 数。每条在解码请求以输出上限减去已生成量估计剩余工作，尚在 Prefill 的请求扣掉首字。两者都受模型上下文上限和新请求可能重叠的输出窗口限制。提前遇到 EOS 的请求可能比估计更早结束。
- 纯 Decode 步同时记录完成时间、参与序列数、耗时和调度 token 数。同一步重复轮询只计一次。每个 DP 保存最近 8 个不同完成样本，在当前典型并发的 1/1.5 到 1.5 倍范围内取每序列成本的中位数。优先使用 metrics_ttl_s 内的数据。持续健康的同代际、同池观测中可使用截至 max(metrics_ttl_s, event_ttl_s) 的近期代价。过期后回到配置下限。该估计不延长任何缓存或请求进度的有效期。
- 以当前 MTP 最多可接受的 token 数折算乐观步数，对已有 Decode 扣除排队和新 Prefill 已计入的干扰。只比较负载、容量和输出信息可信的候选。对照原容量及 Decode 保护后的落点，要求预计积压和合计代价都下降，已确认命中、置信度加权复用量均不减少，回载估价不增加。原始和联合分数的额外代价都受一个实际 Prefill 批次约束，不为多次改派重复分配额度。
- 预测在途共享前缀时，按 API 派发顺序区分前后的等待任务。只在估计生产请求预计就绪时间时扣除后续还在等待的计算量，保留运行中、回载中和不确定的工作量。消费者仍按完整队列估算。在途请求不会被提前标记为命中。
- 摘要增加各 DP 业务重算量、末次完成时间差、回退和状态异常、步价来源、积压改派以及在途预测的采用情况。预计积压累计变化会重复覆盖同一批活跃请求，不能换算成墙钟节省时间。

### 8811 单轮验收

使用原校准目录作为 WORK，其中需要 active.json 和 bootstrap/vllm.log。按原流程准备好独占设备、MetaService 和冷池。脚本不清理已有缓存，不停服务。已安装本提交后，在仓库根目录运行下列命令。AIS 指向原 AISBench 客户端目录，DS 指向本轮 gsm8k.jsonl。沿用同一个脚本入口，启动前检查 JSONL 及样本数，测试参数与原 v3 一致。

| 档位 | 数据集子目录 | 业务数 |
|---|---|---:|
| hit50 | 32k_233_hit50_mean20 | 233 |
| hit80 | 32k_228 | 228 |
| hit30 | 32k_190_hit30_mean20 | 190 |

每档用独立服务、独立 RUN 和相同的初始冷池。脚本不会清池或自动停止已启动的服务。不要在同一服务依次压三个数据集。

```bash
RUN=$(mktemp -d "$WORK/active.XXXXXXXX")
bash scripts/start_store_v3.sh "$RUN" "$AIS" "$DS"
cat "$RUN/summary.txt"
```

只拉起服务可省略最后两个参数，之后可以在同一未接收推理请求的 RUN 上执行一次 `bash scripts/bench_store_hit50.sh "$RUN" "$AIS" "$DS"`。脚本会核验配置和 8811 健康状态，不注入推理探测。使用客户端副本及本地输出目录，保留原 30 秒静置、stream、并发 64、生成 512、DP4 和 8 卡。重复运行会被拒绝。summary.txt 可直接回传，evidence.tgz 留在测试机。数据完整性检查包含客户端、服务端 error/abort、完整输出、回载错误和日志审计。数据完整不等于性能达标。

只读复核已有结果，以下示例为 hit50，其他档用表中业务数替换 233。纯三级卸载目录追加 --offonly。旧版本的摘要没有新增机制统计。

```bash
python scripts/summarize_store_trial.py --run "$RUN" --expected-requests 233 \
  --output-tokens 512 --expected-concurrency 64
```

### 旧版证据回放边界

```bash
python scripts/replay_store_admission.py --config "$WORK/active.json" --run "$OLD_RUN"
```

此脚本只用于 7811d92 之前的单一同池、单代际 adaptive 日志，复现当时的分层置信度和准入改动。它不估算后续新增的联合评分及在途预测收益。先校验配置指纹、请求完整性、原始分数与轮转选择，再按日志顺序更新分层置信度。固定队列、缓存位置、动态搬运压力及历史实际反馈，不推演改派后未来缓存与队列变化。业务序号按派发顺序计算，排除预热。d05761e 的 hit50 单轮中，233 条业务有 231 条可评分，2 条因事件过期保留原生。复算得到 152 次改派降至 135 次，其中第 169 条保留 DP1。原日志无提示词及在途前缀摘要，无法还原实际 P1 命中率，也无法据此估计吞吐提升。

### 只读核对单轮吞吐

在同一台机器分别从相同冷池状态启动两臂，保持请求顺序、并发、输出、模型、硬件、外池配置和服务参数一致。比较器不启动服务，不清池。RUN 为 adaptive 本轮目录，OFF 为对应纯三级卸载的结果目录，需有 deploy.log、aisbench.stdout.log、result.rows.csv、metrics.before.prom、metrics.after.prom，以及本轮压测时采集的 dataset.sha256。请保留这些文件在测试机上。

```bash
python scripts/compare_store_pair.py --adaptive "$RUN" --offonly "$OFF" --dataset hit50 --require-throughput
```

可用 hit80 或 hit30 替换 hit50。两臂按原完整性条件复核，任一无效时拒绝计算增益。实际执行配置或数据集摘要未匹配时只报告趋势并返回非零。脚本无法从启动日志验证物理池初始状态、其他进程干扰及请求到达顺序。默认退出码 0 表示可比，增加 --require-throughput 时还要求输出吞吐提升至少 3%。TTFT 是否下降至少 5% 单独显示。单轮用于筛选，正式结论需要同口径重复对照。

下列可选命令只适用于固定输出、单代际、无运行中状态失效且有完整回执的 adaptive 日志。基于首个并发窗口之后每次派发时的 Decode 上下文进度，对比不同 DP 的剩余工作量与该批已有请求后续累计驻留时间的排序。相同请求可出现多次，结果仅检验负载指标，不预测改派收益。

```bash
python scripts/audit_decode_pressure.py --run "$RUN"
```
