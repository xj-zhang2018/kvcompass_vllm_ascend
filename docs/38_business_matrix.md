# 单机三模式快验与配对测试

适用分支 `kvcompass_zxj`，vLLM-Ascend 0.30，MemCache / MemFabric 1.3，DP4 × TP2。推理端口 8811。三种模式都使用 vLLM 的本地 HBM 前缀缓存，MemCache 池内 HBM 固定为 0。

| 模式 | 同条件对照 | KVCompass 选路 | 校准 |
| --- | --- | --- | --- |
| local-hbm | native，无 connector | 各 DP 本地可复用前缀、容量、Prefill 和 Decode 负载 | 无 connector 的真实布局、各 DP 冷 Prefill |
| host-shm | offonly，host_shm + 16 GiB DRAM，SSD 关闭 | 本地 HBM + 共享 DRAM | 本地计算及 HBM / DRAM 配对回载 |
| host-shm-ssd | offonly，host_shm + 16 GiB DRAM，SSD 开启 | 本地 HBM + 共享 DRAM / SSD | 本地计算及 HBM / DRAM / SSD 配对回载 |

主模型 FULL_DECODE_ONLY，MTP3 仅草稿模型 eager，启用 prefix caching，显存利用率 0.9，最大长度 262144，批预算 4096，最大序列数 128。沿用已验证的单机图捕获尺寸、RoPE、CPU 绑核和多模态缓存 0。每种模式两臂的执行参数必须与各自 bootstrap 日志一致。调度臂使用检查调度器及 EngineState，对照臂不启用它们。仅 HBM 对照不注入 KV 传输配置。

## 本轮仅补测两级

已通过旧版仅 HBM 和三级快验时，在新版的干净仓库和原推理环境执行下列命令。它会建立新的独立校准和同版本配对，旧结果保留原版本标识。要验证新版本三种模式，直接按下一节运行全部三组，无需先跑本节。

```bash
python -m pip install --no-deps --no-build-isolation -e .
export BUSINESS_ROOT="$PWD/logs/dram-$(git rev-parse --short=12 HEAD)"
bash scripts/run_business_matrix.sh --reuse-idle-meta --modes host-shm --hits hit80 --repeats 1
cat "$BUSINESS_ROOT/report.txt"
```

在同一终端复用该配置单独拉起调度服务可执行 `bash scripts/run_business_matrix.sh --reuse-idle-meta --serve host-shm`。测试使用原始 hit80 228 条。新数据集、容量扫描和其他版本的结果不能追加到这次配对。

### 代价和证据

- 两级和三级在校准透传阶段记录外池请求从成功分配到引擎确认接收的单调时钟间隔。此值包含主机调度等待。只保留当前独占请求的记录，完成后按请求、DP、引擎代际、实际回载 token 数和请求窗口复核。正常压测和服务不安装计时钩子。
- 两级优先使用覆盖完整的接收等待。三级按介质保留有效的正 TTFT 差斜率，非正时才对该介质采用完整接收等待。各长度分别取中位数，再按原有过原点模型拟合。每层只用一种计时来源，不裁剪负值，不混用跨模式价格。若接收计时缺失且配对斜率非正，或发生错请求、回载失败、缺片等，拒绝生成价格。旧版没有记录这些时钟，不能从失败样本还原接收等待。
- `report.txt` 同时给出定价来源、原始 TTFT 斜率、接收计时覆盖。默认三档各三次，完整覆盖为 9/9。原始计时在 `samples.jsonl`，按长度的诊断在 `reload.json` 的 `fit_quality` 中，启动时复算并核对。
- 各阶段和实验臂独立使用新建的 `VLLM_CACHE_ROOT`。矩阵仅在本轮进程退出且 8811 释放后回收本轮私有目录。无需全局清缓存看护，避免外部程序在编译期间并发删除工件。每个启动日志记录 `VLLM_CACHE_ISOLATION` 便于核查。

## 在已部署的专用测试环境运行

1. 进入本分支的干净工作目录，使用已安装 vLLM-Ascend 0.30 的 Python 环境。确保八卡独占、8811 空闲。两个 host_shm 模式要求已有至少 200000 个 2 MiB 大页及至少 512 GiB 的 /dev/shm。脚本只检查，不修改系统设置。使用现有 mmc-local.conf 与 mmc-meta.conf 作模板，沿用 DirStore 容量和所在磁盘。需有可写的 dir_store.base_path 及足够剩余空间。
2. 默认按 `/softwarePlatform/*/kvcompass/aisbench_auto_tools_prefix-main` 和 `/softwarePlatform/*/dataset/kvcompass` 查找原测试工具与数据。存在多份时用 `--ais` 和 `--data` 指定实际绝对路径。复用原始 v3 三套数据目录，脚本不改原数据或 AISBench 配置。
3. 在仓库根目录执行以下命令。默认按表格顺序逐档独立校准，每档只跑 hit80 一对。每臂独立启停，压测并发 64，输出 512，228 条业务加 1 条预热。

```bash
python -m pip install --no-build-isolation --no-deps -e .
bash scripts/run_business_matrix.sh --reuse-idle-meta --hits hit80 --repeats 1
cat logs/business-quick/report.txt
```

脚本在没运行 MetaService 时自行启动和停止测试专用实例。MemCache 1.3 的进程锁限制单机多实例。仅在可以独占现有空测试实例时使用 `--reuse-idle-meta`，会核对挂载段与键均为空。已有实例的退出和数据清理仍由原管理方负责。脚本拒绝非空实例，不会主动清空共享池。独立目录中的配置和临时 SSD 子目录按本次启动隔离并清理，原有数据和安装文件不改。若已安装的 backend 使用 media=1，脚本为子进程创建 media=0 的临时模块副本，核对实际导入路径与部署指纹。非逐层写入使用 batch_put_from_layers，介质归属需另验真实副本与计数器。

可选 `--check-only` 只查预检条件，不启动推理；`--calibrate-only` 只校准。首次快验已经包含两者，无需分步执行。若已有量产校准文件，不能跨模式复用。两级沿用 0.30 的分层观测格式，配置中的 ssd_enabled 用于协商字段，存储开关由物理配置决定。两级禁止 SSD 副本、定价反馈和实际 SSD 命中，校准结果标记 ssd_calibrated=false。三级要求实测 SSD 单独驻留的样本、命中及回温证据，不会回退到 RDMA 或套用两级价格。

## 验收与续跑

- 快验成功要求三个有效配对，业务 228/228，含预热 229/229、117248 输出 token，零 error、abort、已知传输故障。必须观察到主动选路、正确介质和目录复核 0/0/0。仅 HBM 的外池必须关闭。两级必须无 SSD 读和回温。三级校准验证可回载，压测窗口另列实际 SSD 命中，零命中时不作业务 SSD 收益归因。
- 功能验收独立于性能目标。报告单独列出两臂吞吐、TTFT 和 TPOT，吞吐 +3% 和 TTFT -5% 仅作目标。末行应为“所选任务全部通过”。仅回传 report.txt 文本。异常时加对应失败日志去敏后的末段。原始日志留在测试机。
- 同目录同命令续跑会校验提交、数据、配置、校准摘要和已通过的配对。未完成的配对重新跑两臂。单模式校准或压测失败时会保留目录并停止该模式，其他模式仅在资源安全时继续。端口占用、元数据隔离或进程清理异常会停止执行。新实验可指定新的空目录 `BUSINESS_ROOT`。
- 需要单独启动已校准服务时在原仓库执行下列命令之一。服务在前台运行，Ctrl+C 退出，下一次启动前等待 8811 释放。

```bash
bash scripts/run_business_matrix.sh --serve local-hbm
bash scripts/run_business_matrix.sh --reuse-idle-meta --serve host-shm
bash scripts/run_business_matrix.sh --reuse-idle-meta --serve host-shm-ssd
```

仅在快验通过并决定扩大样本后执行以下命令。复用同一版本和已通过的 hit80 配对，补齐三档各三对，总计 54 臂，新增 48 臂。偶数轮反转两臂顺序。

```bash
bash scripts/run_business_matrix.sh --reuse-idle-meta --extend --hits hit80 hit50 hit30 --repeats 3
```
