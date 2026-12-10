# adc-016 延迟标签训练回放台

用同一条输入链路复放曝光、特征发布和延迟到达的二元标签，生成训练行，进行稀疏逻辑回归和观测期内评估。依赖 Python 3.9+、Make 与 C++20 编译器，无需第三方 Python 包或 GPU。

```sh
make check
make bench
make sanitize
python3 -m feedback fixture | python3 -m feedback replay --cutoff 20 --chunk 1
python3 -m feedback fixture | python3 -m feedback train --cutoff 40 --workers 3 --parallel --steps 4
python3 -m feedback fixture --size 8000 | python3 -m feedback metrics --cutoff 8100
```

## 数据与计算

- 输入是逐行 UTF-8 JSON。空行跳过，每个记录须以换行终止。损坏或截断的记录报出起始字节。事件 ID 全局唯一，内容相同的重送幂等，冲突重送拒收。
- 特征含实体、业务生效时点和获知时点。输入回放在观测截止前取可见记录。每条曝光按其业务时间选择最近生效的值，同生效时点按获知时点与事件 ID 定序。训练行保留来源。曝光在反馈截止前没有标签时记空。
- 训练为稀疏逻辑回归，一步内各分片使用相同参数，协调者合并梯度并推进 AdaGrad。默认本进程执行各分片，`--parallel` 可启动本机独立进程。报告保留样本次序、损失、更新后的权重和累计统计。
- 指标报告含已有标签的 Brier 损失和对数损失，以及缺标签数量。
- 原生程序提供 `lookup` 和 `rank`。`lookup` 首行是版本和请求行数，随后是“实体 生效时间 获知时间 版本 ID”和“实体 曝光时间”，输入已按一次统一截止过滤。每请求输出版本 ID 或 `-`。`rank` 首行是候选数和结果上限，随后是“候选 ID 分数”；分数降序，同分按输入顺序。

## 第三方曝光 CSV（带批次边界与列名）

`replay`、`train` 和 `metrics` 默认仍读逐行 JSON；加 `--input-format csv` 读取 UTF-8 CSV 曝光。每一批的第一条记录是表头，`id,entity,time,seen,cohort,group,score` 七个列必须各出现一次，列顺序任意，因此相邻批次可以重排列。可额外提供 `type` 列（值必须是 `impression`）；其余输入列会被读取但不进入事件载荷。文本列 `entity`、`cohort`、`group` 允许空字段，标识列与数值列仍按既有事件规则校验（`time/seen` 为非负整数、`score` 为 `[0,1]` 有限数、`seen >= time`）。

单批 CSV 可直接重定向标准输入；多批按原字节首尾拼接，并按顺序为每批重复传入一个 `--csv-batch-bytes`（批的精确字节长度，含各自表头与行尾）：

```sh
python3 -m feedback replay --input-format csv --chunk 1 < batch-a.csv
cat batch-a.csv batch-b.csv | python3 -m feedback replay --input-format csv --chunk 1 \
  --csv-batch-bytes "$(wc -c < batch-a.csv | tr -d ' ')" \
  --csv-batch-bytes "$(wc -c < batch-b.csv | tr -d ' ')"
```

词法按 RFC 4180 风格的流式状态机处理：支持 LF、CRLF 与单独 CR；引号内的换行（含 CRLF/CR）原样保留在字段值中，双写引号 `""` 还原为一个字面引号，引号外的原样引号作为普通字节；批尾最后一条记录可以没有行尾符。任意字节切分（包括多字节字符或引号中途断开）都不会改变字段结果，与整批一次性 `csv` 严格读取一致。

每条回放行在 JSON 中附带 `source`，即该记录在拼接输入里从零开始的半开字节区间 `{"start":..., "end":...}`，包含记录自身的行尾符（若有）；同一事件 ID 内容相同的重送幂等，保留首条事件的来源。NDJSON 入口的输出不含 `source` 字段，保持原报告不变。

恢复语义只认输入明确给出的批界：未闭合引号、列数不符、缺列/重复列名、坏 UTF-8、非法值或记录超长都会在标准错误给出 `invalid CSV at byte <批次内起始字节>: <原因>`；该批此前已交付的有效曝光仍进入回放与训练，本批剩余内容不再解析，解析器在 `--csv-batch-bytes` 指定的下一批边界重置表头与状态，前一批未完成的字节绝不进入下一批。批声明长度与实际字节不符时报告 `truncated CSV batch ... N bytes missing` 或 `unexpected data after final CSV batch`，未声明字节不会被当作新批次。错误以诊断回调上报，已交付事件不会因此回滚。

库接口在 `feedback.csv_events`：`CSVEventReader(on_error=...)` 逐块调用生成器方法 `feed(bytes)`，到可信批界调用 `finish_batch()`（两个迭代器都须消费完再做下一次调用）；`read_csv_events(binary_stream, chunk_size, batch_sizes=..., on_error=...)` 从二进制流按批长产出与 `feedback.events.CSVImpression`（携带 `CSVSpan(start,end)`）兼容的曝光事件，可与现有 feature/label 事件一起交给 `Replay`。读块上限固定 64 KiB 以约束生成器帧持有的分块；单条逻辑记录的待决字节默认上限 1 MiB（与 NDJSON `EventReader` 一致），可用 CLI `--csv-max-record-bytes` 或库参数 `record_limit` 调整，显式小上限下超长记录按“record too long”失败并按批恢复。

资源契约按题面负载核对：16,000 条短记录（奇数下标为单行实体、偶数下标为含引号内换行的实体，约半数跨行）、总计约 1.39 MiB 的单批输入，逐条流式消费且只累计校验和时，`tracemalloc` 测得解析与输入解码峰值在逐字节/4 KiB 分块下约 24 KiB、在 1 MiB 请求（读块钳到 64 KiB）下约 130 KiB，均低于 1 MiB，峰值包含任意切分时 `pending` 中的待决记录。回放索引、事件集合与模型状态由 `Replay`/训练自行保存，不属于该解析缓冲预算。

测试覆盖逐字节/所有单切点与随机切分下的 CSV 字段及字节区间对照整批 `csv.DictReader`、五类坏行（未闭合引号、缺列、引号后杂字、坏编码、时间倒挂）在显式批界的恢复、坏表头/超长不污染后续批次、批长失配、与既有特征/标签 join 和训练、带坏批的 CLI 端到端回放，以及 16,000 条负载的 1 MiB 内存预算；原有 NDJSON 逐字节切分、错码截断、可见性、冲突重送、真实多进程训练和原生同分边界测试保持不变。基准固定 seed=16，针对 8,000 条曝光，单次预热和七轮测量，分别核对分片模型状态与原生时点关联。Python 内存记录为 `tracemalloc` 单独一轮，原生调用的父进程跟踪值不含子进程。
