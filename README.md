# ColQwen3-LoRAGen

这是一个面向**文档图像检索训练与落地应用**的工程化仓库，主线围绕 `Qwen3-VL-4B-Instruct` + LoRA 构建 ColBERT 风格多向量检索器（320 维）。

仓库不是“纯论文复现展示”，而是可直接运行的完整流程：

- 数据准备（多数据源统一格式 + 私有数据 replay 混合）
- 分布式训练（DDP + LoRA + 多正样本 InfoNCE）
- ViDoRe V1/V2 评测（支持本地离线数据与多卡分片）
- PDF 页面级索引与检索
- 检索后生成（retrieval / generation 双模式切换）

---

## 1. 代码角色划分（先看这个）

### 当前项目主线（你实际在跑的）

- `train_colqwen3_lora_ddp.py`：核心训练入口
- `pipeline/`：三阶段自动化编排（Stage0/1/2）
- `scripts/`：日常训练与评测启动脚本
- `eval_vidore_v1_stage1.py`、`eval_vidore_v2_colqwen3.py`：评测入口
- `pdf_page_retrieval.py`、`infer_stage1_retrieve_generate.py`：检索与推理入口

### 借鉴/参考区（不是当前主流程入口）

- `colpali/`：ColPali/ColQwen 系基础实现、配置与演进参考
- `hydra/`：Hydra 检索-生成统一范式与模式切换思路参考

---

## 2. 主线训练与流水线

### 2.1 训练核心：`train_colqwen3_lora_ddp.py`

该文件是项目核心，关键点如下：

- 基于 `AutoModelForImageTextToText` 安装自定义检索头（`custom_text_proj`）
- LoRA 只注入语言主干关键投影层，同时保留检索头可训练
- 支持可选“双向注意力补丁”（默认可控开关）
- DDP 训练下跨卡聚合文档向量（`all_gather`）构建全局负样本
- 支持**多正样本 InfoNCE**（按 query 文本匹配正例）与单正样本损失切换
- 训练时强约束全局 batch `image_filename` 唯一，避免伪负样本污染
- 完整断点恢复：adapter、optimizer、scheduler、scaler、epoch/step、world_size 迁移
- 保存 `adapter_latest` / `adapter_epoch_*`、`resume_latest.pt` 与 `train_state.json`

### 2.2 三阶段自动流程：`pipeline/run_three_stage_pipeline.py`

默认流程：

1. **Stage0**：`pipeline/find_vram_limit.py` 显存探测，自动推荐  
   `safe_per_device_batch_size` + `gradient_accumulation_steps`
2. **Stage1**：`pipeline/prepare_retrieval_datasets.py --mode stage1_public`  
   合并公开训练集后训练基础检索器
3. **Stage2**：`--mode stage2_mix`  
   私有数据 + 公共数据 replay（默认 10%）继续训练

输出默认在 `outputs/pipeline/` 下分阶段存档，便于复现和回溯。

### 2.3 数据准备：`pipeline/prepare_retrieval_datasets.py`

统一输出字段（训练直接可用）：

- `query`
- `image`
- `image_filename`
- `source`
- `lang`

脚本具备：

- 多数据源字段名自适配（query/image/id 候选列）
- 数据清洗（空 query、空 image 过滤）
- 全局稳定 `image_filename` 生成策略（含 source/lang/split）
- 多进程 map/filter 与 `writer_batch_size` 控制，降低大数据构建峰值内存

---

## 3. 运行脚本（推荐入口）

### 训练

- `scripts/run_three_stage_training.sh`：一键运行三阶段
- `scripts/run_stage1_mpinfoNCE_causal.sh`：直接跑 Stage1（含 wandb 参数）

### 评测

- `scripts/run_v1_eval_4gpu.sh`：ViDoRe V1 多卡分片评测并自动合并 JSON
- `scripts/run_v2_eval_4gpu.sh`：ViDoRe V2（BEIR 格式）多卡分片评测并自动合并 JSON

这两个脚本都采用“数据集列表切片到多 GPU 并行 + 最终汇总 mean nDCG@5”的方式，适合本地多卡评测。

---

## 4. 评测与应用入口

### ViDoRe 评测

- `eval_vidore_v1_stage1.py`
  - 将 V1 的扁平 `test`（query + positive image）转换为 BEIR 三元组结构后评测
  - 支持本地目录、文件列表或默认 HF 数据源

- `eval_vidore_v2_colqwen3.py`
  - 复用 `vidore-benchmark` evaluator
  - 支持本地 BEIR 数据（`corpus/queries/qrels`）或 HF collection

### PDF 页面检索

- `pdf_page_retrieval.py`
  - `build`：PDF 渲染为页面图像并编码，生成 `.pt` 索引
  - `query`：单索引问答检索
  - `query-all`：跨多个 PDF 索引联合检索

### 检索后生成（两阶段）

- `infer_stage1_retrieve_generate.py`
  - 阶段1：LoRA ON + 检索 forward
  - 阶段2：LoRA OFF + 原生 generation forward
  - 明确借鉴 Hydra 的“模式切换”思想，但实现针对本项目 ColQwen3 Stage1 适配

---

## 5. 与 `colpali` / `hydra` 的关系（借鉴点）

### `colpali/`（基础能力与实现来源）

你当前主线明显复用了/借鉴了以下思路：

- ColBERT late interaction 损失（本仓通过本地文件加载 `ColbertLoss`）
- ColQwen 系模型与 processor 设计方式
- LoRA 检索训练参数风格（温度、投影头、目标模块等）
- 数据训练配方（colpali + visrag + vdr 系组合）

此外，`colpali/colpali_engine/models/qwen3/colqwen3/merge_colqwen3.py` 体现了你对 Qwen3-VL 与 Qwen3-Embedding 权重融合路径的学习与吸收（含 `alpha` 插值、投影头随机初始化、merge report）。

### `hydra/`（范式与训练策略参考）

你当前主线借鉴但未直接等同复用 Hydra 的部分包括：

- 检索/生成双模式切换思想（adapter ON/OFF）
- 训练调度中的 warmup + cosine 风格
- 基于 Qwen 家族做检索和生成协同的工程拆分方式

`hydra/` 目录保留其独立训练、评测、pipeline 代码，主要是供对照与学习，不是本仓默认训练入口。

---

## 6. 训练数据最小字段约定

训练集建议满足：

- `query`: `str`
- `image`: `datasets.Image` 兼容对象（或可转 PIL）
- `image_filename`: `str`（建议全局唯一）

推荐附加：

- `source`: `str`
- `lang`: `str`

---

## 7. 常用命令

### 一键三阶段训练

```bash
bash scripts/run_three_stage_training.sh
```

### 仅跑 Stage1

```bash
bash scripts/run_stage1_mpinfoNCE_causal.sh
```

### ViDoRe 评测（4 GPU）

```bash
bash scripts/run_v1_eval_4gpu.sh
bash scripts/run_v2_eval_4gpu.sh
```

### PDF 页面索引与检索

```bash
python pdf_page_retrieval.py build --pdf ./docs/example.pdf --index ./index/example.pt
python pdf_page_retrieval.py query --index ./index/example.pt --question "这个文档讲了什么？"
```

### 检索后生成（交互）

```bash
python infer_stage1_retrieve_generate.py \
  --index ./index/example.pt \
  --model-path ./models/base_models/qwen3-vl-4b-instruct \
  --adapter-path ./outputs/stage1_base_retriever/adapter_latest
```

---

## 8. 输出目录约定（当前实现）

- `outputs/pipeline/`：三阶段流水线中间产物与报告
- `outputs/stage1_*` / `outputs/stage2_*`：训练 adapter 与状态文件
- `outputs/*eval*`：评测分片日志与汇总指标
- `index/`：PDF 检索索引文件（`.pt`）

---

## 9. 一句话总结

`pipeline/ + scripts/` 是你当前项目的可运行主线；`colpali/ + hydra/` 是你为主线持续演进提供算法与工程参考的“技术底座与对照组”。
