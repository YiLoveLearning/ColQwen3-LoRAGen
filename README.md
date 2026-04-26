# ColQwen3-LoRAGen

一个面向复杂 PDF / 文档图像的视觉检索工程项目。  
项目基于 `Qwen3-VL-4B-Instruct + LoRA` 构建 ColBERT 风格多向量检索器，覆盖数据准备、分布式训练、离线评测、PDF 页面级索引检索，以及细粒度内容定位与高亮的完整链路。

这个仓库的重点不是“做一个能回答问题的 Demo”，而是把一条更有工程含量的主线打通：

- 面向文档图像，而不是普通文本 RAG
- 不只找到相关页面，还尽量定位到页面中的具体内容区域
- 从训练、评测到应用全部可运行，而不是停留在论文复现或 Notebook 演示

---

## 项目亮点

- **单模型双头视觉语言框架**：基于 `Qwen3-VL-4B-Instruct` 在同一模型内同时承载检索与生成能力，用“检索头 + 原生生成头”的方式替代传统双模型 RAG 组合。
- **显存占用更友好，部署门槛更低**：对比传统双模型 RAG 方案，单模型部署峰值显存由 **17,913 MB** 降至 **10,496 MB**，下降约 **41%**，单张 `RTX 4070` 即可完成检索部署。
- **视觉文档检索而非文本检索**：输入是 PDF 页面图像，核心问题是“如何从复杂页面中找对内容”，而不是只在纯文本块上做向量召回。
- **ColBERT 风格多向量检索器落地到 Qwen3-VL**：基于 `Qwen3-VL-4B-Instruct` 增加检索投影头，并用 LoRA 做参数高效训练。
- **完整工程闭环**：包含数据整理、三阶段训练 pipeline、ViDoRe V1/V2 评测、PDF 建索引、在线查询、结果定位与高亮。
- **有可量化的检索结果**：在 ViDoRe V1 / V2 上完成检索评测，平均 `nDCG@5` 达到 **0.8833 / 0.6086**，说明这套方案不仅能跑通，而且在公开 benchmark 上有可汇报的效果。
- **训练链路具备工程化设计**：支持 DDP、多卡负样本聚合、多正样本 InfoNCE、显存探测、断点恢复、私有数据 replay 混训。
- **可解释性不是停留在文字说明，而是落到证据定位**：在页面召回后，MinerU进行面块抽取、检索热力图与Block融合打分、候选证据筛选，以及 overlay / crop 可视化输出，让结果不仅是“回答了什么”，还尽量回答“内容大概出现在页内哪里”。

---

## 这个项目想解决什么问题

很多文档问答系统在面对真实 PDF 时会遇到几个典型问题：

- 页面是图像化布局，信息并不天然是干净的纯文本
- 关键信息可能只出现在表格、图示、局部段落或小区域中
- 单纯“检索到一页”还不够，很多场景还需要进一步说明“信息大概在哪”
- 传统双模型 RAG 通常需要分别维护检索模型和生成模型，部署与显存成本较高

这个项目的目标，就是把这些问题拆成一条可运行的工程链路：

1. 把 PDF 渲染成页面图像，并编码成检索索引
2. 把用户问题编码成多向量表示，对页面做召回
3. 在召回结果上进一步做细粒度内容定位
4. 通过高亮、裁剪和结构化输出提升可解释性
5. 用单模型双头设计尽量降低部署复杂度和显存压力

---

## 为什么采用单模型双头，而不是传统双模型 RAG

这个项目里一个我比较看重的设计选择，是基于 `Qwen3-VL-4B-Instruct` 实现**单模型双头视觉语言框架**：

- 检索阶段：开启 LoRA，并使用自定义检索头输出多向量 embedding
- 生成阶段：关闭 LoRA，切回模型原生生成头完成回答

这样做的好处有两个：

- **工程结构更简单**：不需要分别维护检索模型和生成模型之间的加载、切换和部署逻辑
- **显存更友好**：对比传统双模型 RAG 方案，单模型部署峰值显存由 **17,913 MB** 降至 **10,496 MB**，下降约 **41%**

这意味着在个人开发者或显存受限环境下，单张 `RTX 4070` 就可以完成文档检索实验和部署，对很多学习者和求职者都更友好。

---

## 系统总览

```mermaid
flowchart LR
    A["多源训练数据"] --> B["统一数据格式"]
    B --> C["Stage0: 显存探测"]
    C --> D["Stage1: 公共数据训练"]
    D --> E["Stage2: 私有数据 + Replay"]
    E --> F["ViDoRe V1/V2 评测"]

    G["PDF 文档"] --> H["页面渲染"]
    H --> I["页面向量索引 (.pt)"]
    J["用户问题"] --> K["单模型检索编码"]
    K --> L["页面召回 Top-K"]
    I --> L
    L --> M["页内区域打分 / 定位"]
    M --> N["高亮 / 裁剪 / 结构化结果"]
    L --> O["切回生成头"]
    O --> P["生成回答"]
```

---

## Demo

下面是项目的端到端演示，展示了 `Question -> Retrieve -> Answer -> Ground` 的完整流程。

![Tomoro Demo](assets/demo/storyboard-demo.gif)

---

## 核心能力

### 1. 检索模型训练

核心训练入口是 `cli/train_colqwen3_lora_ddp.py`，主要特性包括：

- 基于 `AutoModelForImageTextToText` 动态安装检索头
- 使用 LoRA 对主干关键投影层做参数高效微调
- 支持可选的双向注意力补丁
- DDP 下跨卡 `all_gather` 文档向量，构建全局负样本
- 支持多正样本 InfoNCE
- 在训练时强约束 `image_filename` 的全局唯一性，减少伪负样本污染
- 支持 `adapter / optimizer / scheduler / scaler / epoch / step` 级别的断点恢复

### 2. 单模型双头推理

`cli/infer_stage1_retrieve_generate.py` 体现了这个项目比较有代表性的工程设计：

- 阶段 1：LoRA ON，检索头 ON，用于文档检索
- 阶段 2：LoRA OFF，切回原生 generation head，用于生成回答

这个设计的核心价值不是“技巧”，而是它把检索与生成尽量统一到了同一个视觉语言模型里，使训练逻辑、推理路径和部署资源之间形成了更好的平衡。

### 3. 三阶段自动化训练 Pipeline

`pipeline/run_three_stage_pipeline.py` 把训练流程拆成三个阶段：

- **Stage0**：自动探测显存上限：单卡 batch size 和梯度累积步数
- **Stage1**：合并公开训练集，训练基础文档检索器
- **Stage2**：私有数据继续训练，并混入一定比例公共数据 replay，降低遗忘

这部分体现的重点不只是“能训通”，而是尽量把训练流程做成可重复执行、可回溯、可迁移。

### 4. 离线评测

仓库提供两类评测入口：

- `cli/eval_vidore_v1_colqwen3.py`
- `cli/eval_vidore_v2_colqwen3.py`

支持在本地离线数据上评测，也支持多卡切片执行后自动汇总结果。  
当前实验结果上，在 ViDoRe V1 / V2 上的平均 `nDCG@5` 分别达到 **0.8833** 和 **0.6086**。  
这让项目不只是“看起来能跑”，而是具备了相对规范的 benchmark 验证路径和可汇报的量化结果。

### 5. PDF 页面级索引与检索

`cli/pdf_page_retrieval.py` 负责：

- 将 PDF 渲染为页面图像
- 对每一页编码并保存为 `.pt` 索引
- 根据问题检索最相关页面

这是整个项目从“训练工程”走向“可用工具”的关键一步。

### 6. 细粒度内容定位与高亮

这一部分不是简单地“把相关页截图出来”，而是有一条相对完整的证据定位链路：

1. **先抽取页面候选块**  
   对召回后的页面，优先尝试用 `MinerU` 提取 layout blocks；如果不可用，则回退到 `PyMuPDF` 的文本块抽取。这样至少能稳定得到页内的候选区域。

2. **再结合检索热力信息做块级打分**  
   检索模型不仅返回页面级相关性，还可以在页面图像上生成 query-to-patch similarity heatmap。随后把块的 bbox 投影到 heatmap 上，计算 `patch_mean`、`patch_top20` 和最终 `patch_score`，用于给候选块排序。

3. **如果没有热力图，就退回到文本重叠打分**  
   当 patch heatmap 不可用时，会退回到 query / answer 与块文本的 overlap 打分，包括 query overlap、answer overlap、phrase match 和长度惩罚，保证这条链路不会因为某个模块缺失而完全失效。

4. **把候选块交给 critic 做支持性判断**  
   对排序后的候选块，会生成整页 overlay 图，并把块的 bbox、文本和最终答案一起交给 `EvidenceSupportCritic`。critic 负责判断哪些块是真正支持答案的，哪些只是相关但不构成证据。

5. **对表格、图片等大块区域再做一次 OCR 细化**  
   如果某个被支持的块是 `image` 或 `table` 这类大区域，会继续用 `MinerU OCR` 或 `RapidOCR` 从该区域中提取更细的 text spans，再让 critic 重新筛一遍，尽量把证据收缩到更具体的位置。

6. **最后输出可视化结果而不是只留日志**  
   最终会输出整页 overlay 图、局部 crop 图和结构化 JSON，方便直接展示“答案来自哪一页、哪一块、为什么这块被认为是支持证据”。

这部分是我认为项目最适合对外展示的能力之一，因为它体现的不是单纯的生成能力，而是把**检索相关性、版面结构、局部热力信息和证据可视化**串成了一条完整链路。

---

## 适合优先阅读的代码

如果你想快速理解这个项目，建议按下面顺序看：

1. `cli/train_colqwen3_lora_ddp.py`  
   看训练主逻辑、检索头安装方式、LoRA 注入和 DDP 训练细节。

2. `cli/infer_stage1_retrieve_generate.py`  
   看单模型双头如何在检索模式与生成模式之间切换，以及它为什么能比传统双模型方案更省资源。

3. `pipeline/run_three_stage_pipeline.py`  
   看我如何把显存探测、数据准备、Stage1/Stage2 训练串成自动流程。

4. `cli/pdf_page_retrieval.py`  
   看如何从 PDF 页面图像建立索引，并完成页面级召回。

5. `grounded_qa/`  
   这是在主线检索能力之上做的扩展模块，包含证据块抽取、critic、可视化等逻辑。

---

## 仓库结构

### 当前主线

- `cli/train_colqwen3_lora_ddp.py`：核心训练入口
- `pipeline/`：三阶段自动化训练与数据准备
- `scripts/`：常用训练、评测、实验脚本
- `cli/eval_vidore_v1_colqwen3.py`：ViDoRe V1 评测入口
- `cli/eval_vidore_v2_colqwen3.py`：ViDoRe V2 评测入口
- `cli/pdf_page_retrieval.py`：PDF 页面建索引与检索
- `cli/infer_stage1_retrieve_generate.py`：单模型双头的两阶段检索 / 生成推理
- `grounded_qa/`：证据块抽取、评分、可视化等扩展能力

---

## 常用命令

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

### PDF 页面建索引

```bash
python -m cli.pdf_page_retrieval build \
  --pdf ./docs/example.pdf \
  --index ./index/example.pt
```

### PDF 页面检索

```bash
python -m cli.pdf_page_retrieval query \
  --index ./index/example.pt \
  --question "这个文档讲了什么？"
```

### 检索后生成

```bash
python -m cli.infer_stage1_retrieve_generate \
  --index ./index/example.pt \
  --model-path ./models/base_models/qwen3-vl-4b-instruct \
  --adapter-path ./outputs/stage1_base_retriever/adapter_latest
```

### 细粒度证据输出

```bash
python -m cli.page_grounded_qa \
  --index ./index/example.pt \
  --question "请回答这个问题，并给出证据区域"
```

---

## 训练数据约定

训练集最少需要这些字段：

- `query`: `str`
- `image`: `datasets.Image` 兼容对象，或可转换为 `PIL.Image`
- `image_filename`: `str`，建议全局唯一

推荐附加字段：

- `source`: `str`
- `lang`: `str`

---

## 输出目录约定

- `outputs/pipeline/`：三阶段训练流程的中间产物与报告
- `outputs/stage1_*` / `outputs/stage2_*`：训练产出的 adapter 与状态文件
- `outputs/*eval*`：评测日志与汇总结果
- `outputs/grounded_qa/`：证据块、overlay、裁剪图等结构化输出
- `index/`：PDF 页面索引文件（`.pt`）

---

## 当前边界

为了让仓库主线尽量清晰，目前项目更偏脚本驱动和研究工程验证，暂时没有把重点放在：

- Web 服务 / 前端界面
- 一键 Docker 化部署
- 面向公众用户的产品化交互

如果你关心的是“一个人能否把复杂文档视觉检索项目从训练一路做到可解释应用”，这个仓库会比一个简单的在线 Demo 更有代表性。

---

## 一句话总结

这是一个把 `Qwen3-VL + LoRA + ColBERT 风格多向量检索` 落到复杂文档场景里的工程项目，重点展示的是：**单模型双头架构、显存友好的部署设计、训练与评测闭环，以及 PDF 页面级检索和页内细粒度定位与高亮能力。**
