# AI Leaderboard Data

基于 GitHub Actions 的全自动开源数据仓库：每天北京时间早上 `08:00` 自动从 **Artificial Analysis 官方免费 API** 与 **Arena 官方 Hugging Face Parquet 数据集**拉取最新评测数据，清洗对齐并生成静态 JSON 文件 [`data/leaderboard.json`](data/leaderboard.json)，供外部前端排行榜直接读取。

## 前端直连数据地址

- **jsDelivr CDN（推荐，全球加速、国内稳定）：**
  ```text
  https://cdn.jsdelivr.net/gh/liberum57/ai-leaderboard-data@main/data/leaderboard.json
  ```
- **GitHub Raw 直链（无 CDN 缓存延迟）：**
  ```text
  https://raw.githubusercontent.com/liberum57/ai-leaderboard-data/main/data/leaderboard.json
  ```

## 数据源说明（纯官方源，零网页爬虫）

- **Artificial Analysis Free API v2**：`GET https://artificialanalysis.ai/api/v2/language/models/free`（分页拉取全量）
  - 输出速度与延迟**严格仅读取 `performance_v3`**（`mean_output_tokens_per_second` 等，不读取废弃的旧 `performance` 字段）。
  - 3:1 混合单价自算公式：`(3 * input_price + 1 * output_price) / 4`（美元 / 1M tokens）。
- **Arena 官方数据集（`lmarena-ai/leaderboard-dataset`，CC-BY-4.0）**：
  - 直接下载官方 Parquet 文件，避开 `datasets-server` 429 限流，并内置 HF Tree API 多分片 404 自动发现兜底。
  - 默认采用与 Arena 官网默认文本榜一致的 `text_style_control`（`category == "overall"`），可在 [`config/model_map.json`](config/model_map.json) 中切换为原始 `text` 榜。

## JSON 结构与前端小榜接入说明

`data/leaderboard.json` 包含 4 个顶层键：

- **`meta`**：更新时间 `updated_at_utc`、双源健康状态 `sources.aa` / `sources.arena`、匹配率统计、各标签计数 `tag_counts`、厂商目录 `creators`（含品牌色与国产标记）、未匹配精选模型巡检列表 `unmatched_featured_models` 及官方合规署名 `attribution`。
- **`featured`**：默认按综合智能指数排序的前 **36 款**核心精选模型完整对象。
- **`rankings`**：已预排序好的 **10 个小榜单模型 `id` 数组**，前端配合 `models` 建索引即可一键渲染各小榜卡片：
  - `overall_aa`（综合智能榜）
  - `overall_arena`（Arena 人类盲测榜）
  - `chinese`（国产厂商榜）
  - `open_weights`（开源权重榜）
  - `reasoning`（推理模型榜）
  - `value`（综合性价比榜）
  - `speed`（生成速度榜，基于 `performance_v3`）
  - `latest`（按发布日期最新榜）
  - `new_releases`（近 30 天新发布榜）
  - `divergent`（两榜分歧最大榜，按同池相对排名差排序）
- **`models`**：全量去重后的活跃评测模型对象数组（每条均含 `aa`、`arena`、`pricing`、`performance` 含 `speed_rank`、`tags`、`comparison` 含官方排名差与同池相对排名差、`metrics` 含 `value_score` 与 `value_rank`）。

### 前端读取示例

```js
const url = 'https://cdn.jsdelivr.net/gh/liberum57/ai-leaderboard-data@main/data/leaderboard.json';
const data = await fetch(url).then((r) => r.json());
const byId = Object.fromEntries(data.models.map((m) => [m.id, m]));

// 直接获取各小榜 Top 10
const chineseTop10 = data.rankings.chinese.slice(0, 10).map((id) => byId[id]);
const speedTop10 = data.rankings.speed.slice(0, 10).map((id) => byId[id]);
const valueTop10 = data.rankings.value.slice(0, 10).map((id) => byId[id]);
```

## 项目结构

```text
.
├── .github/workflows/update-leaderboard.yml  # 每日北京时间 08:00 自动拉取并提交
├── config/model_map.json                     # 模型对齐映射、推理档位合并与标签规则
├── data/leaderboard.json                     # 前端直读静态排行榜 JSON
├── scripts/fetch_leaderboard.py              # 主抓取、清洗、合并与双轨容错脚本
├── requirements.txt                          # 精简 Python 依赖
└── README.md
```

## 本地运行与调试

```powershell
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 注入 AA_API_KEY 并生成 data/leaderboard.json
$env:AA_API_KEY = "your_artificial_analysis_api_key"
python scripts/fetch_leaderboard.py

# 可选调试命令
python scripts/fetch_leaderboard.py --inspect-aa
python scripts/fetch_leaderboard.py --inspect-arena
python scripts/fetch_leaderboard.py --dry-run
python scripts/fetch_leaderboard.py --simulate-aa-fail --dry-run
python scripts/fetch_leaderboard.py --simulate-arena-fail --dry-run
```

## GitHub Secret 配置方法

1. 打开仓库 **Settings** → **Secrets and variables** → **Actions**。
2. 点击 **New repository secret**，添加：
   - **Name**: `AA_API_KEY`
   - **Secret**: 你的 Artificial Analysis API Key
3. 进入 **Actions** → **Update AI Leaderboard Data** → 点击 **Run workflow** 可随时手动触发；日常每天北京时间 `08:00`（`cron: '0 0 * * *'`）自动运行并在 Summary 面板输出巡检报告。

## 双轨独立容错机制

- 运行前先读取旧版 `data/leaderboard.json`，AA 与 Arena 独立拉取、独立捕获异常：
  - **AA 失败**：保留旧数据中的 AA 字段，仅刷新 Arena 分数、排名及分歧指标。
  - **Arena 失败**：保留旧数据中的 Arena 字段，仅刷新 AA 数据。
  - **双源均失败或有效模型数不足 10 条**：报错退出，绝不清空或覆盖现有 `data/leaderboard.json`。
- 数据无实质变更时自动跳过写入与提交，避免产生无意义 commit。

## 数据来源与署名

- Intelligence Index、输出速度（`performance_v3`）及 API 定价数据来自 [Artificial Analysis](https://artificialanalysis.ai)（Free Data API v2）。
- 人类偏好文本榜评分与排名数据来自 [Arena (`lmarena-ai/leaderboard-dataset`)](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset)（CC-BY-4.0）。
