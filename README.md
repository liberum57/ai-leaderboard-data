# AI Leaderboard Data

基于 GitHub Actions 的极简纯净开源数据底座：每天北京时间 `06:17`（UTC `22:17`）与 `18:37`（UTC `10:37`）双低峰自动拉取 **Artificial Analysis 官方免费 API** 与 **Arena 官方 Hugging Face Parquet 数据集**，清洗对齐去重后输出唯一一份零冗余静态 JSON 文件 [`data/leaderboard.json`](data/leaderboard.json)（仅含 `meta` 与 `models`），供任何外部前端或应用自由读取、筛选与建榜。

## 前端直连数据地址

- **jsDelivr CDN（推荐，全球加速、每次更新后自动刷新缓存）：**
  ```text
  https://cdn.jsdelivr.net/gh/liberum57/ai-leaderboard-data@main/data/leaderboard.json
  ```
- **GitHub Pages 官方静态直链（备用，免 CDN 缓存刷新依赖）：**
  ```text
  https://liberum57.github.io/ai-leaderboard-data/data/leaderboard.json
  ```
- **GitHub Raw 直链（备用 / 手动强制刷新）：**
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

## JSON 结构与前端调用示例

`data/leaderboard.json` 采用极简双键结构，**零重复数据**：

- **`meta`**：更新时间 `updated_at_utc`、双源健康状态与发榜日期 `sources.aa` / `sources.arena`、总数与匹配率、各标签计数 `tag_counts`、厂商色板目录 `creators` 及官方合规署名 `attribution`。
- **`models`**：按综合智能指数降序排列的活跃评测模型总表。每条模型包含：
  - 基本信息：`id`、`name`、`base_name`、`effort_tier`、`available_tiers`、`creator`、`creator_color`、`release_date`
  - AA 指标：`aa.intelligence_index`、`aa.rank`、`aa.index_total_cost_usd`
  - Arena 指标：`arena`（未上榜为 `null`，上榜含 `score`、`rank`、`model_name`、`rating_lower`、`rating_upper`、`vote_count`、`license`、`match_type`）
  - 速度指标（`performance_v3`）：`performance.output_tokens_per_second`、`time_to_first_token_seconds`、`time_to_first_answer_token_seconds`、`speed_rank`
  - 价格指标（美元 / 1M tokens）：`pricing.input_per_1m`、`output_per_1m`、`blended_3to1_per_1m`、`cache_hit_per_1m`、`cache_write_per_1m`
  - 客观标签：`tags.is_chinese`、`is_open_weights`、`is_reasoning`、`is_new`、`is_divergent`（基于同池相对排名差 `abs_cohort_rank_gap >= 10`）
  - 对比与性价比：`comparison`（两榜原始排名差与同池相对排名差）、`metrics`（`value_score`、`value_rank`、`intelligence_per_dollar`）

```js
const url = 'https://cdn.jsdelivr.net/gh/liberum57/ai-leaderboard-data@main/data/leaderboard.json';
const { meta, models } = await fetch(url).then((r) => r.json());

// 调用方按需自由切片、筛选与排序
const top36 = models.slice(0, 36);
const chineseModels = models.filter((m) => m.tags.is_chinese);
const openWeights = models.filter((m) => m.tags.is_open_weights);
const byArena = models.filter((m) => m.arena).sort((a, b) => b.arena.score - a.arena.score);
const bySpeed = models
  .filter((m) => m.performance.output_tokens_per_second != null)
  .sort((a, b) => b.performance.output_tokens_per_second - a.performance.output_tokens_per_second);
```

## 项目结构

```text
.
├── .github/workflows/
│   ├── update-leaderboard.yml                # 每日北京时间 06:17 / 18:37 双低峰自动拉取、提交、刷新 CDN 与故障 Issue 告警
│   └── ci-tests.yml                          # 代码/配置变更时自动跑离线单元测试
├── config/model_map.json                     # 模型对齐映射、推理档位合并与标签规则
├── data/leaderboard.json                     # 极简静态排行榜 JSON（meta + models）
├── scripts/fetch_leaderboard.py              # 主抓取、清洗、合并与双轨容错脚本
├── tests/test_leaderboard.py                 # 离线单元与双轨容错回归测试（零外部请求）
├── requirements.txt                          # 极简 Python 依赖（仅 requests / pyarrow，零 pandas）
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

# 运行离线单元测试（零第三方依赖、无需 API Key、零网络请求）
python -m unittest discover -s tests -v

# 可选调试命令
python scripts/fetch_leaderboard.py --inspect-aa
python scripts/fetch_leaderboard.py --inspect-arena
python scripts/fetch_leaderboard.py --dry-run
python scripts/fetch_leaderboard.py --simulate-aa-fail --dry-run
python scripts/fetch_leaderboard.py --simulate-arena-fail --dry-run
```

## GitHub Secret 配置方法

1. 打开仓库 **Settings** → **Secrets and variables** → **Actions**。
2. 点击 **New repository secret**，添加 `AA_API_KEY`（你的 Artificial Analysis API Key）。
3. 进入 **Actions** → **Update AI Leaderboard Data** → 点击 **Run workflow** 可随时手动触发；日常每天北京时间 `06:17`（`cron: '17 22 * * *'`，UTC `22:17`）与 `18:37`（`cron: '37 10 * * *'`，UTC `10:37`）双低峰自动运行并在推送后秒级刷新 jsDelivr CDN 缓存。

## 双轨独立容错与自动告警机制

- 运行前先读取旧版 `data/leaderboard.json`，AA 与 Arena 独立拉取、独立捕获异常：
  - **AA 失败**：保留旧数据中的 AA 字段，仅刷新 Arena 数据（新拉取的 Arena 开源协议仍可自动生效）。
  - **Arena 失败**：保留旧数据中的 Arena 字段，仅刷新 AA 数据。
  - **双源均失败、有效模型数不足 10 条、或相对旧榜异常腰斩（保留率 < 50%）**：报错退出，绝不清空或截断覆盖现有 `data/leaderboard.json`。
- **原生故障与退化告警**：任意单源降级、双源失败、推送失败、Arena 超 45 天未发新榜或匹配率跌破 25% 时，工作流会自动在仓库创建/更新带 `sync-alert` 标签的 `[Alert] AI Leaderboard Sync Degraded` Issue（故障升级时追加评论触发邮件提醒）；完全恢复正常后自动关闭。

## 长期运维排障速查（未来收到告警邮件时看这里）

| 告警现象 / 场景 | 排查命令或操作 | 需要改的文件 |
| --- | --- | --- |
| `AA API returned HTTP 401/403` | 到 GitHub 仓库 `Settings → Secrets → Actions` 更新 `AA_API_KEY` | 无需改代码 |
| `0 have an intelligence_index` / AA 改字段名 | 本地跑 `python scripts/fetch_leaderboard.py --inspect-aa` 查看新字段 | `scripts/fetch_leaderboard.py`（`parse_aa_item`） |
| Arena Parquet 404 或列名变更 | 本地跑 `python scripts/fetch_leaderboard.py --inspect-arena` 检查结构 | `config/model_map.json` 或 `ARENA_*_CANDIDATE_COLS` |
| 某热门新模型未匹配或标签需微调 | 优先只加配置，改完跑 `python -m unittest discover -s tests -v` | 仅 `config/model_map.json` |
| Python / Actions 大版本到期（2030 年后） | 升级运行时版本即可 | `.github/workflows/*.yml` |

## 数据来源与开源协议

- **代码与配置**：基于 [MIT License](LICENSE) 开源。
- **评测数据署名**：
  - Intelligence Index、输出速度（`performance_v3`）及 API 定价数据归属 [Artificial Analysis](https://artificialanalysis.ai)（Free Data API v2）。
  - 人类偏好文本榜评分与排名数据归属 [Arena (`lmarena-ai/leaderboard-dataset`)](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset)（CC-BY-4.0）。
