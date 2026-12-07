# 项目说明（给 AI 助手看的）

本项目是 `ai-leaderboard-data`（公开开源仓库，MIT 协议）：通过 GitHub Actions 每天双低峰自动拉取 **Artificial Analysis Free API v2** 与 **Arena 官方 Hugging Face Parquet 数据集**，清洗对齐后生成极简零冗余静态 JSON `data/leaderboard.json`，供外部前端经 jsDelivr CDN / GitHub Pages 直接读取。

## 常用命令

- 运行离线单元测试（零第三方依赖、无需 API Key、零网络请求，改代码/配置后必跑）：
  ```bash
  python -m unittest discover -s tests -v
  ```
- 仅拉取/校验源结构（调试用）：
  ```bash
  python scripts/fetch_leaderboard.py --inspect-aa
  python scripts/fetch_leaderboard.py --inspect-arena
  ```
- 本地试跑（不覆盖仓库数据）：
  ```bash
  python scripts/fetch_leaderboard.py --dry-run
  python scripts/fetch_leaderboard.py --simulate-aa-fail --dry-run
  python scripts/fetch_leaderboard.py --simulate-arena-fail --dry-run
  ```

## 核心架构与红线

1. **公开仓库隐私红线**：本仓为公开仓库，严禁写入任何个人本地路径、私人信息或 `AA_API_KEY`（API Key 仅通过环境变量 / GitHub Actions Secret 注入）。
2. **极简依赖原则**：保持 `requirements.txt` 极简（仅 `requests` / `pyarrow`，**严禁引入 `pandas` 等重依赖**）；离线测试 `tests/test_leaderboard.py` 必须保持零外部网络请求与零额外依赖。
3. **数据源与字段红线**：
   - 纯官方源，禁止引入网页爬虫。
   - Artificial Analysis 速度与延迟指标**严格只读 `performance_v3`**，不得回退读取已废弃的旧 `performance` 字段。
   - 保持 `data/leaderboard.json` 极简双键结构（仅 `meta` 与 `models`），避免新增破坏前端兼容性的字段变更。
4. **双轨独立容错保护**：
   - 严禁削弱单源降级保护（AA 或 Arena 单源失败时保留旧数据中对应字段）以及异常熔断保护（双源全败、有效模型数 < 10、或相对旧榜保留率 < 50% 时拒绝覆盖 `data/leaderboard.json`）。
5. **配置优先于改代码**：
   - 若仅是新模型名称对齐、推理档位合并或标签微调，**优先修改 `config/model_map.json`**，尽量不动 `scripts/fetch_leaderboard.py`。
6. **变更前验证**：
   - 每次修改 `scripts/`、`config/` 或 `tests/` 后，必须运行 `python -m unittest discover -s tests -v` 并全部通过后再提交。
