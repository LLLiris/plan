# AI 数字藏品活动策划师 Agent

基于公司内部平台资料，构建一个面向数字藏品活动策划的 Agent。核心目标是：
- 回答和方案必须严格基于可追溯数据
- 同时融合静态资料（知识库）与动态行情（实时接口）
- 先取证据，再生成方案，避免无依据结论

## 1. 项目定位

本项目当前实现的是一个“数据上下文服务层”雏形：
- 静态层：Excel -> 向量索引 -> 语义检索
- 动态层：实时调用平台接口（apimall）获取交易与概览数据
- 聚合层：统一输出 `/api/planner/context` 给对话 Agent 使用

后续可平滑封装为 MCP Tool（如 `get_planner_context`）供多 Agent 复用。

## 2. 数据架构

### 2.1 静态数据（可索引）

数据来源：`source/*.xlsx`  
索引存储：`data/chroma`  
状态存储：`data/state`

已配置 Schema：
- `meta_product` -> `products`
- `platform_activity` -> `activities`
- `notice` -> `notices`
- `privilege_template` -> `privileges`
- `t_store` -> `stores`

### 2.2 动态数据（实时）

配置位于 `config/settings.yaml` 的 `dynamic_data`：
- `market_snapshot`: `/api/client-ubq-app/fun/me/summary`
- `trade_stat_agg`: `/api/client-ubq-app/merchant/getMetaNfrTradeStatAgg`
- `trade_stat_ranking`: `/api/client-ubq-app/merchant/searchMetaNfrTradeStat`

鉴权 token 通过环境变量注入：
- `token: "${UBQ_TOKEN}"`

## 3. 关键能力

- 增量索引：仅更新变更数据，Schema 变化时自动全量重建
- 语义检索：中文向量模型 `BAAI/bge-small-zh-v1.5`
- 动态拉取：按请求实时获取交易聚合和榜单
- 证据聚合：统一输出静态证据 + 动态快照 + 约束标记

`/api/planner/context` 返回中包含约束：
- `grounded_only: true`
- `citation_required: true`
- `no_unverified_claims: true`

## 4. 目录结构

```text
src/kb_agent/
  cli.py
  config_loader.py
  dynamic_provider.py
  indexer.py
  planner_context.py
  processor.py
  server.py
  state_store.py
  text_utils.py
  vector_store.py

config/
  settings.yaml
  schemas/*.yaml

scripts/
  run_server_stable.cmd
  run_index_stable.cmd
  selftest_api.py
  selftest_planner_context.py
```

## 5. 主要接口

- `POST /api/planner/context`：策划上下文聚合（核心）
- `POST /api/search`：按 collection 语义检索
- `POST /api/index`：触发索引
- `POST /api/upload`：上传 Excel
- `POST /api/append_data`：追加数据并可自动索引
- `GET /api/collections`：查看 schema/collection 映射

## 6. 快速开始

### 6.1 安装依赖

```bash
pip install -r requirements.txt
```

### 6.2 配置 token（Windows PowerShell）

```powershell
$env:UBQ_TOKEN="你的token"
```

### 6.3 启动服务

```bash
python run_server.py
```

默认端口由 `PORT` 环境变量控制（未设置时为 `8001`）。

## 7. 自动验收

已提供脚本：`scripts/selftest_planner_context.py`

```bash
python -m scripts.selftest_planner_context --store-no ST788805375300001640916645 --platform ubanquan --goal "为U-niverse设计7天促活活动方案" --top-k 3
```

通过标准示例：
- `[PASS] dynamic_snapshot.summary ok=true`
- `[PASS] dynamic_snapshot.trade_stat_agg ok=true`
- `[PASS] dynamic_snapshot.trade_stat_ranking ok=true`
- `[OK] planner context dynamic checks passed`
