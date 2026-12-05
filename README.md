# Chess-Tutor · AI 国际象棋逐步复盘教练

基于 **「计算评估层（Stockfish 19 + ECO） -> 棋局语义提取层（python-chess + SEE） -> 叙事与导演层（deepseek-flash + 合法性护栏）」** 三层解耦架构的 Web 复盘教练应用。

详细技术规范与架构设计请见 [DESIGN.md](./DESIGN.md)。

## 核心特性（MVP 已实现）

- **零空间幻觉三层架构**：LLM 不接触原始 FEN、不自行算棋；所有开局、常规步意图、战术模式、箭头坐标与支线变化均由 `Stockfish + python-chess` 确定性提取并经 `CommentaryValidator` 逐幕校验。
- **常规步具体意图标注**：内置 9 类确定性意图检测（预防性透气/封锁跳点如 `h3` 防 `Bg4`、护子解围、抢占开放/半开放线、前哨格、双车贯通、基于引擎 PV 的两步调子预判等），搭配柔和蓝色箭头，杜绝空洞套话。
- **关键步多幕分镜与支线推演**：漏着 (`??`) / 失误 (`?`) / 唯一解 (`!`) / 妙手 (`!!`) 自动展开 2~3 幕分镜，支持 `after_move`（实战惩罚推演）与 `before_move`（退回走子前盘面对比正解），默认定格等待玩家手动点击步进或自动演示，随时一键回到主线。
- **自由试下沙盒**：复盘任意时刻可直接在棋盘上合法拖拽棋子自由探索新变化，不污染主线与分镜。
- **本地 SHA-256 缓存与极速流式推送**：SSE 渐进绘制期望胜率曲线、首段高优直推与远端点击动态插队；相同棋谱本地缓存 0 秒瞬开。
- **可扩展教练人格**：默认启用「温和鼓励型私教」，已在 `backend/app/director/personas.py` 抽象 `CoachPersona` 注册表便于后续人格调教。

## 快速启动

### 1. 准备资产（首次运行）

```powershell
cd backend
.\.venv\Scripts\python.exe scripts\setup_assets.py
```

脚本会自动下载官方 Stockfish 二进制至 `backend/bin/stockfish/` 并编译 Lichess 离线 ECO 开局索引。

API Key 配置优先级：环境变量 `DEEPSEEK_API_KEY`（或项目根目录 `.env`） > 本地 `api/deepseek-api.txt`（已纳入 `.gitignore` 保护）。

### 2. 启动前后端开发服务

一键启动脚本（在项目根目录执行）：

```powershell
.\start_dev.ps1
```

或分别在两个终端运行：

```powershell
# 终端 1：后端 FastAPI (http://127.0.0.1:8000)
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000

# 终端 2：前端 Vite (http://localhost:5173)
cd frontend
npm run dev
```

打开浏览器访问 `http://localhost:5173` 即可导入 PGN 或一键体验内置的 4 盘经典示范对局。

## 键盘快捷键

- `←` / `→`：主线上一步 / 下一步
- `Home` / `End`：跳至开局 / 终局
- `Esc`：从支线或自由试下沙盒一键回到主线
- `F`：翻转棋盘黑白视角

## 运行测试与 CLI 验收工具

```powershell
cd backend
# 运行全量单元测试（SEE、Win% 分类、战术识别、常规意图、防幻觉校验器、API 路由）
.\.venv\Scripts\pytest.exe -v

# M1 命令行验收工具（无需调用 LLM，检查引擎与语义提取输出）
.\.venv\Scripts\python.exe scripts\inspect_game_cli.py --sample opera_game
```
