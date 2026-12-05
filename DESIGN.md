# AI 国际象棋逐步复盘教练（Chess-Tutor）技术架构设计文档

> **文档状态**：Approved v1.1（决策已确认，进入 M1–M4 实现阶段）
> **定位**：可直接指导 M1–M4 工程落地的详细技术规范
> **核心铁律**：**零空间幻觉架构** —— LLM 严禁自行算棋、严禁脱离确定性特征凭空捏造棋盘坐标与箭头；一切战术事实、常规意图坐标及支线变化均由 `Stockfish + python-chess` 确定性提取与几何校验。

---

## 1. 系统整体架构与异步数据流设计

### 1.1 三层解耦流水线全景架构

系统严格遵循 **「计算评估层 -> 棋局语义提取层 -> 叙事与导演层」** 的单向事实约束流，并通过 `Repository` 与原子分析接口为远期规划（自由追问、人机对战、能力雷达图、持久化存储）预留清晰插槽：

```mermaid
flowchart TB
    subgraph Client["前端交互端 (React + TS + Vite)"]
        PGNInput["PGN 导入 / 内置名局选择"]
        WinChart["交互式期望胜率曲线 (Win% Chart)"]
        MoveList["主线棋谱与着法分类徽章"]
        BoardUI["Chessground 棋盘视图 + SVG 语义箭头"]
        CoachStage["AI 教练解说舞台 + Beat 分镜控制器"]
        StateMachine["三态复盘状态机 (MAINLINE / STORYBOARD / SANDBOX)"]
    end

    subgraph APIGateway["FastAPI 异步网关与任务编排层"]
        ImportAPI["POST /api/games (秒级解析与任务创建)"]
        SSEStream["GET /api/games/{id}/stream (SSE 渐进推送)"]
        PriorityAPI["POST /api/games/{id}/prioritize (跨段跳转插队)"]
        WhatIfStub["[远期扩展] POST /api/positions/what-if (自由追问接口)"]
        TaskOrchestrator["ChunkOrchestrator (优先级队列 + 异步流水线)"]
        Repo["GameRepository 抽象层 (MVP: 内存+本地JSON缓存 / 远期: PostgreSQL)"]
    end

    subgraph Layer1["第 1 层：计算与评估层 (Engine Layer)"]
        SFPool["Stockfish 异步常驻进程池 (MultiPV 2~3, NNUE)"]
        WinModel["Lichess Logistic Win% 转换与地平线一致性修正"]
        Classifier["着法六分类器 (开局/常规/不精准/失误/漏着/唯一解与妙手)"]
        ECOBook["离线 ECO 开局库匹配器 (Lichess chess-openings)"]
    end

    subgraph Layer2["第 2 层：棋局语义提取层 (Symbolic Feature Extractor)"]
        BoardDiff["board_diff: 攻防位棋盘差分 + SEE 静态交换评估"]
        TacticsDet["tactics_detector: 牵制/捉双/串击/闪击/悬子/杀棋威胁"]
        IntentTag["intent_tagger: 9 类常规步具体意图检测"]
        PVDiff["pv_comparator: 实战惩罚分支 vs 最佳分支 3~5 步对比"]
        Salience["salience_filter: 显著性评分降噪 + 合法箭头候选白名单"]
    end

    subgraph Layer3["第 3 层：叙事与导演层 (LLM Coach & Director)"]
        ChunkBuilder["Soft-Boundary 分段组装器 + 滚动局势摘要"]
        LLMClient["OpenAI Async SDK -> deepseek-flash (动态开关 Thinking)"]
        Validator["CommentaryValidator: python-chess 坐标与支线合法性护栏"]
        FallbackGen["确定性模板降级生成器 (零白屏容错)"]
    end

    PGNInput --> ImportAPI
    ImportAPI --> ECOBook
    ImportAPI --> TaskOrchestrator
    TaskOrchestrator --> SFPool
    SFPool --> WinModel --> Classifier
    Classifier --> BoardDiff
    BoardDiff --> TacticsDet & IntentTag & PVDiff
    TacticsDet & IntentTag & PVDiff --> Salience
    Salience --> Repo
    Salience --> ChunkBuilder
    ChunkBuilder --> LLMClient --> Validator
    Validator -- "校验失败局部降级" --> FallbackGen
    Validator --> Repo
    Repo --> SSEStream
    SSEStream --> WinChart & MoveList & CoachStage
    PriorityAPI --> TaskOrchestrator
    CoachStage <--> StateMachine <--> BoardUI
```

### 1.2 端到端异步数据流与“秒开体验”时序设计

一盘标准对局通常包含 60~90 个半回合（Ply）。若等待全盘引擎分析 + 全盘 LLM 生成完毕再渲染，首屏耗时将高达 25~40 秒。为此我们设计 **四波渐进式流式管线（Wave Pipeline）**：

- **Wave 0（同步响应，< 80ms）**：解析校验 PGN，提取对局元信息、全盘 FEN 序列与 ECO 开局理论步标记，立即返回前端渲染棋盘与着法表。
- **Wave 1（高优首段切片，Ply 1..12，目标 < 3.0s 首包解说）**：Stockfish 进程池优先并发计算前 12 个半回合 -> 立即执行语义提取 -> 立即触发首段 `deepseek-flash`（非思考模式）生成解说并经 SSE 推送，玩家在导入后约 2.5~3 秒即可开始逐步点击复盘。
- **Wave 2（后台全盘引擎评估，约 3~8s 完成）**：Stockfish 池并发扫完剩余 Ply `13..N`，每完成一小批（如 6~8 Ply）即通过 SSE 推送 `eval_batch` 事件，前端胜率折线图与着法分类徽章（`??` / `?` / `!` / `!!`）实时动态绘出。
- **Wave 3（后台滚动分段解说 + 按需插队）**：按 12~15 个半回合顺序推进后续 LLM 分段（携带上一段生成的 `chunk_summary` 保持叙事连贯）。若玩家点击胜率曲线直接跳到第 32 回合（Ply 64）而该段尚未生成，前端自动触发 `prioritize(ply=64)`，编排器利用确定性局势摘要直接将该分段提至队首优先生成。

```mermaid
sequenceDiagram
    autonumber
    actor User as 玩家
    participant FE as 前端 (Board + Chart + Store)
    participant API as FastAPI / Orchestrator
    participant SF as Stockfish 进程池 + Symbolic 层
    participant LLM as deepseek-flash + Validator

    User->>FE: 粘贴/上传 PGN 并点击“开始复盘”
    FE->>API: POST /api/games (pgn_text)
    API->>API: 解析 PGN + 匹配离线 ECO 开局库
    API-->>FE: 200 OK (game_id, headers, plies[0..N] 基础盘面与 ECO)
    Note over FE: <100ms 立即渲染棋盘、着法列表与开局名称

    FE->>API: 建立连接 GET /api/games/{game_id}/stream (SSE)

    par Wave 1: 首段极速通道 (Ply 1..12)
        API->>SF: 高优并发评估 Ply 0..12 + 提取 MoveFact[1..12]
        SF-->>API: 返回前 12 步胜率、分类与结构化语义事实
        API-->>FE: SSE [eval_batch] (Ply 1..12 胜率点与着法徽章)
        API->>LLM: 发送 Chunk 0 (MoveFact[1..12], thinking=disabled)
        LLM->>LLM: python-chess 校验箭头坐标与 variation_moves
        LLM-->>API: Chunk 0 解说 + chunk_summary_0
        API-->>FE: SSE [commentary_chunk] (Ply 1..12 解说与分镜就绪)
        Note over User,FE: ~2.5-3s 首段就绪，玩家开始点击“下一步”流畅听讲
    and Wave 2 & 3: 后台全盘评估与后续分段流水线 (Ply 13..N)
        loop 按批次并发评估 Ply 13..N
            API->>SF: 并发计算后续批次 MultiPV + 提取 MoveFact
            SF-->>API: 批次评估与 MoveFact 完成
            API-->>FE: SSE [eval_batch] (胜率曲线实时向右生长)
        end
        loop 按软边界分段 (每段 12~15 Ply)
            API->>LLM: 发送 Chunk k (携带 chunk_summary_{k-1} + MoveFact 段)
            LLM->>LLM: 合法性校验与异常降级
            LLM-->>API: Chunk k 解说 + chunk_summary_k
            API-->>FE: SSE [commentary_chunk] (后续段落无感填充)
        end
    end

    opt 玩家在胜率曲线上点击未生成的远端关键步 (如 Ply 58)
        User->>FE: 点击胜率暴跌点 Ply 58
        FE->>FE: 立即切换棋盘至 Ply 58，显示确定性速览卡片 + “教练正在组织深度复盘...”
        FE->>API: POST /api/games/{game_id}/prioritize { ply: 58 }
        API->>LLM: 使用确定性局势头立即插队生成包含 Ply 58 的 Chunk
        LLM-->>FE: SSE [commentary_chunk] 推送该段分镜脚本
    end
```

### 1.3 技术栈选型与关键工程微调说明

| 层级 | 核心选型 | 工程微调与理由 |
| :--- | :--- | :--- |
| **Web 框架** | Python 3.12 + **FastAPI** + `sse-starlette` | 原生 `asyncio` 协程模型与 Stockfish 异步 UCI 管道（`chess.engine.popen_uci`）及 `AsyncOpenAI` 天然契合；SSE 单向流比 WebSocket 更轻量且自带断线重连支持。 |
| **棋局引擎与规则** | `python-chess` + **Stockfish 16/17 (NNUE)** | `python-chess` 提供高性能位棋盘（Bitboard）运算、射线检测与 PGN 解析；内置常驻 `StockfishPool`（默认 2~4 个 Worker 进程复用），避免每步冷启动进程开销。 |
| **开局库** | **Lichess `chess-openings` (TSV 离线编译为哈希索引)** | 覆盖 A00–E99 约 3,500+ 条标准开局变例，通过盘面 EPD（忽略步数计数器）O(1) 哈希匹配，同时解决“同形异序（Transposition）”的开局识别问题，并补充常用中文译名映射表。 |
| **LLM 接口** | `openai` Python SDK -> **`deepseek-flash`** | 全程默认开启思考模式（`thinking: enabled`，常规段 `reasoning_effort="low"`，含高复杂度妙手/唯一解分段可升档至 `"medium"`，亦支持环境变量灵活切换），搭配 `response_format={"type": "json_object"}` 与可扩展的 `CoachPersona` 人格注册表（默认温和鼓励型私教 + 国际通用代数记谱法）。API Key 优先读取环境变量 `DEEPSEEK_API_KEY`，开发环境自动回退读取被 `.gitignore` 严格保护的 `api/deepseek-api.txt`。 |
| **前端核心** | React 19 + TypeScript + Vite + **Zustand** | Zustand 以极简不可变状态切片驱动三态复盘状态机（主线 / 分镜 / 沙盒），避免高频动画步进时触发全树重渲染。 |
| **棋盘与规则引擎** | `@lichess-org/chessground` + `chess.js` | `chessground` 原生提供业内最流畅的 SVG `autoShapes`（箭头、高亮环、角标徽章）；`chess.js` 负责前端支线推演与用户自由试下的走法合法性状态机。 |
| **胜率可视化** | 轻量定制 **SVG 面积折线图**（或 Recharts 精简封装） | 自定义响应式 SVG 双色面积图（上方白优浅底、下方黑优深底、支持关键失误红点标注、当前步垂直游标联动与点击跳转），零重型图表包体积负担且视觉最贴近 Lichess/Chess.com 专业质感。 |

---

## 2. 核心数据结构设计（Pydantic v2 & TypeScript Schema）

### 2.1 视角归一化约定（消除正负号错乱的核心准则）

国际象棋复盘系统最常见的 Bug 是黑白双方评估值符号混淆。全系统统一遵守以下两条铁律：
1. **全局存储与图表视角（White-POV）**：凡用于绘制曲线与全局展示的字段（`cp_white`, `mate_white`, `win_pct_white`），一律以**白方视角**存储（白优为正 / `win_pct_white > 50.0`，黑优为负 / `win_pct_white < 50.0`）。
2. **走子方得失视角（Mover-POV）**：凡用于评价“这一步走得好不好”的字段（`mover_win_before`, `mover_win_after`, `mover_win_delta`），一律转换为**当前走子方视角**。因此无论是白方还是黑方走出一着臭棋，`mover_win_delta` 恒为负数（例如 `-24.6` 表示走子方期望胜率暴跌 24.6%）。

---

### 2.2 语义提取层 Schema（后端 Pydantic v2 模型）

```python
from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field


class MoveCategory(str, Enum):
    BOOK = "book"               # 标准开局理论步 (📖)
    BRILLIANT = "brilliant"     # 妙手：含弃子/反直觉的顶级好棋 (!!)
    GREAT = "great"             # 唯一解/关键好棋：PV1 显著优于 PV2 (!)
    BEST = "best"               # 引擎首选稳健步 (★)
    GOOD = "good"               # 常规稳健步 (胜率损失 < 5%)
    INACCURACY = "inaccuracy"   # 不精准 (?! 胜率损失 5% ~ 10%)
    MISTAKE = "mistake"         # 失误 (? 胜率损失 10% ~ 20%)
    BLUNDER = "blunder"         # 漏着 (?? 胜率损失 >= 20% 或错失/送入强行杀棋)


class CommentaryTier(str, Enum):
    CONCISE = "concise"         # 常规/开局步：1 句话精炼点评 + 1~2 条柔和意图箭头
    CRITICAL = "critical"       # 关键转折步：多幕分镜脚本 (Beats) + 支线对比推演


class GamePhase(str, Enum):
    OPENING = "opening"
    MIDDLEGAME = "middlegame"
    ENDGAME = "endgame"


class TacticalMotifType(str, Enum):
    ABSOLUTE_PIN = "absolute_pin"               # 绝对牵制（对王）
    RELATIVE_PIN = "relative_pin"               # 相对牵制（对后/车等高价值子）
    FORK = "fork"                               # 捉双 / 多重打击
    SKEWER = "skewer"                           # 串击
    DISCOVERED_ATTACK = "discovered_attack"     # 闪击
    DISCOVERED_CHECK = "discovered_check"       # 闪将
    DOUBLE_CHECK = "double_check"               # 双将
    HANGING_PIECE = "hanging_piece"             # 无保护悬子 / 送吃
    MATE_THREAT = "mate_threat"                 # 杀棋威胁 / 强行杀棋
    BACK_RANK_WEAKNESS = "back_rank_weakness"   # 底线杀弱点
    OVERLOADED_DEFENDER = "overloaded_defender" # 过载保护子
    TRAPPED_PIECE = "trapped_piece"             # 死子 / 被困子


class MoveIntentType(str, Enum):
    OPENING_DEVELOPMENT = "opening_development"         # 出子展开
    CASTLING_SAFETY = "castling_safety"                 # 王车易位安全入堡
    CONNECT_ROOKS = "connect_rooks"                     # 贯通双车
    DEFEND_THREATENED = "defend_threatened"             # 新增保护受攻棋子 / 解围撤退
    SEIZE_OPEN_FILE = "seize_open_file"                 # 抢占开放线 / 半开放线 / 七横线
    LONG_DIAGONAL = "long_diagonal"                     # 占据长斜线 / 侧翼堡垒象
    CENTER_CONTROL = "center_control"                   # 争夺或强化中心格控制
    PROPHYLAXIS_LUFT = "prophylaxis_luft"               # 王翼透气（防底线杀）
    PROPHYLAXIS_RESTRICT = "prophylaxis_restrict"       # 预防性封锁对手跳点/牵制格
    OUTPOST_OCCUPATION = "outpost_occupation"           # 进驻前哨格
    PAWN_BREAK_OR_SPACE = "pawn_break_or_space"         # 冲兵破阵 / 推进兵链挤压空间
    FAVORABLE_EXCHANGE = "favorable_exchange"           # 兑子简化 / 消除对手强子
    MANEUVER_REPOSITION = "maneuver_reposition"         # 调子改善位置（结合后续 PV 路线）


class ArrowBrush(str, Enum):
    INTENT_BLUE = "intentBlue"   # 蓝色柔和：常规意图、保护、调子路线、控制线
    BEST_GREEN = "bestGreen"     # 绿色醒目：推荐最佳走法、正面收益
    THREAT_RED = "threatRed"     # 红色醒目：直接威胁、捉双打击、吃悬子、杀棋
    WARN_AMBER = "warnAmber"     # 琥珀警示：牵制射线、暴露弱点


class CandidateArrow(BaseModel):
    id: str = Field(..., description="候选箭头短 ID，如 A1, A2，供 LLM 直接引用或校验")
    orig: str = Field(..., pattern="^[a-h][1-8]$")
    dest: str = Field(..., pattern="^[a-h][1-8]$")
    brush: ArrowBrush
    reason: str = Field(..., description="该箭头的确定性几何含义说明")


class TacticalFact(BaseModel):
    motif: TacticalMotifType
    side: Literal["mover", "opponent"]
    triggered_in: Literal["played_board", "punishment_pv", "best_pv"]
    actor_square: Optional[str] = None
    target_squares: list[str] = Field(default_factory=list)
    ray_squares: list[str] = Field(default_factory=list)
    see_gain_cp: Optional[int] = Field(None, description="静态交换评估净得失（厘兵）")
    fact_summary: str = Field(..., description="确定性代码生成的精确事实短句")


class IntentFact(BaseModel):
    intent: MoveIntentType
    salience: float = Field(..., ge=0.0, le=1.0)
    key_squares: list[str] = Field(default_factory=list)
    fact_summary: str


class VariationBranch(BaseModel):
    branch_id: Literal["punishment_line", "best_line", "continuation_line"]
    anchor: Literal["after_move", "before_move"]
    anchor_fen: str
    moves_uci: list[str]
    moves_san: list[str]
    end_fen: str
    material_diff_mover_cp: int = Field(..., description="分支结束时相对于分支起点的子力净变化")
    summary: str = Field(..., description="分支关键事件摘要（如第2步丢车或化解危机）")


class OpeningInfo(BaseModel):
    eco: str                        # 如 "C54"
    name_en: str                    # 如 "Italian Game: Classical Variation, Giuoco Pianissimo"
    name_zh: str                    # 如 "意大利开局：慢速意大利变例"
    is_last_book_move: bool = False # 是否本步之后脱离理论谱


class MoveFact(BaseModel):
    ply: int = Field(..., ge=1, description="半回合序号，1=第1回合白方，2=第1回合黑方")
    move_number: int = Field(..., ge=1)
    mover: Literal["white", "black"]
    san: str
    uci: str
    fen_before: str
    fen_after: str
    game_phase: GamePhase

    # 引擎评估与分类
    eval_cp_white_before: Optional[int] = None
    eval_cp_white_after: Optional[int] = None
    mate_white_before: Optional[int] = None
    mate_white_after: Optional[int] = None
    win_pct_white_before: float
    win_pct_white_after: float
    mover_win_delta: float = Field(..., description="走子方期望胜率变化，负值代表亏损")
    uniqueness_gap_win_pct: float = Field(0.0, description="走子前 PV1 与 PV2 期望胜率差，用于识别唯一解")
    category: MoveCategory
    tier: CommentaryTier

    # 最佳着法对照
    best_move_uci: str
    best_move_san: str
    is_top_engine_choice: bool

    # 结构化语义事实（LLM 的唯一事实来源）
    opening: Optional[OpeningInfo] = None
    intents: list[IntentFact] = Field(default_factory=list)
    tactics: list[TacticalFact] = Field(default_factory=list)
    variations: list[VariationBranch] = Field(default_factory=list)

    # 防幻觉白名单
    candidate_arrows: list[CandidateArrow] = Field(default_factory=list)
    referenced_squares: list[str] = Field(default_factory=list)

    # 远期扩展预留：能力维度标签（用于后续棋手水平评级与雷达图聚合）
    skill_tags: list[str] = Field(default_factory=list)
```

#### `MoveFact` 实例 A：常规预防性过渡步（`9. h3`，`tier = "concise"`）

```json
{
  "ply": 17,
  "move_number": 9,
  "mover": "white",
  "san": "h3",
  "uci": "h2h3",
  "fen_before": "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 9",
  "fen_after": "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N1P/PPP2PP1/R1BQ1RK1 b - - 0 9",
  "game_phase": "opening",
  "eval_cp_white_before": 18,
  "eval_cp_white_after": 15,
  "mate_white_before": null,
  "mate_white_after": null,
  "win_pct_white_before": 51.6,
  "win_pct_white_after": 51.4,
  "mover_win_delta": -0.2,
  "uniqueness_gap_win_pct": 0.9,
  "category": "good",
  "tier": "concise",
  "best_move_uci": "h2h3",
  "best_move_san": "h3",
  "is_top_engine_choice": true,
  "opening": {
    "eco": "C50",
    "name_en": "Italian Game: Giuoco Pianissimo",
    "name_zh": "意大利开局：慢速意大利变例",
    "is_last_book_move": false
  },
  "intents": [
    {
      "intent": "prophylaxis_restrict",
      "salience": 0.82,
      "key_squares": ["h3", "g4", "f3"],
      "fact_summary": "白兵推进至 h3 控制 g4 格，阻止黑方 c8 白格象或 f6 马跃入 g4（此前 Bg4 可直接相对牵制 f3 马对 d1 白后）"
    },
    {
      "intent": "prophylaxis_luft",
      "salience": 0.61,
      "key_squares": ["g1", "h2"],
      "fact_summary": "为 g1 白王提前腾出 h2 透气格，消除中残局潜在底线杀隐患"
    }
  ],
  "tactics": [],
  "variations": [],
  "candidate_arrows": [
    {
      "id": "A1",
      "orig": "h3",
      "dest": "g4",
      "brush": "intentBlue",
      "reason": "h3 兵控制并封锁 g4 跳点"
    },
    {
      "id": "A2",
      "orig": "c8",
      "dest": "g4",
      "brush": "warnAmber",
      "reason": "被提前预防封锁的黑方 Bg4 牵制路线"
    }
  ],
  "referenced_squares": ["h2", "h3", "g4", "c8", "f3", "d1", "g1"],
  "skill_tags": ["prophylaxis", "opening_understanding"]
}
```

#### `MoveFact` 实例 B：关键转折漏着步（`14. Ng5??`，`tier = "critical"`）

```json
{
  "ply": 27,
  "move_number": 14,
  "mover": "white",
  "san": "Ng5",
  "uci": "f3g5",
  "fen_before": "r2q1rk1/pp2bppp/2n1pn2/8/2BP4/2N2N1P/PP3PP1/R1BQ1RK1 w - - 1 14",
  "fen_after": "r2q1rk1/pp2bppp/2n1pn2/6N1/2BP4/2N4P/PP3PP1/R1BQ1RK1 b - - 2 14",
  "game_phase": "middlegame",
  "eval_cp_white_before": 35,
  "eval_cp_white_after": -265,
  "mate_white_before": null,
  "mate_white_after": null,
  "win_pct_white_before": 53.2,
  "win_pct_white_after": 27.4,
  "mover_win_delta": -25.8,
  "uniqueness_gap_win_pct": 1.4,
  "category": "blunder",
  "tier": "critical",
  "best_move_uci": "c1e3",
  "best_move_san": "Be3",
  "is_top_engine_choice": false,
  "opening": null,
  "intents": [],
  "tactics": [
    {
      "motif": "hanging_piece",
      "side": "opponent",
      "triggered_in": "played_board",
      "actor_square": "d8",
      "target_squares": ["d4"],
      "ray_squares": ["d8", "d4"],
      "see_gain_cp": 100,
      "fact_summary": "f3 马离开后，中心孤兵 d4 失去关键保护，黑方 d8 后与 c6 马双重攻击 d4（白仅 d1 后单重保护，SEE = -100cp）"
    },
    {
      "motif": "fork",
      "side": "opponent",
      "triggered_in": "punishment_pv",
      "actor_square": "d4",
      "target_squares": ["c4", "d1"],
      "ray_squares": [],
      "see_gain_cp": 310,
      "fact_summary": "惩罚主变第 1 步 14...Qxd4 后，黑后在 d4 同时捉击无根的 c4 白象并施压 d1 白后，白方被迫兑后且白丢 d4 中心兵（若白挽救 c4 象回避兑后则连丢子力）"
    }
  ],
  "variations": [
    {
      "branch_id": "punishment_line",
      "anchor": "after_move",
      "anchor_fen": "r2q1rk1/pp2bppp/2n1pn2/6N1/2BP4/2N4P/PP3PP1/R1BQ1RK1 b - - 2 14",
      "moves_uci": ["d8d4", "d1d4", "c6d4", "c1e3", "d4c2"],
      "moves_san": ["Qxd4", "Qxd4", "Nxd4", "Be3", "Nc2"],
      "end_fen": "r4rk1/pp2bppp/4pn2/6N1/2B5/2N1B2P/PPn2PP1/R4RK1 w - - 2 17",
      "material_diff_mover_cp": -280,
      "summary": "黑方立即 14...Qxd4 夺取中心兵并迫使兑后，随后黑马跃入 d4 与 c2 捉双攻击 a1 车与 e3 象"
    },
    {
      "branch_id": "best_line",
      "anchor": "before_move",
      "anchor_fen": "r2q1rk1/pp2bppp/2n1pn2/8/2BP4/2N2N1P/PP3PP1/R1BQ1RK1 w - - 1 14",
      "moves_uci": ["c1e3", "a7a6", "f1e1", "b7b5", "c4d3"],
      "moves_san": ["Be3", "a6", "Rfe1", "b5", "Bd3"],
      "end_fen": "r2q1rk1/4bppp/p1n1pn2/1p6/3P4/2NBBN1P/PP3PP1/R2QR1K1 b - - 1 16",
      "material_diff_mover_cp": 0,
      "summary": "白方出动 c1 象至 e3 加固 d4 孤兵并贯通底线双车，随后 Rfe1 控制中心开放线，保持小优均势"
    }
  ],
  "candidate_arrows": [
    { "id": "A1", "orig": "d8", "dest": "d4", "brush": "threatRed", "reason": "黑后直接打击失守的 d4 兵" },
    { "id": "A2", "orig": "c6", "dest": "d4", "brush": "threatRed", "reason": "黑马协同双重打击 d4 兵" },
    { "id": "A3", "orig": "d4", "dest": "c4", "brush": "threatRed", "reason": "Qxd4 后顺势攻击无保护的 c4 象" },
    { "id": "A4", "orig": "c1", "dest": "e3", "brush": "bestGreen", "reason": "最佳着法 Be3 出象护兵并连车" },
    { "id": "A5", "orig": "e3", "dest": "d4", "brush": "intentBlue", "reason": "e3 象加固中心 d4 兵" }
  ],
  "referenced_squares": ["f3", "g5", "d4", "d8", "c6", "c4", "d1", "c1", "e3", "c2", "a1", "e1"],
  "skill_tags": ["tactical_awareness", "hanging_piece_defense", "isolated_queen_pawn"]
}
```

---

### 2.3 LLM 输出解说与分镜脚本格式（TypeScript & JSON Schema）

注意 `StoryboardBeat` 中的 **`anchor` 字段设计**（解决复盘交互的核心痛点）：
- 当演示**实战走错后的惩罚后果**时，`anchor = "after_move"`（从本步走完后的盘面继续推演对手的反击）。
- 当演示**正确走法应该怎么走**时，`anchor = "before_move"`（自动将棋盘退回半步，从走子前的盘面推演引擎推荐主变）。

```typescript
export type ArrowBrush = 'intentBlue' | 'bestGreen' | 'threatRed' | 'warnAmber';

export type HighlightRole = 'threatSq' | 'bestSq' | 'keySq' | 'warnSq';

export interface BoardArrow {
  orig: string; // 'a1' .. 'h8'
  dest: string; // 'a1' .. 'h8'
  brush: ArrowBrush;
}

export interface SquareHighlight {
  square: string; // 'a1' .. 'h8'
  role: HighlightRole;
}

/**
 * 分镜单幕（Beat）：关键步解说的最小交互单元
 */
export interface StoryboardBeat {
  beat_index: number;
  purpose: 'diagnosis' | 'punishment' | 'remedy' | 'brilliance_payoff';
  title: string; // 简短幕标题，如 "1. 致命破绽" / "2. 黑方反击演示" / "3. 正确处理：14. Be3"
  text: string;  // 教练自然语言讲解（2~3 句，聚焦本幕画面）

  /**
   * 盘面基准锚点：
   * - 'after_move'：定格在实战走完本步后的盘面（用于指出破绽或推演对手惩罚）
   * - 'before_move'：回退半步至走子前盘面（用于展示原本应该走的推荐着法）
   */
  anchor: 'after_move' | 'before_move';

  /**
   * 可选支线演示走法（SAN 数组，前端由 chess.js 从 anchor 对应的 FEN 逐步推演校验）
   * 若为空数组，则本幕仅在 anchor 静态盘面上切换高亮与箭头
   */
  variation_moves: string[];

  /**
   * 本幕定格时的棋盘视觉标注（当无支线时立即展示；当有支线时在锚点或支线终点展示，由 apply_shapes_at 控制）
   */
  apply_shapes_at: 'anchor' | 'variation_end';
  arrows: BoardArrow[];
  highlights: SquareHighlight[];
}

/**
 * 单步完整教练输出（同时兼容常规精简步与关键分镜步）
 */
export interface MoveCommentary {
  ply: number;
  tier: 'concise' | 'critical';

  /**
   * 一句话核心结论（常规步作为主文案展示；关键步作为顶部总纲摘要展示）
   */
  headline: string;

  /**
   * 常规/开局步（tier === 'concise'）直接使用的静态视觉标注（严格限制 <= 2 条箭头）
   */
  arrows: BoardArrow[];
  highlights: SquareHighlight[];

  /**
   * 关键转折步（tier === 'critical'）包含 2~4 幕分镜脚本；常规步为空数组 []
   */
  beats: StoryboardBeat[];

  /**
   * 是否经过后端降级修正（用于调试观测与 UI 标识）
   */
  degraded_fallback?: boolean;
}

/**
 * LLM 分段批处理返回顶层结构
 */
export interface LLMChunkOutput {
  chunk_id: number;
  ply_range: [number, number];
  chunk_summary: {
    narrative_arc: string;          // 50~80 字概括本段局势演变，传给下一段 Prompt
    white_active_plan: string;      // 当前白方核心计划
    black_active_plan: string;      // 当前黑方核心计划
    unresolved_tension: string;     // 尚未解决的焦点矛盾（如 d4 孤兵攻防、王翼冲兵）
  };
  commentaries: MoveCommentary[];
}
```

#### `MoveCommentary` 实例对照（对应上文 `14. Ng5??`）

```json
{
  "ply": 27,
  "tier": "critical",
  "headline": "严重漏着：盲目跃马 g5 进攻，却导致中心 d4 孤兵彻底失守。",
  "arrows": [
    { "orig": "d8", "dest": "d4", "brush": "threatRed" },
    { "orig": "c1", "dest": "e3", "brush": "bestGreen" }
  ],
  "highlights": [
    { "square": "d4", "role": "threatSq" }
  ],
  "beats": [
    {
      "beat_index": 0,
      "purpose": "diagnosis",
      "title": "失去保护的中心支柱",
      "text": "白方希望跳马 Ng5 窥视黑方王翼，但 f3 马原本承担着保护 d4 中心兵的关键职责。马一离开，黑方 d8 后与 c6 马对 d4 形成二打一，白后独木难支。",
      "anchor": "after_move",
      "variation_moves": [],
      "apply_shapes_at": "anchor",
      "arrows": [
        { "orig": "d8", "dest": "d4", "brush": "threatRed" },
        { "orig": "c6", "dest": "d4", "brush": "threatRed" }
      ],
      "highlights": [
        { "square": "d4", "role": "threatSq" },
        { "square": "g5", "role": "warnSq" }
      ]
    },
    {
      "beat_index": 1,
      "purpose": "punishment",
      "title": "惩罚推演：丢兵且后翼遭入侵",
      "text": "黑方可以果断 14...Qxd4 吃兵并顺势威胁 c4 象；白方被迫兑后后，黑马跃入 d4 并在下一步跳入 c2 捉双攻击 a1 车，白方阵型全面被动。",
      "anchor": "after_move",
      "variation_moves": ["Qxd4", "Qxd4", "Nxd4", "Be3", "Nc2"],
      "apply_shapes_at": "variation_end",
      "arrows": [
        { "orig": "c2", "dest": "a1", "brush": "threatRed" },
        { "orig": "c2", "dest": "e3", "brush": "threatRed" }
      ],
      "highlights": [
        { "square": "c2", "role": "threatSq" },
        { "square": "a1", "role": "warnSq" }
      ]
    },
    {
      "beat_index": 2,
      "purpose": "remedy",
      "title": "正确走法：14. Be3 稳固出子",
      "text": "退回一步看，白方应当先走 14. Be3，既为 d4 孤兵增加一道坚固防线，又自然出完最后一个轻子、贯通底线双车，下一步即可 Rfe1 抢占中心线。",
      "anchor": "before_move",
      "variation_moves": ["Be3", "a6", "Rfe1"],
      "apply_shapes_at": "anchor",
      "arrows": [
        { "orig": "c1", "dest": "e3", "brush": "bestGreen" },
        { "orig": "e3", "dest": "d4", "brush": "intentBlue" }
      ],
      "highlights": [
        { "square": "e3", "role": "bestSq" },
        { "square": "d4", "role": "keySq" }
      ]
    }
  ]
}
```

---

## 3. 计算层与语义提取层（Symbolic Extractor）算法设计

### 3.1 计算与评估层核心公式与分类准则

#### (1) Lichess Logistic 期望胜率模型
将白方视角厘兵评估值 $\text{cp}$（截断于 $[-1000, +1000]$）映射为期望胜率 $\text{Win\%} \in [0, 100]$：

$$\text{Win\%}(\text{cp}) = \frac{100}{1 + \exp(-0.00368208 \cdot \text{cp})}$$

若存在强行杀棋 `Mate(m)`（$m > 0$ 表示白方 $m$ 步杀，$m < 0$ 表示黑方 $|m|$ 步杀）：
- 白方杀棋：$\text{Win\%} = \max(99.0, 100.0 - 0.1 \cdot (m - 1))$；已将死（`m = 0`）计为 $100.0\%$ 或 $0.0\%$。

#### (2) 引擎地平线一致性修正（Horizon Consistency Rule）
直接对比 `depth=16(fen_before)` 与 `depth=16(fen_after)` 时，由于 `fen_after` 比 `fen_before` 多看深 1 个半回合，即使玩家走出了引擎首选 `PV1[0]`，评估值也可能轻微浮动 10~20cp。
- **修正规则**：若 `played_move == pre_move_PV1[0]`，则 `mover_win_loss` 强制截断为 `0.0`（绝不因搜索深度多看半步而误判最佳着法为亏损），并采用更深一层的 `post_move_eval` 作为该节点基准值。

#### (3) 着法六分类与“妙手/唯一解”确定性判定矩阵

| 分类 (`MoveCategory`) | 确定性触发条件 | 解说层级 (`tier`) |
| :--- | :--- | :--- |
| **`BOOK` (开局理论步)** | `ply <= 24` 且 `board_after.epd()` 命中离线 ECO 库 且 `mover_win_loss < 5%` | `concise` |
| **`BRILLIANT` (妙手 `!!`)** | 满足全部 4 条：① 接近最佳（距 PV1 胜率差 $\le 2\%$）；② 局面非绝望也非早已碾压（走后胜率 $\ge 45\%$，走前胜率 $\le 90\%$）；③ **真实弃子特征**：所走棋子主动踏入 `SEE < -150cp` 的受攻格，或主动无偿暴露己方另一子（`SEE >= 200cp` 可被白吃）且在 `post_move_PV1` 前 2 半回合内未简单等值吃回；④ 稀缺性：`uniqueness_gap >= 8%` | `critical` |
| **`GREAT` (唯一解/好棋 `!`)** | 非 `BRILLIANT`，距 PV1 胜率差 $\le 2\%$，走前局面敏感（$20\% \le \text{win\_before} \le 85\%$），且 **`PV1` 与 `PV2` 期望胜率落差 `uniqueness_gap >= 12%`**（其余走法均明显亏损或错失胜机） | `critical` |
| **`BLUNDER` (漏着 `??`)** | `mover_win_loss >= 20%`，或将不败局面（$\ge 40\%$）直接送入对手强行杀棋，或错失 3 步内简单强行杀棋跌回均势 | `critical` |
| **`MISTAKE` (失误 `?`)** | `10% <= mover_win_loss < 20%` | `critical` |
| **`INACCURACY` (不精准 `?!`)** | `5% <= mover_win_loss < 10%`（若 `loss >= 7.5%` 且伴随明确战术惩罚标签则升级为 `critical`，否则为 `concise`） | `concise` / `critical` |
| **`BEST` / `GOOD` (常规稳健)** | `mover_win_loss < 5%`（命中 `PV1[0]` 记为 `BEST`，其余记为 `GOOD`） | `concise` |

---

### 3.2 语义提取层五大核心模块设计（`backend/app/symbolic/`）

为了在毫秒级时间内（单步 < 8ms）准确提取事实并抑制噪声，我们将 `SymbolicExtractor` 拆分为 5 个纯函数式模块：

#### 模块 1：`board_diff.py` —— 攻防位图差分与 SEE（静态交换评估）
为什么不能只用 `len(attackers) > len(defenders)` 判断悬子与威胁？因为 **“兵捉后（1攻3守）”依然是致命威胁，而“后车双攻有双兵保护的兵（2攻2守）”反而完全安全**。
因此我们在 `board_diff.py` 实现标准的 **X-Ray 感知静态交换评估 `see_capture(board, move) -> int`**：
1. 设定标准子力分值：`PAWN=100, KNIGHT=300, BISHOP=310, ROOK=500, QUEEN=900, KING=20000`。
2. 在拷贝的轻量位棋盘上模拟目标格 `target_sq` 的连续最小价值攻击子互吃序列（`least_valuable_attacker`），每次移走攻击子后自动揭示同射线后方的潜伏车/象/后（X-Ray 电池阵），用 Minimax 倒推 `gain[d] = max(0, gain[d-1] - gain[d])`（站在该层行动方视角可选择随时停手不吃）。
3. **收益**：所有战术检测与护子意图检测统一建立在 `SEE` 分值之上，彻底根除“把有根棋子当悬子”或“漏看大子被小子骚扰”的伪特征噪声。

#### 模块 2：`tactics_detector.py` —— 精确几何战术检测器
同时作用于 `board_after`（实战盘面）、`punishment_pv`（对手惩罚分支前 3 半回合）与 `best_pv`（最佳分支前 3 半回合）：

- **绝对牵制与相对牵制（`ABSOLUTE_PIN` / `RELATIVE_PIN`）**：
  - 绝对牵制：直接调用 `board.is_pinned(color, sq)` 与 `board.pin(color, sq)` 提取牵制射线 `pinner -> pinned -> king`。
  - 相对牵制：遍历攻击方所有直线/斜线滑行子（`B, R, Q`），沿 8 个方向射线扫描：若首个阻挡子为防守方棋子 $P_1$，继续沿同方向扫描遇到的第二个棋子为防守方高价值棋子 $P_2$，满足 `value(P_2) >= value(slider) + 150` 或移除 $P_1$ 后 `see_square(P_2) >= 200`（如象牵制马对后、车牵制象对无根马），即输出 `RELATIVE_PIN(actor=slider, target=[P_1, P_2])`。
- **捉双 / 多重打击（`FORK`）**：
  - 检查落子格 `to_sq` 在 `board_after.attacks(to_sq)` 中攻击的所有敌方非兵目标（或无根中心兵）：统计满足 **真实受胁条件**（目标为敌王 `KING`，或 `value(mover) < value(target)`，或 `see_capture(to_sq -> target) >= 100`）的目标集合 $T$。若 $|T| \ge 2$ 且其中至少 1 个目标在走子前未受该子威胁，则判定为 `FORK`。
- **串击（`SKEWER`）**：
  - 与相对牵制对偶：滑行子直接攻击高价值棋子 $P_1$（如将军敌王或捉敌后，`value(P_1) > value(slider)` 或 `P_1 == KING`），且同射线紧随其后的敌方棋子 $P_2$ 在 $P_1$ 撤离后 `SEE >= 200`。
- **闪击 / 闪将（`DISCOVERED_ATTACK` / `DISCOVERED_CHECK`）**：
  - 棋子从 `from_sq` 移至 `to_sq` 后，检查己方滑行子集合中是否存在射线穿过 `from_sq` 的棋子 $S$，使得 $S$ 在走子前不攻击敌方目标 $T$（$T \neq \text{to\_sq}$），走子后直接攻击 $T$ 且满足真实受胁条件（若 $T$ 为敌王则为闪将）。
- **无保护悬子（`HANGING_PIECE`）与引擎交叉验证**：
  - 扫描走子后己方所有棋子，若敌方存在合法吃子着法使得 `see_capture >= 200`（或失误步中的净丢兵 `>= 100`），**并且**（敌方引擎首选 `post_move_PV1[0]` 直接吃掉该子，或利用该悬子实施先手打击），输出高置信度悬子事实。通过与 Stockfish PV 交叉印证，绝不会把“诱敌深入的毒兵/弃子陷阱”误报成漏看悬子！

#### 模块 3：`intent_tagger.py` —— 常规步九大具体意图检测器
针对 `GOOD / BEST / BOOK` 等平淡过渡步，按以下 9 个确定性特征提取器并行打分（输出 `salience` 显著度）：

| 检测器名称 | `python-chess` 确定性判定逻辑 | 生成的候选箭头 (`candidate_arrows`) |
| :--- | :--- | :--- |
| **1. 护子与解围 (`DEFEND_THREATENED`)** | 走子前己方某格 $X$ 处于受胁态（敌方对 $X$ 最大 `SEE >= 100`）；走子后：① `X == from_sq`（主动撤离险地）或 ② `X in attacks_after(to_sq)`（新增直接保护）或 ③ `to_sq` 垫入敌滑行子攻击射线，使敌方对 $X$ 的 `SEE` 降至 $\le 0$。 (`salience = 0.85`) | 撤离：`from -> to`；护子：`to -> X` (`intentBlue`) |
| **2. 王车易位与双车贯通 (`CASTLING` / `CONNECT_ROOKS`)** | `board.is_castling(move)`；或底线最后一枚轻子/后离开后，己方双车在 `attacks_after(rook1)` 中首次彼此相连。 (`salience = 0.80 / 0.68`) | 易位王路；或 `rook1 <-> rook2` (`intentBlue`) |
| **3. 抢占开放线/半开放线 (`SEIZE_OPEN_FILE`)** | 车/后移至列 $F$（且列 $F$ 发生变化）：列 $F$ 无任何兵为**开放线**（`0.78`）；无己方兵但有敌方落后兵/孤兵 $P$ 为**半开放线施压**（`0.75`）；车侵入第 7/2 横线为**七横线入侵**（`0.82`）。 | 开放线：`to_sq -> F7/F8`；半开放线：`to_sq -> P` (`intentBlue`) |
| **4. 预防性封锁与透气 (`PROPHYLAXIS`)** | **透气格 (`LUFT`)**：已易位王前 `f/g/h`（或 `a/b/c`）兵挺进 1 格，使原本底线逃生格为 0 的王获得 1 个安全逃生格且敌方尚存车/后（`0.65`）。<br>**封锁跳点 (`RESTRICT`)**：步兵移动后新控制格 $Q$（如 `h3->g4`, `a3->b4`, `c3->d4`），而走子前敌方马/象存在合法好棋跳入 $Q$（例如跳入 $Q$ 可造成牵制、捉子或进驻前哨），走子后敌跳 $Q$ 变为 `SEE < 0` 送子！（`0.82`） | `to_sq -> Q` (`intentBlue`) + 被封锁的敌子路线 `enemy_sq -> Q` (`warnAmber`) |
| **5. 进驻前哨格 (`OUTPOST_OCCUPATION`)** | 马/象落入敌阵（白 4~6 线 / 黑 5~3 线），受己方兵保护，且相邻列前方已无敌兵可推进驱赶。 (`salience = 0.78`) | `from_sq -> to_sq` + 护航兵 `pawn_sq -> to_sq` (`intentBlue`) |
| **6. 冲兵破阵与空间挤压 (`PAWN_BREAK_OR_SPACE`)** | 兵推进直接攻击敌方固定兵链支点（破阵冲兵 `0.80`），或兵跨过河界迫使受攻敌子后撤（驱赶 `0.76`）。 | `to_sq -> target_pawn_or_piece` (`intentBlue`) |
| **7. 轻子展开与长斜线 (`OPENING_DEVELOPMENT` / `LONG_DIAGONAL`)** | 开局阶段马/象首次离开底线（`0.62`）；或象进驻侧翼堡垒格（`g2/b2/g7/b7`）打通 $\ge 4$ 格畅通斜线（`0.72`）。 | `from_sq -> to_sq` 或斜线延伸箭头 (`intentBlue`) |
| **8. 中心控制权强化 (`CENTER_CONTROL`)** | 对核心中心 `{d4, e4, d5, e5}` 的占据或有效控制差值净增 $\ge 1$。 (`salience = 0.58`) | `to_sq -> 新增控制的中心格` (`intentBlue`) |
| **9. 结合后续 PV 的多步调子 (`MANEUVER_REPOSITION`)** | 当上述特征均不显著时，检查引擎 `post_move_PV1` 中我方下一回合着法 `pv[1]`：若刚走到 `to_sq` 的棋子在 `pv[1]` 继续前往更佳目标格 `dest2`（例如西班牙开局经典的 `Nbd2 -> Nf1 -> Ng3` 调马路线！），直接提取出两步调子计划！ (`salience = 0.70`) | `from_sq -> to_sq` + `to_sq -> dest2` (`intentBlue`) |

#### 模块 4：`pv_comparator.py` —— 实战分支 vs 最佳分支对比摘要器
针对 `CRITICAL` 关键步，分别从 `fen_after` 沿 `post_move_PV1[:5]` 推演 **`punishment_line`**（或妙手收益分支），从 `fen_before` 沿 `pre_move_PV1[:5]` 推演 **`best_line`**：
- 记录两条分支终点的净子力差（`material_diff_mover_cp`）、是否发生将死/丢后/丢车/破王城，并对 `punishment_line[0]`（对手第一手反击）单独运行 `tactics_detector`，精确回答“对手具体靠哪一步什么战术惩罚了你”。

#### 模块 5：`salience_filter.py` —— 显著性降噪门控（Anti-Noise Gate）
为防止向 LLM 倾倒过多细碎事实导致解说失焦或满屏乱画箭头，执行三道硬门控：
1. **Top-K 截断**：`CONCISE` 常规步最多保留 `salience` 排名前 **2** 的 `IntentFact`（若第 1 名 `salience >= 0.75` 且第 2 名 `< 0.50`，则只保留第 1 名，做到一针见血）。
2. **箭头预算上限**：`CONCISE` 步候选箭头上限 **2 条**；`CRITICAL` 单幕分镜（Beat）箭头上限 **3 条**。
3. **白名单封箱**：汇总本步允许提及的所有坐标格写入 `referenced_squares`，连同 `candidate_arrows` 与 `variations` 一并移交下游校验器。

---

## 4. LLM Prompt 工程、分段批处理与防幻觉护栏

### 4.1 自适应软边界分段批处理（Soft-Boundary Chunking）

1. **分段窗口大小**：
   - **Chunk 0（首屏极速段）**：固定目标 **12 个半回合（Ply 1..12，即前 6 个完整回合）**。覆盖开局定型与首次出谱转换，输入 Token 少，保证 ~2.5 秒内返回首包。
   - **后续分段（Chunk 1..K）**：目标窗口 **14 个半回合（弹性范围 12~16 Ply）**。
2. **软边界不截断规则**：
   - 若切分点 `end_ply` 恰好处于**连续吃子交换序列中间**（即 `ply` 为吃子步且 `ply + 1` 在同一目标格发生反吃重夺），自动将边界向后顺延 `+1 ~ +2` 半回合，避免把一次同格兑子拆进两段上下文。
3. **跨段上下文衔接双机制（Rolling Summary + Symbolic Header）**：
   - **顺序生成态**：Chunk $k$ 接收 Chunk $k-1$ 输出的 `chunk_summary`（80 字局势脉络 + 双方当前计划 + 未解焦点），使教练能写出自然衔接的前后呼应（如 *“延续第 10 回合在 c 线的集结，白车终于侵入七横线……”*）。
   - **乱序插队态（玩家点击远端回合）**：无需等待前序 LLM 段全部跑完！由代码直接扫描前序 `MoveFact` 提取 **确定性局势头（`SymbolicContextHeader`）**：包含开局名、当前回合阶段、子力平衡差、前序已发生的重大转折步（如 *“此前第 14 回合白方 Ng5?? 丢掉 d4 兵，目前黑方多一兵且掌握主动”*），实现任意位置秒级独立开讲。

### 4.2 `deepseek-flash` 模型调用配置策略

```python
async def call_director_llm(
    client: AsyncOpenAI,
    messages: list[dict],
    has_complex_critical_move: bool = False,
) -> dict:
    """
    调用 deepseek-flash（已确认默认全程开启思考模式以提升教学深度与结构稳定性）：
    - 常规分段使用 reasoning_effort="low" 兼顾响应速度与推理严谨度
    - 含弃子妙手 (!!) 或深度唯一解 (!) 的关键分段自动提升至 reasoning_effort="medium"
    - 仍保留 LLM_THINKING_ENABLED 环境变量开关供压测或极速模式按需调整
    """
    enable_thinking = settings.LLM_THINKING_ENABLED
    extra_body = {
        "thinking": {"type": "enabled" if enable_thinking else "disabled"}
    }
    kwargs = {
        "model": settings.LLM_MODEL,  # 默认 "deepseek-flash"
        "messages": messages,
        "response_format": {"type": "json_object"},
        "extra_body": extra_body,
    }
    if enable_thinking:
        kwargs["reasoning_effort"] = "medium" if has_complex_critical_move else "low"
    else:
        kwargs["temperature"] = 0.3

    resp = await client.chat.completions.create(**kwargs)
    return json.loads(resp.choices[0].message.content)
```

### 4.3 系统提示词框架（System Prompt 核心设计）

```markdown
你是一位资深、温和且一针见血的国际象棋特级大师私教与复盘导演。
你的任务是根据【确定性棋局语义事实 JSON】为连续的一段半回合编写中文逐步复盘解说与棋盘分镜脚本。

## 绝对铁律（防幻觉红线，违者系统将直接丢弃输出）
1. **禁止自行算棋与脑补坐标**：你收到的每一步 `MoveFact` 均由 Stockfish 与几何提取器严格验证。你提及的任何棋子位置、目标格、战术名称，必须 100% 来自该步的 `intents`、`tactics`、`variations` 与 `referenced_squares`。严禁引用未出现在该步事实中的格名！
2. **禁止空洞套话**：常规步（`tier="concise"`）绝不允许出现“稳健的一步”、“加强中心控制”、“改善子力位置”、“双方均势”这类没有具体主语和宾语的废话！必须指明具体棋子与具体意图（例如：“挺起 h3 为白王预留透气格，并封锁黑象跳 g4 牵制 f3 马的路线”）。
3. **视觉箭头克制与准确**：
   - `tier="concise"` 步：从该步 `candidate_arrows` 中挑选最契合解说重点的 1~2 条箭头（原样使用其 `orig`, `dest`, `brush`）；开局纯自然步若无需多余标注可只给 1 条核心意图箭头。
   - `tier="critical"` 步：必须输出 2~4 个递进分镜 `beats`，遵循【指出破绽/亮点 -> 推演惩罚或弃子收益 (`variation_moves`) -> 退回演示正确走法 (`anchor="before_move"`)】的教练叙事弧线。
4. **支线走法原样引用**：`beats[i].variation_moves` 必须是对应 `variations` 分支（匹配相同的 `anchor`）中 `moves_san` 的原样完整数组或合法前缀切片（例如前 3~5 半回合），严禁自行篡改或编造走法！

## 输出格式
严格输出符合 `LLMChunkOutput` 定义的合法 JSON 对象，包含 `chunk_summary` 与按 `ply` 升序排列的 `commentaries`（不得遗漏输入段中的任何一个 `ply`）。
```

### 4.4 三道防幻觉校验与优雅降级机制（`CommentaryValidator`）

后端在收到 LLM JSON 后、推送 SSE 到前端之前，逐个 `ply` 执行确定性清洗流水线：

1. **第 1 道：结构与完整性校验（Pydantic Schema Gate）**
   - 若 JSON 解析失败或缺失某个 `ply`：对缺失/损坏的 `ply` 自动触发单步重试（最多 1 次）或直接落入第 3 道确定性模板生成器，绝不阻塞整段正常步的下发。
2. **第 2 道：棋盘几何与支线合法性校验（`python-chess` Physics Gate）**
   - **坐标格名校验**：正则检查所有 `orig`、`dest`、`square` 是否满足 `^[a-h][1-8]$` 且 `orig != dest`；若某条箭头包含非法格名或无端指向与当前 `referenced_squares` 完全无关的空区（既非 `candidate_arrows` 亦无棋子攻击/移动几何关系），**静默剔除该条非法箭头**并保留其余合法箭头。
   - **支线推演合法性校验（核心！）**：
     - 根据 `beat.anchor` 加载精确的基准盘面 `board = chess.Board(fact.fen_after if beat.anchor == "after_move" else fact.fen_before)`。
     - 依次对 `beat.variation_moves` 中的每一步调用 `board.parse_san(san)` 并 `board.push(move)`。
     - 若在第 $m$ 步抛出 `IllegalMoveError` / `InvalidMoveError` / `AmbiguousMoveError`：若 $m \ge 2$，自动**截断保留前 $m$ 步合法前缀**；若第 0 步即非法，直接用 `MoveFact.variations` 中同 `anchor` 的官方引擎 `moves_san` 替换修复！
3. **第 3 道：确定性模板兜底生成器（Zero-Crash Deterministic Fallback）**
   - 若 DeepSeek API 网络超时、限流或返回完全不可用内容，系统利用 `MoveFact` 已有的中文 `opening.name_zh`、`intents[0].fact_summary`、`tactics[0].fact_summary`、`best_move_san` 与 `candidate_arrows[:2]` **毫秒级拼装出结构完全一致的 `MoveCommentary`（含分镜与惩罚/正解支线！）**，并标记 `degraded_fallback = true`。哪怕断网离线，复盘依然可用且箭头与支线 100% 准确！

---

## 5. 前端交互状态机设计（`chessground` + `chess.js`）

### 5.1 界面布局架构

采用经典国际象棋专业复盘双栏响应式布局（桌面端左盘右控，支持键盘 `←` / `→` 步进主线、`↑` / `↓` 或空格推进分镜）：

- **左栏：交互棋盘舞台（Board Stage）**
  - 评估柱（Eval Bar）：紧贴棋盘左侧，实时平滑动画展示白黑胜率占比与具体分值（`+0.4` / `-2.6` / `M3`）。
  - `Chessground` 主棋盘：渲染棋子、最后一步高亮、SVG 语义箭头与着法分类棋盘角标（在落子格右上角悬浮 `!!` / `!` / `?!` / `?` / `??` 徽章）。
  - 顶部/底部模式横幅（当处于“支线推演中”或“自由试下沙盒中”时，棋盘边框泛起柔和琥珀/青色提示框，并常驻显眼的 **「↩ 一键回到主线」** 胶囊按钮）。
- **右栏：教练导演台与全局导航（Coach & Navigation Panel）**
  - **顶部：ECO 开局横幅 + 交互式胜率曲线（Win% Graph）**：标注所有失误/漏着/妙手锚点，点击任意波峰波谷直接跳转至对应半回合。
  - **中部（核心视觉焦点）：AI 教练解说舞台（Coach Card）**：
    - 常规步：简洁展示着法徽章 + 1 句话精准点评。
    - 关键步（分镜模式）：顶部展示总纲 `headline`，下方展示分镜步进条（`Beat 1: 致命破绽` -> `Beat 2: 黑方惩罚演示` -> `Beat 3: 正确走法 14. Be3`），点击任一分镜卡片即刻同步切换棋盘箭头，若当前分镜含 `variation_moves`，内嵌迷你播放器（`[▶ 自动演示支线]` / `[|<]` `[<]` `第 2/5 步` `[>]`）。
  - **底部：紧凑双栏 PGN 主线棋谱流 + 主线全局控制栏**（首步 / 上一步 / 播放主线 / 下一步 / 末步 / 翻转棋盘）。

### 5.2 三态协同状态机（`MAINLINE` / `STORYBOARD` / `SANDBOX`）

前端使用 Zustand 管理单一事实源 `ReviewStore`，通过纯函数选择器派生出当前传给 `Chessground` 的 `{ fen, lastMove, turnColor, movable, autoShapes }`，彻底杜绝“主线指针、分镜支线盘面、用户手拖试下”三者互相污染：

```mermaid
stateDiagram-v2
    [*] --> MAINLINE: 导入 PGN 完成 (currentPly = 0)

    state MAINLINE {
        [*] --> ConciseView: 当前步 tier == "concise" 或 ply == 0
        ConciseView --> ConciseView: 点击“下一步 / 上一步” (步进常规步)
    }

    MAINLINE --> STORYBOARD: 步进至关键步 (tier == "critical", 默认载入 Beat 0)
    STORYBOARD --> MAINLINE: 点击主线“下一步 / 上一步” 或 点击胜率图常规步

    state STORYBOARD {
        [*] --> StaticBeat: Beat 无 variation_moves (定格展示高亮与箭头)
        [*] --> BranchReady: Beat 含 variation_moves (定格在 anchor_fen 等待或自动推演)
        StaticBeat --> BranchReady: 切换至含支线的下一幕 Beat
        BranchReady --> BranchPlaying: 点击“自动演示” (900ms/步 定时器推进 variationCursor)
        BranchPlaying --> BranchPaused: 手动点击支线单步 / 暂停 / 播放至支线终点
        BranchPaused --> BranchPlaying: 点击继续播放
        BranchPaused --> StaticBeat: 切换至其他静态 Beat
    }

    MAINLINE --> SANDBOX: 玩家直接在棋盘上合法拖拽棋子自由试下
    STORYBOARD --> SANDBOX: 玩家在支线任意位置手动拖拽棋子探索新变化

    state SANDBOX {
        [*] --> FreePlay: chess.js 校验合法走法并压入 sandboxMoves[]
        FreePlay --> FreePlay: 继续自由试下 / 悔棋试下步
    }

    SANDBOX --> MAINLINE: 点击“↩ 回到主线” 或 按 Esc 或 点击主线导航按钮
    STORYBOARD --> MAINLINE: 在支线推演中点击“↩ 回到主线实战盘面”
```

#### 核心状态切片与派生逻辑（TypeScript 核心定义）

```typescript
export interface ReviewStoreState {
  // 1. 主线不可变数据与流式增量数据
  plies: PlySnapshot[];                          // 长度 N+1 (含 ply=0 初始盘面)
  factsByPly: Record<number, MoveFact>;          // SSE eval_batch 渐进写入
  commentaryByPly: Record<number, MoveCommentary>; // SSE commentary_chunk 渐进写入

  // 2. 主线指针
  currentPly: number;                            // 0 .. N
  orientation: 'white' | 'black';

  // 3. 当前激活模式
  mode: 'MAINLINE' | 'STORYBOARD' | 'SANDBOX';

  // 4. 分镜导演子状态（仅 mode === 'STORYBOARD' 时生效）
  storyboard: {
    beatIndex: number;                           // 0 .. beats.length - 1
    variationFens: string[];                     // 由 chess.js 根据 beat.anchor 预推演生成的 FEN 序列 [anchorFen, fen1, fen2...]
    variationLastMoves: ([string, string] | undefined)[];
    variationCursor: number;                     // 0 .. variationFens.length - 1
    isAutoPlaying: boolean;
  };

  // 5. 自由试下沙盒子状态（仅 mode === 'SANDBOX' 时生效，同时作为远期“自由追问”的数据源）
  sandbox: {
    originMode: 'MAINLINE' | 'STORYBOARD';
    baseFen: string;
    movesSan: string[];
    fens: string[];
    lastMoves: ([string, string] | undefined)[];
    cursor: number;
  };
}
```

#### 两个关键交互细节的工程处理：
1. **`anchor: "before_move"` 的平滑过渡提示**：
   当玩家在 `14. Ng5??` 从 `Beat 1（惩罚演示，anchor="after_move"）` 点击进入 `Beat 2（正确走法 14. Be3，anchor="before_move"）` 时，状态机先将 `variationFens[0]` 设为 `ply[26].fen`（即 `14. Ng5` 走之前的盘面），并在 `c1 -> e3` 绘制醒目的绿色推荐箭头 `bestGreen`。玩家点击 `[▶ 演示正解]` 时，棋盘从第 14 回合白方走子前平滑走出 `14. Be3 -> 14...a6 -> 15. Rfe1`；任何时候点击 **「↩ 回到主线」**，立即清除支线偏移，恢复定格在实战 `14. Ng5??` 的盘面。
2. **定时器竞态清理（Zero Timer Leak）**：
   `isAutoPlaying` 由单一受控 `useEffect` 驱动：一旦玩家触发主线翻页、切换 `beatIndex`、点击胜率曲线或手拖棋子进入 `SANDBOX`，立即销毁当前定时器，杜绝支线残影篡改新回合棋盘。

### 5.3 `chessground` 视觉与语义箭头配色规范（Semantic Brush System）

通过定制 `chessground` 的 `drawable.brushes`，严格区分**常规步的克制呼吸感**与**关键步的战术冲击力**：

| 画刷标识 (`brush`) | 颜色 (Hex) | 线宽 (`lineWidth`) | 透明度 (`opacity`) | 语义场景 |
| :--- | :--- | :---: | :---: | :--- |
| **`intentBlue`** | `#3B82F6` (静谧科技蓝) | `7.5` | `0.55` | **常规步意图 / 防守护子 / 抢占开放线 / 调子计划 / 中心控制**（半透明细线，柔和不刺眼） |
| **`bestGreen`** | `#16A34A` (翡翠推荐绿) | `10.5` | `0.88` | **引擎推荐最佳着法 / 唯一解正解路线 / 妙手关键着法** |
| **`threatRed`** | `#DC2626` (警示绯红) | `10.5` | `0.88` | **致命战术威胁 / 对手惩罚吃子 / 捉双打击目标 / 杀棋攻击线** |
| **`warnAmber`** | `#D97706` (琥珀橙黄) | `8.5` | `0.78` | **绝对与相对牵制射线 / 被预防封锁的潜在敌跳路线 / 暴露弱点** |

同时配置四种格面高亮环/底色（`SquareHighlight`）：
- `threatSq`（柔和红底光晕：标识无保护悬子、受将死威胁的王格）
- `bestSq`（柔和绿底光晕：标识推荐落子目标格或前哨好点）
- `keySq`（柔和蓝青光晕：标识中心争夺焦点格、透气格）
- `warnSq`（柔和琥珀光晕：标识盲目出击的失误落子格或被牵制棋子）

---

## 6. 项目目录结构与分阶段 MVP 开发路线图

### 6.1 推荐目录结构（Monorepo 前后端分离架构）

```text
Chess-Tutor/
├── .gitignore                        # 严格忽略 api/、.env、bin/stockfish/、node_modules/、.venv/
├── .env.example                      # 环境变量模板 (DEEPSEEK_API_KEY, STOCKFISH_PATH, ENGINE_DEPTH 等)
├── DESIGN.md                         # 本技术设计文档
├── README.md                         # 快速启动与架构说明
├── api/                              # [本地密钥目录，已存在 deepseek-api.txt，纳入 .gitignore 保护]
│
├── backend/                          # Python FastAPI 后端
│   ├── pyproject.toml                # 依赖管理 (fastapi, uvicorn, python-chess, openai, pydantic-settings, pytest)
│   ├── scripts/
│   │   ├── setup_assets.py           # 一键下载对应系统的官方 Stockfish 二进制与编译 ECO 开局索引
│   │   └── inspect_game_cli.py       # M1 验收工具：终端打印单局胜率、着法分类与语义提取报告
│   ├── data/
│   │   ├── eco_index.json            # 预处理后的离线 ECO 开局哈希表（含中英文开局名）
│   │   └── sample_games/             # 内置 4 盘经典测试 PGN（覆盖意大利开局、弃子名局、典型业余失误局、局面型对局）
│   ├── app/
│   │   ├── main.py                   # FastAPI 入口与生命周期管理（启动预热 StockfishPool）
│   │   ├── config.py                 # 配置中心（支持环境变量 + 自动回退读取 ../api/deepseek-api.txt）
│   │   ├── schemas/                  # Pydantic 数据模型（与前端 TypeScript 严格镜像）
│   │   │   ├── move_fact.py
│   │   │   ├── commentary.py
│   │   │   └── game.py
│   │   ├── engine/                   # 第 1 层：计算与评估层
│   │   │   ├── stockfish_pool.py     # 异步 UCI 进程池与并发信号量调度
│   │   │   ├── win_model.py          # Lichess Win% 曲线、地平线修正与六分类判定器
│   │   │   └── eco_book.py           # EPD 开局识别器
│   │   ├── symbolic/                 # 第 2 层：棋局语义提取层（纯确定性逻辑，零外部依赖）
│   │   │   ├── extractor.py          # 单步提取总入口 analyze_transition()（同时供整局与远期自由追问复用）
│   │   │   ├── board_diff.py         # 攻防位图差分与 X-Ray SEE 静态交换评估
│   │   │   ├── tactics_detector.py   # 牵制/捉双/串击/闪击/悬子/底线弱点检测
│   │   │   ├── intent_tagger.py      # 常规步九大具体意图检测器
│   │   │   ├── pv_comparator.py      # 实战惩罚分支 vs 最佳分支对比摘要
│   │   │   └── salience_filter.py    # 显著性降噪门控与候选箭头生成
│   │   ├── director/                 # 第 3 层：叙事与导演层
│   │   │   ├── chunker.py            # 软边界分段器与确定性局势摘要头构建
│   │   │   ├── prompts.py            # System / User Prompt 模板组装
│   │   │   ├── llm_client.py         # AsyncOpenAI (deepseek-flash 动态 thinking 封装)
│   │   │   ├── validator.py          # python-chess 箭头几何与支线走法校验护栏
│   │   │   └── fallback.py           # 确定性中文模板兜底生成器
│   │   ├── orchestrator/             # 异步流式编排与优先级队列
│   │   │   └── review_pipeline.py    # Wave 0~3 管线与跨段点击插队调度
│   │   ├── repositories/             # 存储抽象层（为远期数据库持久化预留）
│   │   │   └── game_repo.py          # GameRepository 协议 + MVP 本地缓存实现
│   │   └── api/                      # HTTP & SSE 路由
│   │       ├── routes_games.py       # 导入、详情、示例棋谱列表、SSE 流、插队接口
│   │       └── routes_extensions.py  # [远期预留 Stub] 自由追问 /what-if 与棋手画像接口定义
│   └── tests/                        # 确定性单测套件（SEE、战术识别、常规意图、防幻觉校验器）
│
└── frontend/                         # React + TypeScript + Vite 前端
    ├── package.json                  # (@lichess-org/chessground, chess.js, zustand, lucide-react, tailwindcss)
    ├── src/
    │   ├── types/                    # 与后端 Schema 对齐的 TypeScript 类型定义
    │   ├── services/
    │   │   └── reviewApi.ts          # REST 请求与 EventSource (SSE) 增量订阅封装
    │   ├── store/
    │   │   └── useReviewStore.ts     # 三态状态机 (MAINLINE / STORYBOARD / SANDBOX) + 支线播放器逻辑
    │   ├── components/
    │   │   ├── PgnImportModal.tsx    # PGN 粘贴/上传与内置经典示例一键体验面板
    │   │   ├── BoardStage/
    │   │   │   ├── ChessboardView.tsx # Chessground 封装、自定义四色语义画刷与角标层
    │   │   │   ├── EvalBar.tsx       # 实时平滑胜率评估柱
    │   │   │   └── ModeBanner.tsx    # 支线演示态 / 沙盒试下态提示条与“一键回主线”按钮
    │   │   ├── CoachStage/
    │   │   │   ├── CoachPanel.tsx    # 解说主舞台（自动切换精简卡 / 多幕分镜导演台）
    │   │   │   ├── BeatStepper.tsx   # Beat 分镜选项卡与高亮联动控制
    │   │   │   └── BranchPlayer.tsx  # 支线变化自动播放 / 单步推演微控制器
    │   │   └── Navigation/
    │   │       ├── WinRateChart.tsx  # 交互式期望胜率折线面积图（支持点击跳转与关键步红绿锚点）
    │   │       ├── MoveList.tsx      # 带分类徽章的双栏主线棋谱列表
    │   │       └── MainControls.tsx  # 主线进退与键盘快捷键绑定
    │   └── styles/
    │       └── chessground-theme.css # 棋盘配色与四色语义 SVG 画刷样式
```

### 6.2 分阶段 MVP 开发路线图（4 个可独立验收里程碑）

#### 里程碑 M1：计算层 + 语义提取器 + CLI 黄金样本验证（纯后端核心基座）
- **开发内容**：
  1. 初始化 `backend/`，编写 `setup_assets.py` 自动就绪 Windows Stockfish 二进制与离线中英文 ECO 开局索引。
  2. 实现 `StockfishPool`、Lichess Win% 转换、着法六分类器（含唯一解 `!` 与弃子妙手 `!!` 判定）。
  3. 完整实现 `symbolic/` 五大模块（X-Ray SEE、战术识别器、常规步九大意图检测器、PV 对比器、显著性降噪门控）。
  4. 编写黄金局面单元测试与 `inspect_game_cli.py`。
- **独立验收标准**：
  - 在命令行传入任意 PGN，无需调用 LLM 即可在数秒内输出每一步的期望胜率、着法分类、ECO 开局名、精确战术坐标及常规步意图摘要，验证零误报与低噪声。

#### 里程碑 M2：FastAPI 渐进流 + 前端棋盘、胜率图与三态状态机
- **开发内容**：
  1. 搭建 FastAPI 导入接口与 SSE 引擎评估进度流（Wave 0 + Wave 2），以及确定性兜底文案输出。
  2. 初始化 `frontend/`，集成 `@lichess-org/chessground`（配置四色语义箭头画刷与角标）+ `chess.js` + Zustand 三态状态机。
  3. 实现交互式期望胜率曲线（`WinRateChart`）、评估柱（`EvalBar`）、PGN 导入弹窗与主线/支线/沙盒切换交互。
- **独立验收标准**：
  - 浏览器导入 PGN 后 <100ms 秒开棋盘，胜率曲线实时向右绘制；点击棋谱或胜率图可流畅步进，利用确定性兜底分镜即可完整验证“点击分镜切换箭头 -> 自动播放惩罚/正解支线 -> 手拖试下进入沙盒 -> 一键回到主线”的全套交互闭环。

#### 里程碑 M3：LLM 分段导演接入 + 防幻觉校验护栏 + 分镜深度联动
- **开发内容**：
  1. 对接 `deepseek-flash`（默认关闭 `thinking` 保障极速响应），实现软边界切块器 `chunker.py` 与滚动局势摘要传递。
  2. 实现 `CommentaryValidator`（`python-chess` 坐标白名单过滤与 `variation_moves` 合法性逐步校验/自动修复）。
  3. 打通 Wave 1 首段高优极速通道（Ply 1..12）与 Wave 3 后台异步流，前端实现解说就绪无感刷新与未就绪时的速览过渡态。
- **独立验收标准**：
  - 导入一盘 40 回合实战棋谱，3 秒内首段自然语言教练解说就绪；常规步点评具体不空洞、箭头柔和克制；关键失误/妙手步呈现 2~4 幕分镜，文字、高亮、箭头与支线推演严丝合缝，且构造恶意幻觉单测时校验器 100% 拦截降级无报错。

#### 里程碑 M4：跨段插队调度、内置经典示例集与体验打磨
- **开发内容**：
  1. 实现 `POST /api/games/{id}/prioritize` 跨段点击动态插队生成机制。
  2. 精选内置 4 盘代表性示例棋谱（开局速胜陷阱、经典弃子攻王名局、典型初中级战术失误局、慢速局面型转换局），支持零门槛一键体验。
  3. 完善棋盘快捷键（`←`/`→` 步进主线、`Space` 切换下一分镜、`Esc` 一键回主线）、本地 JSON 结果缓存（同一 PGN 二次打开瞬时加载）与网络异常边界测试。
- **独立验收标准**：
  - 全链路端到端流畅运行，随机跳点点击、断网降级、畸形 PGN 输入均有优雅反馈，达到可直接演示发布的 Web App 品质。

---

## 7. 已确认的架构与产品细节决策记录（Decision Log）

1. **Stockfish 本地部署**：已确认 —— 通过 `backend/scripts/setup_assets.py` 自动下载官方 Stockfish Windows x86-64 AVX2 二进制至 `backend/bin/stockfish/`（`.gitignore` 忽略），同时支持 `.env` 的 `STOCKFISH_PATH` 覆盖。
2. **密钥保护与思考模式**：已确认 —— 将 `api/` 纳入 `.gitignore` 严格保护；优先读取 `DEEPSEEK_API_KEY`，开发环境回退读取 `api/deepseek-api.txt`；默认**全程开启 `deepseek-flash` 思考模式**（常规段 `reasoning_effort="low"`，复杂关键段 `"medium"`）。
3. **分镜支线默认播放交互**：已确认 —— **手动触发模式（选项 B）**。切换至含 `variation_moves` 的分镜时先定格在 `anchor` 锚点盘面展示静态箭头/高亮，由玩家自主点击「▶ 自动演示支线」或「单步步进」展开变化。
4. **本地复盘结果缓存**：已确认 —— 启用按 PGN `SHA-256` 哈希在 `backend/.cache/games/` 持久化 JSON 缓存，重复打开 0 秒瞬开且免重复消耗 Token，同时提供前端“强制重新分析”开关。
5. **记谱习惯与教练人格扩展性**：已确认 —— 统一采用**国际通用代数记谱法（SAN，如 `14. Be3`、`14...Qxd4`）**；默认采用**温和鼓励型私教人格**，并在 `backend/app/director/personas.py` 中抽象 `CoachPersona` 人格配置体系，为未来自定义/切换多种教练人格预留插槽。
