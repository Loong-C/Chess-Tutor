"""语义提取层核心 Schema（MoveFact 及相关结构化事实模型）。"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class MoveCategory(str, Enum):
    BOOK = "book"               # 标准开局理论步
    BRILLIANT = "brilliant"     # 妙手：含弃子/反直觉的顶级好棋 (!!)
    GREAT = "great"             # 唯一解/关键好棋：PV1 显著优于 PV2 (!)
    BEST = "best"               # 引擎首选稳健步
    GOOD = "good"               # 常规稳健步 (胜率损失 < 5%)
    INACCURACY = "inaccuracy"   # 不精准 (?!)
    MISTAKE = "mistake"         # 失误 (?)
    BLUNDER = "blunder"         # 漏着 (??)


class CommentaryTier(str, Enum):
    CONCISE = "concise"         # 常规/开局步：1 句话精炼点评 + 1~2 条柔和意图箭头
    CRITICAL = "critical"       # 关键转折步：多幕分镜脚本 (Beats) + 支线对比推演


class GamePhase(str, Enum):
    OPENING = "opening"
    MIDDLEGAME = "middlegame"
    ENDGAME = "endgame"


class TacticalMotifType(str, Enum):
    ABSOLUTE_PIN = "absolute_pin"               # 绝对牵制（对王）
    RELATIVE_PIN = "relative_pin"               # 相对牵制（对高价值子）
    FORK = "fork"                               # 捉双 / 多重打击
    SKEWER = "skewer"                           # 串击
    DISCOVERED_ATTACK = "discovered_attack"     # 闪击
    DISCOVERED_CHECK = "discovered_check"       # 闪将
    DOUBLE_CHECK = "double_check"               # 双将
    HANGING_PIECE = "hanging_piece"             # 无保护悬子 / 送吃
    DRAW = "draw"
    KING_EXPOSURE = "king_exposure"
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
    CAPTURE = "capture"
    FAVORABLE_EXCHANGE = "favorable_exchange"           # 兑子简化 / 消除对手强子
    MANEUVER_REPOSITION = "maneuver_reposition"         # 调子改善位置（结合后续 PV 路线）
    CHECK_EVASION = "check_evasion"                     # 应将（逃王/吃将军子/垫子）
    PASSED_PAWN_ADVANCE = "passed_pawn_advance"         # 推进通路兵 / 升变赛跑
    ENDGAME_KING_ACTIVITY = "endgame_king_activity"     # 残局王激活 / 抢占关键格
    PROMOTION_THREAT = "promotion_threat"               # 兵升变 / 直接升变威胁


class ArrowBrush(str, Enum):
    INTENT_BLUE = "intentBlue"   # 蓝色柔和：常规意图、保护、调子路线、控制线
    BEST_GREEN = "bestGreen"     # 绿色醒目：推荐最佳走法、正面收益
    THREAT_RED = "threatRed"     # 红色醒目：直接威胁、捉双打击、吃悬子、杀棋
    WARN_AMBER = "warnAmber"     # 琥珀警示：牵制射线、被封锁路线、暴露弱点


class CandidateArrow(BaseModel):
    id: str = Field(..., description="候选箭头短 ID，如 A1, A2")
    orig: str = Field(..., pattern="^[a-h][1-8]$")
    dest: str = Field(..., pattern="^[a-h][1-8]$")
    brush: ArrowBrush
    reason: str = Field(..., description="确定性几何含义说明")
    branch_id: Literal["played_board", "punishment_line", "best_line", "continuation_line"] = "played_board"
    anchor: Literal["after_move", "before_move"] = "after_move"
    ply_offset: int = Field(0, ge=0, description="在对应分支中的半回合偏移，0 表示直接绑定锚点盘面")
    relation: str = Field("", description="箭头关系类型（如 pv_punish / pv_best / mate / fork / intent）")


class TacticalFact(BaseModel):
    motif: TacticalMotifType
    side: Literal["mover", "opponent"]
    triggered_in: Literal["played_board", "punishment_pv", "best_pv"]
    actor_square: Optional[str] = None
    actor_squares: list[str] = Field(default_factory=list)
    target_squares: list[str] = Field(default_factory=list)
    ray_squares: list[str] = Field(default_factory=list)
    attack_edges: list[tuple[str, str]] = Field(default_factory=list, description="直接攻击的起点与目标格")
    see_gain_cp: Optional[int] = Field(None, description="可复核的静态交换评估净得失（厘兵）")
    salience_score: Optional[int] = Field(None, description="战术显著度排序分（不与 SEE 混用）")
    is_forced: bool = True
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
    material_diff_mover_cp: int = Field(..., description="分支结算时相对于走前的己方子力净变化（含实战着）")
    material_diff_from_anchor_cp: Optional[int] = Field(None, description="分支结算时相对于锚点盘面的己方子力净变化")
    is_material_settled: bool = Field(True, description="子力交换是否已跨过明显反吃完成结算")
    end_termination: Optional[str] = Field(None, description="分支末端终局类型（如 checkmate/stalemate）")
    end_winner: Optional[Literal["white", "black", "draw"]] = Field(None, description="分支末端真实胜者")
    summary: str = Field(..., description="分支关键事件摘要")


class OpeningInfo(BaseModel):
    eco: str
    name_en: str
    name_zh: str
    is_last_book_move: bool = False


class MoveFact(BaseModel):
    ply: int = Field(..., ge=1)
    move_number: int = Field(..., ge=1)
    mover: Literal["white", "black"]
    san: str
    uci: str
    fen_before: str
    fen_after: str
    game_phase: GamePhase

    # 引擎评估（白方视角存储）与走子方得失（Mover-POV）
    eval_cp_white_before: Optional[int] = None
    eval_cp_white_after: Optional[int] = None
    mate_white_before: Optional[int] = None
    mate_white_after: Optional[int] = None
    win_pct_white_before: float
    win_pct_white_after: float
    mover_win_delta: float = Field(..., description="走子方期望胜率变化，负值代表亏损")
    uniqueness_gap_win_pct: float = Field(0.0, description="走子前 PV1 与 PV2 期望胜率差")
    category: MoveCategory
    tier: CommentaryTier

    # 最佳着法对照
    best_move_uci: str
    best_move_san: str
    is_top_engine_choice: bool

    # 结构化语义事实（LLM 的唯一事实依据）
    opening: Optional[OpeningInfo] = None
    intents: list[IntentFact] = Field(default_factory=list)
    tactics: list[TacticalFact] = Field(default_factory=list)
    variations: list[VariationBranch] = Field(default_factory=list)

    # 防幻觉坐标白名单
    candidate_arrows: list[CandidateArrow] = Field(default_factory=list)
    referenced_squares: list[str] = Field(default_factory=list)

    # 终局、重复局面与杀距元数据
    termination_after: Optional[str] = None
    winner_after: Optional[Literal["white", "black", "draw"]] = None
    legal_moves_count_after: Optional[int] = None
    repetition_count_after: Optional[int] = None
    claimable_draw_after: Optional[str] = None
    mate_distance_change: Optional[str] = None

    # 远期能力雷达图与棋手画像预留字段
    skill_tags: list[str] = Field(default_factory=list)
