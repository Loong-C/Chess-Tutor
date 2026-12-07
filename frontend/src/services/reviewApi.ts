import type {
  CoachPersona,
  GameImportResponse,
  ModelOption,
  MoveCommentary,
  MoveFact,
  PositionAskRequest,
  PositionAskResponse,
  SampleGameSummary,
} from '../types/chess';

const API_BASE = '/api';

export async function fetchSamples(): Promise<SampleGameSummary[]> {
  const res = await fetch(`${API_BASE}/samples`);
  if (!res.ok) throw new Error('无法加载内置示例棋谱');
  return res.json();
}

export async function fetchPersonas(): Promise<CoachPersona[]> {
  const res = await fetch(`${API_BASE}/personas`);
  if (!res.ok) return [];
  return res.json();
}

export async function fetchModels(): Promise<ModelOption[]> {
  const res = await fetch(`${API_BASE}/models`);
  if (!res.ok) return [];
  return res.json();
}

export async function importGame(
  pgn: string,
  options?: { forceReanalyze?: boolean; persona?: string; model?: string }
): Promise<GameImportResponse> {
  const res = await fetch(`${API_BASE}/games`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      pgn,
      force_reanalyze: options?.forceReanalyze ?? false,
      persona: options?.persona ?? 'gentle_mentor',
      model: options?.model ?? 'gemini-4-hydrogen',
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: '棋谱导入失败' }));
    throw new Error(err.detail || '棋谱导入失败');
  }
  return res.json();
}

export async function prioritizePly(gameId: string, ply: number): Promise<void> {
  try {
    await fetch(`${API_BASE}/games/${gameId}/prioritize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ply }),
    });
  } catch {
    // 非阻塞优化请求，忽略网络偶发失败
  }
}

export async function askPositionCoach(
  req: PositionAskRequest
): Promise<PositionAskResponse> {
  const res = await fetch(`${API_BASE}/positions/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: '教练暂时无法回应，请稍后重试' }));
    throw new Error(err.detail || '提问失败');
  }
  return res.json();
}

export interface StreamHandlers {
  onSyncState?: (payload: {
    status: 'queued' | 'analyzing' | 'completed' | 'error';
    analyzed_plies: number;
    commented_plies: number;
    total_plies: number;
    facts: MoveFact[];
    commentaries: MoveCommentary[];
  }) => void;
  onEvalBatch?: (payload: {
    facts: MoveFact[];
    analyzed_plies: number;
    total_plies: number;
  }) => void;
  onCommentaryChunk?: (payload: {
    chunk_id: number;
    ply_range: [number, number];
    commentaries: MoveCommentary[];
    commented_plies: number;
    total_plies: number;
  }) => void;
  onDone?: () => void;
  onError?: (msg: string) => void;
}

export function subscribeGameStream(
  gameId: string,
  handlers: StreamHandlers
): () => void {
  const es = new EventSource(`${API_BASE}/games/${gameId}/stream`);

  es.addEventListener('sync_state', (e) => {
    try {
      handlers.onSyncState?.(JSON.parse((e as MessageEvent).data));
    } catch {
      /* ignore */
    }
  });

  es.addEventListener('eval_batch', (e) => {
    try {
      handlers.onEvalBatch?.(JSON.parse((e as MessageEvent).data));
    } catch {
      /* ignore */
    }
  });

  es.addEventListener('commentary_chunk', (e) => {
    try {
      handlers.onCommentaryChunk?.(JSON.parse((e as MessageEvent).data));
    } catch {
      /* ignore */
    }
  });

  es.addEventListener('done', () => {
    handlers.onDone?.();
    es.close();
  });

  es.addEventListener('error', (e) => {
    const me = e as MessageEvent;
    if (me.data) {
      try {
        const parsed = JSON.parse(me.data);
        handlers.onError?.(parsed.message || '复盘流中断');
      } catch {
        handlers.onError?.('复盘流连接异常');
      }
      es.close();
    }
  });

  return () => {
    es.close();
  };
}
