import type {
  CompareResponse,
  ComparisonRow,
  CostResponse,
  GanttResponse,
  ItemDetail,
  ItemsResponse,
  LimitationsResponse,
  RunDetail,
  RunsResponse,
  TreeResponse,
} from './types'

async function get<T>(path: string, params?: Record<string, string | number | undefined | null>): Promise<T> {
  const url = new URL(path, window.location.origin)
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null && v !== '') url.searchParams.set(k, String(v))
    }
  }
  const res = await fetch(url.toString())
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body?.detail ?? detail
    } catch {
      /* 非 JSON 错误体，忽略 */
    }
    throw new Error(`${res.status} ${detail}`)
  }
  return (await res.json()) as T
}

const rid = (runId: string) => encodeURIComponent(runId)

export const api = {
  health: () => get<{ status: string; read_only: boolean; gold_endpoint: string; frontend_built: boolean; n_runs: number }>('/api/health'),
  runs: () => get<RunsResponse>('/api/runs'),
  summary: (runId: string) => get<RunDetail>(`/api/runs/${rid(runId)}/summary`),
  items: (runId: string) => get<ItemsResponse>(`/api/runs/${rid(runId)}/items`),
  item: (runId: string, idx: number) => get<ItemDetail>(`/api/runs/${rid(runId)}/items/${idx}`),
  tree: (runId: string, idx?: number) => get<TreeResponse>(`/api/runs/${rid(runId)}/tree`, { idx }),
  gantt: (runId: string) => get<GanttResponse>(`/api/runs/${rid(runId)}/gantt`),
  cost: (runId: string, topN = 20) => get<CostResponse>(`/api/runs/${rid(runId)}/cost`, { top_n: topN }),
  compare: (a: string, b: string, idx: number) => get<CompareResponse>('/api/compare', { a, b, idx }),
  limitations: () => get<LimitationsResponse>('/api/limitations'),
  comparisons: () => get<{ n: number; rows: ComparisonRow[] }>('/api/comparisons'),
}
