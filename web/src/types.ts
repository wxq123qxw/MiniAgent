// 与 web/backend 的返回体一一对应（后端是唯一事实来源）。

export interface Tokens {
  prompt: number
  completion: number
  cached: number
  total: number
}

export interface ManifestEntry {
  config_id: string
  track: string
  eval_set: string
  split: string | null
  seed: number
  variant: string
  role: string
  framework: string
  order_index: number
  run_dir: string
  exit_code: number
  wall_seconds: number
  cached: boolean
}

export interface Run {
  run_id: string
  group: string
  config_id: string
  variant: string
  framework: string
  backend: string
  track: string
  task: string
  eval_set: string
  split: string
  seed: number | null
  n_items: number | null
  n_failed_items: number | null
  wall_seconds: number | null
  llm_calls_total: number | null
  llm_calls_mean: number | null
  tool_calls_total: number | null
  prompt_tokens: number | null
  completion_tokens: number | null
  cached_tokens: number | null
  cost_usd: number | null
  latency_ms_p50: number | null
  latency_ms_p95: number | null
  retries_total: number | null
  truncated_calls: number | null
  parse_ok_rate: number | null
  termination_counts: Record<string, number>
  degraded_items: number | null
  compliance?: string | null
  config_sha256?: string | null
  score: number | null
  item_metrics?: Record<string, number> | null
  has_metrics: boolean
  has_spans: boolean
  manifest?: ManifestEntry | null
  token_usable: boolean
  is_lg2: boolean
  is_langgraph: boolean
  latency_recorded: boolean
}

export interface RunsResponse {
  n_runs: number
  runs: Run[]
  n_with_spans: number
  n_with_metrics: number
}

export interface RunDetail {
  run: Run
  summary: Record<string, any>
  config: Record<string, any>
  metrics_summary: Record<string, any>
  corpus: Record<string, any>
  excluded_idx: number[]
  bert_fingerprint?: string | null
}

export interface TreeNode {
  id: string
  kind: string
  label: string
  status: string
  metrics: Record<string, any>
  children: TreeNode[]
}

export interface TreeResponse {
  run_id: string
  source: string
  spans_available: boolean
  n_spans: number
  n_skipped_lines: number
  note: string
  root: TreeNode
}

export interface GanttBar {
  id: string
  label: string
  kind?: string
  idx?: number
  start_ms: number
  duration_ms: number
  recorded: boolean
  status: string
  termination?: string
  degraded?: boolean
  tokens?: Tokens
}

export interface GanttResponse {
  run_id: string
  mode: 'spans' | 'items'
  axis: string
  note: string
  bars: GanttBar[]
  summary: Record<string, any>
}

export interface CostItem {
  idx: number
  tokens: Tokens
  llm_calls: number
  tool_calls: number
  cost_usd: number
  termination: string
}

export interface CostRest {
  n_items: number
  tokens: Tokens
  llm_calls: number
  tool_calls: number
}

export interface CostConfigRow {
  config_id: string
  variant: string
  framework: string
  n_runs: number
  n_items: number
  prompt: number
  completion: number
  cached: number
  llm_calls: number
  tool_calls: number
  cost_usd: number
  token_usable: boolean
  run_ids: string[]
  mean_prompt_per_item: number
  mean_completion_per_item: number
  mean_cached_per_item: number
  mean_llm_calls_per_item: number
  mean_tool_calls_per_item: number
}

export interface CostResponse {
  run_id: string
  token_usable: boolean
  notes: string[]
  run: {
    prompt: number
    completion: number
    cached: number
    llm_calls_total: number | null
    tool_calls_total: number | null
    cost_usd: number
    n_items: number | null
  }
  per_item_top: CostItem[]
  per_item_rest: CostRest | null
  by_config: CostConfigRow[]
  by_role: { available: boolean; reason: string }
}

export interface Failure {
  level?: string
  error?: string
}

export interface ItemRow {
  idx: number
  termination: string
  degraded: boolean
  parse_ok: boolean
  finish_reason: string
  llm_calls: number
  tool_calls: number
  tokens: Tokens
  cost_usd: number
  latency_ms: number
  retries: number
  truncated_calls: number
  failures: Failure[]
  variant?: string
  score: Record<string, any> | null
}

export interface ItemsResponse {
  run_id: string
  token_usable: boolean
  latency_recorded: boolean
  has_scores: boolean
  n_items: number
  items: ItemRow[]
}

export interface ItemDetail {
  run_id: string
  idx: number
  token_usable: boolean
  latency_recorded: boolean
  row: Record<string, any>
  tokens: Tokens
  record: Record<string, any> | null
  score: Record<string, any> | null
  failures: Failure[]
}

export interface Limitation {
  id: string
  severity: string
  title: string
  detail: string
  source: string
  applies_to: string[]
}

export interface LimitationsResponse {
  limitations: Limitation[]
  statements: { id: string; title: string; text: string }[]
  s4_flags: Record<string, any>
}

export interface CompareResponse {
  idx: number
  a: { run: Run; item: ItemDetail }
  b: { run: Run; item: ItemDetail }
  deltas: Record<string, { a: any; b: any; delta: any; comparable?: boolean }>
  notes: string[]
}

export interface ComparisonRow {
  comparison: string
  eval_set: string
  split: string
  track: string
  unit: string
  n_items: string
  a_mean: string
  b_mean: string
  abs_diff: string
  ci95_diff: string
  significant: string
  verdict: string
}
