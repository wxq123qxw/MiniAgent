import type { LimitationsResponse, RunDetail } from '../types'
import { LimitHint } from './LimitationsPanel'

function fmt(n: number | null | undefined, digits = 0): string {
  if (n === null || n === undefined) return '—'
  return n.toLocaleString('en-US', { maximumFractionDigits: digits })
}

function Metric({
  label,
  value,
  strike,
  note,
}: {
  label: string
  value: string
  strike?: boolean
  note?: string
}) {
  return (
    <div className="rounded border border-slate-800 bg-slate-900/60 px-2 py-1.5">
      <div className="text-[11px] text-slate-400">{label}</div>
      <div className={`text-sm font-medium ${strike ? 'text-red-300 line-through' : 'text-slate-100'}`}>{value}</div>
      {note && <div className="text-[10px] text-red-300">{note}</div>}
    </div>
  )
}

export function SummaryCard({ detail, limits }: { detail: RunDetail; limits: LimitationsResponse | null }) {
  const r = detail.run
  const term = Object.entries(r.termination_counts || {})
  const cached = r.manifest?.cached === true
  const mainScope = r.split === 'locked' || r.eval_set === 'task2_official_125'

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="text-sm font-semibold text-slate-100">{r.run_id}</h2>
        <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
          {r.config_id}
          {r.variant ? `(${r.variant})` : ''} · {r.framework}
        </span>
        <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
          {r.eval_set}
          {r.split ? `:${r.split}` : ''} · seed {r.seed ?? '—'}
        </span>
        {r.manifest?.role && (
          <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-slate-400">manifest role={r.manifest.role}</span>
        )}
        {!mainScope && (
          <span className="rounded border border-amber-700/60 bg-amber-950/50 px-2 py-0.5 text-xs text-amber-200">
            非主结论口径（dev / p1dev）
          </span>
        )}
      </div>

      {/* 口径告警：不能藏 */}
      <div className="mt-2 space-y-1">
        {!r.token_usable && (
          <div className="rounded border border-red-700/70 bg-red-950/60 px-2 py-1 text-xs text-red-200">
            <span className="font-semibold">LG2 的 token / 成本数字不可用</span>
            （记账缺陷修复前的旧口径；契约门禁 §8.2 在 3 个 seed 上未通过且不可裁定）。下面的 token 数字仅供排查，
            <span className="underline">不得作为结论</span>。
          </div>
        )}
        {!r.latency_recorded && (
          <div className="rounded border border-amber-700/60 bg-amber-950/50 px-2 py-1 text-xs text-amber-200">
            该 run 的延迟记 0（未测量），不能与其它 run 比较延迟。
          </div>
        )}
        {cached && (
          <div className="rounded border border-slate-700 bg-slate-800/60 px-2 py-1 text-xs text-slate-300">
            manifest 条目 <code>cached=true</code> → manifest 的 wall_seconds 记 0；真实耗时取本 run 的 summary.json：
            <span className="font-medium"> {fmt(r.wall_seconds, 1)} s</span>。
          </div>
        )}
        {!r.has_metrics && (
          <div className="rounded border border-amber-700/60 bg-amber-950/50 px-2 py-1 text-xs text-amber-200">
            本 run 没有打分产物（results/metrics_*.json 缺失）→ 无分数、无 item 分。
          </div>
        )}
        <LimitHint limits={limits} ids={['item_score_caliber']} />
      </div>

      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-6">
        <Metric label="item 数" value={fmt(r.n_items)} />
        <Metric
          label="分数（item 级口径）"
          value={r.score !== null && r.score !== undefined ? r.score.toFixed(4) : '无'}
          note={r.score !== null && r.score !== undefined ? '不能与 P1 锚点比' : undefined}
        />
        <Metric label="parse_ok_rate" value={r.parse_ok_rate !== null && r.parse_ok_rate !== undefined ? r.parse_ok_rate.toFixed(4) : '—'} />
        <Metric label="LLM 调用 均值/总" value={`${fmt(r.llm_calls_mean, 2)} / ${fmt(r.llm_calls_total)}`} />
        <Metric
          label="工具调用 总"
          value={fmt(r.tool_calls_total)}
          note={r.is_langgraph ? '与 MiniAgent 口径不可比' : undefined}
        />
        <Metric label="wall_seconds" value={fmt(r.wall_seconds, 1)} />
        <Metric
          label="prompt tokens"
          value={fmt(r.prompt_tokens)}
          strike={!r.token_usable}
          note={!r.token_usable ? '不可用' : undefined}
        />
        <Metric
          label="completion tokens"
          value={fmt(r.completion_tokens)}
          strike={!r.token_usable}
          note={!r.token_usable ? '不可用' : undefined}
        />
        <Metric label="cached tokens" value={fmt(r.cached_tokens)} strike={!r.token_usable} />
        <Metric label="cost_usd" value={fmt(r.cost_usd, 6)} strike={!r.token_usable} />
        <Metric
          label="latency P50 / P95 (ms)"
          value={r.latency_recorded ? `${fmt(r.latency_ms_p50)} / ${fmt(r.latency_ms_p95)}` : '未记录'}
        />
        <Metric label="degraded / retries" value={`${fmt(r.degraded_items)} / ${fmt(r.retries_total)}`} />
      </div>

      <div className="mt-2 flex flex-wrap gap-1 text-xs text-slate-400">
        <span>termination：</span>
        {term.length === 0 && <span>—</span>}
        {term.map(([k, v]) => (
          <span
            key={k}
            className={`rounded px-1.5 py-0.5 ${
              k === 'ok' ? 'bg-emerald-950/60 text-emerald-300' : 'bg-red-950/60 text-red-300'
            }`}
          >
            {k} = {v}
          </span>
        ))}
      </div>

      {r.item_metrics && (
        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-400">
          {Object.entries(r.item_metrics).map(([k, v]) => (
            <span key={k}>
              {k}: <span className="text-slate-200">{typeof v === 'number' ? v.toFixed(4) : String(v)}</span>
            </span>
          ))}
        </div>
      )}

      {r.compliance && <div className="mt-2 text-[11px] text-slate-500">合规声明：{r.compliance}</div>}
    </div>
  )
}
