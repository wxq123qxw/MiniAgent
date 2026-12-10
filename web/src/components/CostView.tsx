import { api } from '../api'
import { useAsync } from '../useAsync'
import type { CostConfigRow, CostItem, LimitationsResponse } from '../types'
import { LimitHint } from './LimitationsPanel'

function Stack({
  prompt,
  completion,
  cached,
  scale,
}: {
  prompt: number
  completion: number
  cached: number
  scale: number
}) {
  const total = prompt + completion + cached
  const width = scale > 0 ? (total / scale) * 100 : 0
  const pct = (v: number) => (total > 0 ? (v / total) * 100 : 0)
  return (
    <div className="h-3 w-full rounded bg-slate-900">
      <div className="flex h-3 overflow-hidden rounded" style={{ width: `${Math.max(width, 0.5)}%` }}>
        <div className="bg-sky-500" style={{ width: `${pct(prompt)}%` }} title={`prompt ${prompt}`} />
        <div className="bg-violet-500" style={{ width: `${pct(completion)}%` }} title={`completion ${completion}`} />
        <div className="bg-emerald-500" style={{ width: `${pct(cached)}%` }} title={`cached ${cached}`} />
      </div>
    </div>
  )
}

function ConfigRow({ row }: { row: CostConfigRow }) {
  const bad = !row.token_usable
  return (
    <tr className="border-b border-slate-800/70">
      <td className="py-1 pr-2 font-medium text-slate-200">
        {row.config_id}
        {row.variant ? `(${row.variant})` : ''}
      </td>
      <td className="py-1 pr-2 text-slate-400">{row.framework}</td>
      <td className="py-1 pr-2 text-slate-400">{row.n_runs}</td>
      <td className="py-1 pr-2 text-slate-400">{row.n_items}</td>
      <td className={`py-1 pr-2 ${bad ? 'text-red-300 line-through' : ''}`}>{row.mean_prompt_per_item}</td>
      <td className={`py-1 pr-2 ${bad ? 'text-red-300 line-through' : ''}`}>{row.mean_completion_per_item}</td>
      <td className={`py-1 pr-2 ${bad ? 'text-red-300 line-through' : ''}`}>{row.mean_cached_per_item}</td>
      <td className="py-1 pr-2">{row.mean_llm_calls_per_item}</td>
      <td className="py-1 pr-2 text-slate-400" title="MiniAgent 与 LG 口径不可比">
        {row.mean_tool_calls_per_item}
      </td>
      <td className="py-1 pr-2">
        {bad ? (
          <span className="rounded bg-red-950/70 px-1 text-[10px] text-red-300">token 不可用</span>
        ) : (
          <span className="text-[10px] text-slate-500">ok</span>
        )}
      </td>
    </tr>
  )
}

export function CostView({ runId, limits }: { runId: string; limits: LimitationsResponse | null }) {
  const { data, loading, error } = useAsync(() => api.cost(runId, 20), [runId])

  if (loading) return <div className="p-3 text-xs text-slate-400">加载成本瀑布…</div>
  if (error) return <div className="p-3 text-xs text-red-300">成本加载失败：{error}</div>
  if (!data) return null

  const maxItemTotal = Math.max(
    1,
    ...data.per_item_top.map((i: CostItem) => i.tokens.total),
    data.per_item_rest?.tokens.total ?? 0,
  )
  const runTotal = data.run.prompt + data.run.completion + data.run.cached

  return (
    <div className="space-y-3">
      {!data.token_usable && (
        <div className="rounded border border-red-700/70 bg-red-950/60 px-2 py-1 text-xs text-red-200">
          <span className="font-semibold">本 run 的 token / 成本数字不可用</span>
          （LG2 记账缺陷修复前的旧口径）。下面所有 token 分解仅供排查，不得作结论。
        </div>
      )}
      {data.notes.map((n, i) => (
        <div key={i} className="rounded border border-amber-700/60 bg-amber-950/40 px-2 py-1 text-xs text-amber-200">
          {n}
        </div>
      ))}
      <LimitHint limits={limits} ids={['role_breakdown_unavailable', 'tool_calls_not_comparable']} />

      <div className="rounded border border-slate-800 bg-slate-900/60 p-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-semibold text-slate-200">run 总量（prompt / completion / cached）</span>
          <span className="text-slate-400">
            LLM {data.run.llm_calls_total ?? '—'} 次 · 工具 {data.run.tool_calls_total ?? '—'} 次 · cost_usd{' '}
            {data.run.cost_usd}
          </span>
        </div>
        <div className="mt-2">
          <Stack
            prompt={data.run.prompt}
            completion={data.run.completion}
            cached={data.run.cached}
            scale={runTotal || 1}
          />
        </div>
        <div className="mt-1 flex flex-wrap gap-3 text-[11px] text-slate-400">
          <span className="text-sky-300">prompt {data.run.prompt.toLocaleString()}</span>
          <span className="text-violet-300">completion {data.run.completion.toLocaleString()}</span>
          <span className="text-emerald-300">cached {data.run.cached.toLocaleString()}</span>
          <span>合计 {runTotal.toLocaleString()}</span>
        </div>
      </div>

      <div className="rounded border border-slate-800 bg-slate-900/60 p-2">
        <div className="text-xs font-semibold text-slate-200">
          按 item 分解（token 总量前 {data.per_item_top.length} 条）
        </div>
        <div className="mt-2 space-y-1">
          {data.per_item_top.map((it) => (
            <div key={it.idx} className="flex items-center gap-2 text-[11px]">
              <span className="w-16 shrink-0 text-slate-400">item #{it.idx}</span>
              <div className="flex-1">
                <Stack
                  prompt={it.tokens.prompt}
                  completion={it.tokens.completion}
                  cached={it.tokens.cached}
                  scale={maxItemTotal}
                />
              </div>
              <span className="w-28 shrink-0 text-right text-slate-400">
                {it.tokens.total.toLocaleString()} tok · LLM {it.llm_calls} · 工具 {it.tool_calls}
              </span>
            </div>
          ))}
          {data.per_item_rest && (
            <div className="flex items-center gap-2 text-[11px]">
              <span className="w-16 shrink-0 text-slate-500">其余 {data.per_item_rest.n_items} 条</span>
              <div className="flex-1">
                <Stack
                  prompt={data.per_item_rest.tokens.prompt}
                  completion={data.per_item_rest.tokens.completion}
                  cached={data.per_item_rest.tokens.cached}
                  scale={maxItemTotal}
                />
              </div>
              <span className="w-28 shrink-0 text-right text-slate-500">
                {data.per_item_rest.tokens.total.toLocaleString()} tok
              </span>
            </div>
          )}
        </div>
      </div>

      <div className="rounded border border-slate-800 bg-slate-900/60 p-2">
        <div className="text-xs font-semibold text-slate-200">
          按配置分解（同一 eval_set + split + track 的所有 run；每 item 均值）
        </div>
        <div className="mt-2 overflow-x-auto">
          <table className="w-full min-w-[720px] border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-700 text-left text-slate-400">
                <th className="py-1 pr-2">配置</th>
                <th className="py-1 pr-2">框架</th>
                <th className="py-1 pr-2">run 数</th>
                <th className="py-1 pr-2">item 数</th>
                <th className="py-1 pr-2">prompt/item</th>
                <th className="py-1 pr-2">completion/item</th>
                <th className="py-1 pr-2">cached/item</th>
                <th className="py-1 pr-2">LLM/item</th>
                <th className="py-1 pr-2">工具/item</th>
                <th className="py-1 pr-2">口径</th>
              </tr>
            </thead>
            <tbody>
              {data.by_config.map((row) => (
                <ConfigRow key={`${row.config_id}-${row.variant}-${row.framework}`} row={row} />
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="rounded border border-slate-700 bg-slate-900/40 px-2 py-1 text-xs text-slate-400">
        按角色分解：<span className="text-amber-300">不可用</span> —— {data.by_role.reason}
      </div>
    </div>
  )
}
