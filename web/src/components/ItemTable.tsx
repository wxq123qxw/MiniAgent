import { useMemo, useState } from 'react'
import { api } from '../api'
import { useAsync } from '../useAsync'
import type { ItemRow, LimitationsResponse } from '../types'
import { LimitHint } from './LimitationsPanel'

type SortKey = 'idx' | 'score' | 'latency' | 'tokens' | 'llm' | 'tool'

function scoreOf(r: ItemRow): number | null {
  const s = r.score
  if (!s) return null
  if (typeof s.poem_item === 'number') return s.poem_item
  if (typeof s.flag_item === 'number') return s.flag_item
  return null
}

export function ItemTable({
  runId,
  limits,
  onSelectItem,
}: {
  runId: string
  limits: LimitationsResponse | null
  onSelectItem: (idx: number) => void
}) {
  const { data, loading, error } = useAsync(() => api.items(runId), [runId])
  const [sortKey, setSortKey] = useState<SortKey>('idx')
  const [desc, setDesc] = useState(false)
  const [onlyBad, setOnlyBad] = useState(false)

  const rows = useMemo(() => {
    if (!data) return []
    const filtered = onlyBad
      ? data.items.filter((r) => r.failures.length > 0 || r.termination !== 'ok' || r.degraded)
      : data.items
    const val = (r: ItemRow): number => {
      switch (sortKey) {
        case 'score':
          return scoreOf(r) ?? -1
        case 'latency':
          return r.latency_ms
        case 'tokens':
          return r.tokens.total
        case 'llm':
          return r.llm_calls
        case 'tool':
          return r.tool_calls
        default:
          return r.idx
      }
    }
    return [...filtered].sort((a, b) => (desc ? val(b) - val(a) : val(a) - val(b)))
  }, [data, sortKey, desc, onlyBad])

  if (loading) return <div className="p-3 text-xs text-slate-400">加载 item 表…</div>
  if (error) return <div className="p-3 text-xs text-red-300">item 表加载失败：{error}</div>
  if (!data) return null

  const th = (key: SortKey, label: string) => (
    <th className="py-1 pr-2">
      <button
        type="button"
        onClick={() => {
          if (sortKey === key) setDesc((v) => !v)
          else {
            setSortKey(key)
            setDesc(key !== 'idx')
          }
        }}
        className="text-left text-slate-400 hover:text-slate-200"
      >
        {label}
        {sortKey === key ? (desc ? ' ↓' : ' ↑') : ''}
      </button>
    </th>
  )

  return (
    <div className="space-y-2">
      <LimitHint limits={limits} ids={['item_score_caliber', 'main_conclusion_scope']} />
      {!data.token_usable && (
        <div className="rounded border border-red-700/70 bg-red-950/60 px-2 py-1 text-xs text-red-200">
          本 run 是 LG2 → token 列不可用。
        </div>
      )}
      {!data.has_scores && (
        <div className="rounded border border-amber-700/60 bg-amber-950/40 px-2 py-1 text-xs text-amber-200">
          本 run 没有打分产物 → 无 item 分列。
        </div>
      )}

      <div className="flex flex-wrap items-center gap-3 text-xs">
        <label className="flex items-center gap-1 text-slate-300">
          <input type="checkbox" checked={onlyBad} onChange={(e) => setOnlyBad(e.target.checked)} />
          只看异常（失败 / 非 ok / 降级）
        </label>
        <span className="text-slate-500">
          {rows.length} / {data.items.length} 条
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[760px] border-collapse text-xs">
          <thead>
            <tr className="border-b border-slate-700">
              {th('idx', 'idx')}
              <th className="py-1 pr-2 text-left text-slate-400">termination</th>
              {th('score', 'item 分')}
              {th('llm', 'LLM')}
              {th('tool', '工具')}
              {th('tokens', 'tokens')}
              {th('latency', 'latency_ms')}
              <th className="py-1 pr-2 text-left text-slate-400">失败</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const sc = scoreOf(r)
              const bad = r.failures.length > 0 || r.termination !== 'ok'
              return (
                <tr
                  key={r.idx}
                  onClick={() => onSelectItem(r.idx)}
                  className="cursor-pointer border-b border-slate-800/70 hover:bg-slate-900/70"
                >
                  <td className="py-1 pr-2 text-sky-300 underline decoration-dotted">#{r.idx}</td>
                  <td className={`py-1 pr-2 ${bad ? 'text-red-300' : 'text-emerald-300'}`}>{r.termination}</td>
                  <td className="py-1 pr-2 text-slate-200">{sc === null ? '—' : sc.toFixed(4)}</td>
                  <td className="py-1 pr-2">{r.llm_calls}</td>
                  <td className="py-1 pr-2 text-slate-400">{r.tool_calls}</td>
                  <td className={`py-1 pr-2 ${data.token_usable ? '' : 'text-red-300 line-through'}`}>
                    {r.tokens.total.toLocaleString()}
                  </td>
                  <td className="py-1 pr-2 text-slate-400">
                    {data.latency_recorded ? r.latency_ms : '未记录'}
                  </td>
                  <td className="py-1 pr-2 text-red-300">{r.failures.length > 0 ? r.failures.length : ''}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
