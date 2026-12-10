import { useState } from 'react'
import { api } from '../api'
import { useAsync } from '../useAsync'
import type { Limitation, LimitationsResponse } from '../types'
import { AlertTriangle, ChevronDown, ChevronUp } from 'lucide-react'

const SEVERITY_CLASS: Record<string, string> = {
  blocker: 'bg-red-950/70 text-red-200 border-red-700/70',
  warn: 'bg-amber-950/60 text-amber-200 border-amber-700/60',
  info: 'bg-slate-800 text-slate-200 border-slate-600',
}

function chip(lim: Limitation) {
  return SEVERITY_CLASS[lim.severity] ?? SEVERITY_CLASS.info
}

/** 已知限制：常驻显示标题，详情可展开（不能藏）。 */
export function LimitationsPanel({ limits }: { limits: LimitationsResponse | null }) {
  const [open, setOpen] = useState(false)
  if (!limits) return null
  const blockers = limits.limitations.filter((l) => l.severity === 'blocker')

  return (
    <section className="border-y border-amber-700/60 bg-amber-950/30 px-3 py-2 sm:px-4">
      <div className="flex flex-wrap items-center gap-2">
        <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
        <span className="text-sm font-semibold text-amber-200">
          已知限制 {limits.limitations.length} 条（常驻显示 · 其中 {blockers.length} 条为阻断级）
        </span>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className="inline-flex items-center gap-1 rounded border border-amber-700/60 px-2 py-0.5 text-xs text-amber-200 hover:bg-amber-900/40"
        >
          {open ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
          {open ? '收起详情' : '展开详情与原文'}
        </button>
      </div>

      <ul className="mt-2 flex flex-wrap gap-1.5">
        {limits.limitations.map((lim) => (
          <li
            key={lim.id}
            title={lim.detail}
            className={`rounded border px-2 py-0.5 text-xs ${chip(lim)}`}
          >
            {lim.title}
          </li>
        ))}
      </ul>

      {open && (
        <div className="mt-3 space-y-3 text-xs">
          <div className="grid gap-2 lg:grid-cols-2">
            {limits.limitations.map((lim) => (
              <div key={lim.id} className={`rounded border p-2 ${chip(lim)}`}>
                <div className="font-semibold">
                  [{lim.severity}] {lim.title}
                </div>
                <p className="mt-1 whitespace-pre-wrap leading-relaxed opacity-90">{lim.detail}</p>
                <div className="mt-1 text-[11px] opacity-70">来源：{lim.source}</div>
              </div>
            ))}
          </div>

          <div className="space-y-2">
            <div className="font-semibold text-amber-200">S4 报告原文（results/s4_summary.json，未改写）</div>
            {limits.statements.map((s) => (
              <div key={s.id} className="rounded border border-slate-700 bg-slate-900/70 p-2">
                <div className="font-semibold text-slate-200">{s.title}</div>
                <p className="mt-1 whitespace-pre-wrap leading-relaxed text-slate-300">{s.text}</p>
              </div>
            ))}
          </div>

          <div className="rounded border border-slate-700 bg-slate-900/70 p-2 text-slate-300">
            <div className="font-semibold text-slate-200">S4 标记</div>
            <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1">
              <span>契约门禁全通过：{String(limits.s4_flags.contract_all_passed)}</span>
              <span>LG2 成本可用：{String(limits.s4_flags.lg2_cost_numbers_usable)}</span>
              <span>LG2 token 列可用：{String(limits.s4_flags.lg2_token_columns_usable)}</span>
              <span>tool_calls 可比：{String(limits.s4_flags.tool_calls_column_comparable)}</span>
              <span>未打分 run：{(limits.s4_flags.unscored_runs ?? []).length} 个</span>
            </div>
          </div>
        </div>
      )}
    </section>
  )
}

/** 视图内的单条限制提示（按 id 过滤）。 */
export function LimitHint({ limits, ids }: { limits: LimitationsResponse | null; ids: string[] }) {
  if (!limits) return null
  const picked = limits.limitations.filter((l) => ids.includes(l.id))
  if (picked.length === 0) return null
  return (
    <div className="space-y-1">
      {picked.map((lim) => (
        <div key={lim.id} className={`rounded border px-2 py-1 text-xs ${chip(lim)}`}>
          <span className="font-semibold">{lim.title}</span>
          <span className="ml-1 opacity-80">— {lim.detail}</span>
        </div>
      ))}
    </div>
  )
}

export function ComparisonsTable() {
  const { data, loading, error } = useAsync(() => api.comparisons(), [])
  if (loading) return <div className="text-xs text-slate-400">加载比较表…</div>
  if (error) return <div className="text-xs text-red-300">比较表加载失败：{error}</div>
  if (!data) return null
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[720px] border-collapse text-xs">
        <thead>
          <tr className="border-b border-slate-700 text-left text-slate-400">
            <th className="py-1 pr-2">比较</th>
            <th className="py-1 pr-2">数据集</th>
            <th className="py-1 pr-2">n</th>
            <th className="py-1 pr-2">a_mean</th>
            <th className="py-1 pr-2">b_mean</th>
            <th className="py-1 pr-2">diff</th>
            <th className="py-1 pr-2">CI95</th>
            <th className="py-1 pr-2">显著</th>
          </tr>
        </thead>
        <tbody>
          {data.rows.map((r, i) => (
            <tr key={i} className="border-b border-slate-800/70">
              <td className="py-1 pr-2 font-medium text-slate-200">{r.comparison}</td>
              <td className="py-1 pr-2 text-slate-400">
                {r.eval_set}
                {r.split && r.split !== 'None' ? `:${r.split}` : ''}
              </td>
              <td className="py-1 pr-2 text-slate-400">{r.n_items}</td>
              <td className="py-1 pr-2">{r.a_mean}</td>
              <td className="py-1 pr-2">{r.b_mean}</td>
              <td className="py-1 pr-2">{r.abs_diff}</td>
              <td className="py-1 pr-2 text-slate-400">{r.ci95_diff}</td>
              <td className="py-1 pr-2">
                <span className={r.significant === 'True' ? 'text-emerald-300' : 'text-slate-500'}>
                  {r.significant === 'True' ? '是' : '否'}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
