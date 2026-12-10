import { api } from '../api'
import { useAsync } from '../useAsync'
import type { GanttBar, LimitationsResponse } from '../types'
import { LimitHint } from './LimitationsPanel'

function ms(v: number): string {
  if (v >= 1000) return `${(v / 1000).toFixed(1)} s`
  return `${Math.round(v)} ms`
}

function barClass(b: GanttBar): string {
  if (!b.recorded) return 'bg-slate-700/60'
  if (b.status === 'error') return 'bg-red-500/80'
  if (b.degraded) return 'bg-amber-500/80'
  return 'bg-sky-500/80'
}

export function GanttView({
  runId,
  limits,
  onSelectItem,
}: {
  runId: string
  limits: LimitationsResponse | null
  onSelectItem: (idx: number) => void
}) {
  const { data, loading, error } = useAsync(() => api.gantt(runId), [runId])

  if (loading) return <div className="p-3 text-xs text-slate-400">加载甘特…</div>
  if (error) return <div className="p-3 text-xs text-red-300">甘特加载失败：{error}</div>
  if (!data) return null

  const bars = data.bars
  const maxEnd = Math.max(1, ...bars.map((b) => b.start_ms + b.duration_ms))
  const s = data.summary

  return (
    <div className="space-y-2">
      <div className="rounded border border-amber-700/60 bg-amber-950/40 px-2 py-1 text-xs text-amber-200">
        <span className="font-semibold">
          模式：{data.mode === 'spans' ? '真实 span 时间轴' : 'item 级（无 span）'} · 轴：
          {data.axis === 'wall_clock' ? '墙钟相对偏移' : '按 idx 顺序首尾相接的合成轴'}
        </span>{' '}
        —— {data.note}
      </div>
      <LimitHint limits={limits} ids={['no_spans_on_disk', 'langgraph_latency_not_recorded']} />

      <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
        <div className="rounded border border-slate-800 px-2 py-1">
          <div className="text-slate-400">条数</div>
          <div className="text-slate-100">{s.n_bars ?? bars.length}</div>
        </div>
        <div className="rounded border border-slate-800 px-2 py-1">
          <div className="text-slate-400">item 耗时之和</div>
          <div className="text-slate-100">
            {s.latency_recorded === false ? '—（未记录）' : ms(Number(s.sum_latency_ms ?? 0))}
          </div>
        </div>
        <div className="rounded border border-slate-800 px-2 py-1">
          <div className="text-slate-400">run 墙钟（summary）</div>
          <div className="text-slate-100">{s.wall_seconds ?? '—'} s</div>
        </div>
        <div className="rounded border border-slate-800 px-2 py-1">
          <div className="text-slate-400">隐含并发（之和/墙钟）</div>
          {/* 审计 P2-2：延迟未记录时后端返回 null，这里显示 —，不能显示成 0.0 */}
          <div className="text-slate-100">{s.implied_concurrency ?? '—'}</div>
        </div>
      </div>

      {Number(s.n_unrecorded ?? 0) > 0 && (
        <div className="rounded border border-red-700/60 bg-red-950/40 px-2 py-1 text-xs text-red-200">
          有 {s.n_unrecorded} 条 latency_ms = 0（未测量）→ 灰色条，不参与耗时比较。
        </div>
      )}

      <div className="overflow-x-auto">
        <div className="min-w-[640px] rounded border border-slate-800 bg-slate-950/60 p-2">
          <div className="mb-1 flex items-center justify-between text-[11px] text-slate-500">
            <span>0</span>
            <span>合成轴全长 {ms(maxEnd)}</span>
          </div>
          <div className="max-h-[55vh] space-y-0.5 overflow-y-auto pr-1">
            {bars.map((b) => {
              const left = (b.start_ms / maxEnd) * 100
              const width = Math.max((b.duration_ms / maxEnd) * 100, b.recorded ? 0.4 : 0)
              return (
                <div key={b.id} className="flex items-center gap-2">
                  {typeof b.idx === 'number' ? (
                    <button
                      type="button"
                      onClick={() => onSelectItem(b.idx!)}
                      className="w-24 shrink-0 truncate text-left text-[11px] text-sky-300 underline decoration-dotted hover:text-sky-200"
                      title={b.label}
                    >
                      {b.label}
                    </button>
                  ) : (
                    <span className="w-24 shrink-0 truncate text-[11px] text-slate-300" title={b.label}>
                      {b.label}
                    </span>
                  )}
                  <div className="relative h-4 flex-1 rounded bg-slate-900">
                    {b.recorded ? (
                      <div
                        className={`absolute top-0.5 h-3 rounded ${barClass(b)}`}
                        style={{ left: `${left}%`, width: `${width}%` }}
                        title={`${b.label} · 起 ${ms(b.start_ms)} · 耗时 ${ms(b.duration_ms)}${
                          b.termination ? ` · ${b.termination}` : ''
                        }`}
                      />
                    ) : (
                      <div className="absolute inset-0 flex items-center justify-center text-[10px] text-slate-500">
                        未记录（latency_ms = 0）
                      </div>
                    )}
                  </div>
                  <span className="w-20 shrink-0 text-right text-[11px] text-slate-400">
                    {b.recorded ? ms(b.duration_ms) : '—'}
                  </span>
                </div>
              )
            })}
          </div>
        </div>
      </div>
    </div>
  )
}
