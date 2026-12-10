import { useEffect, useState } from 'react'
import { api } from './api'
import type { LimitationsResponse, Run, RunDetail } from './types'
import { ComparisonsTable, LimitationsPanel } from './components/LimitationsPanel'
import { RunList } from './components/RunList'
import { SummaryCard } from './components/SummaryCard'
import { TreeView } from './components/TreeView'
import { GanttView } from './components/GanttView'
import { CostView } from './components/CostView'
import { ItemTable } from './components/ItemTable'
import { CompareView } from './components/CompareView'
import { ItemDetail } from './components/ItemDetail'

type Tab = 'tree' | 'gantt' | 'cost' | 'items' | 'compare' | 'results'

const TABS: { key: Tab; label: string }[] = [
  { key: 'tree', label: '执行树' },
  { key: 'gantt', label: '甘特' },
  { key: 'cost', label: '成本瀑布' },
  { key: 'items', label: 'Item 表' },
  { key: 'compare', label: '双 run 对比' },
  { key: 'results', label: 'S4 比较结论' },
]

const PREFERRED = 'A2_A_eval_task1_testlike_locked_s20261101'

export default function App() {
  const [runs, setRuns] = useState<Run[]>([])
  const [limits, setLimits] = useState<LimitationsResponse | null>(null)
  const [health, setHealth] = useState<{ n_runs: number; n_with_spans?: number } | null>(null)
  const [selected, setSelected] = useState('')
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [tab, setTab] = useState<Tab>('tree')
  const [itemIdx, setItemIdx] = useState<number | null>(null)
  const [bootError, setBootError] = useState('')
  const [bootLoading, setBootLoading] = useState(true)

  useEffect(() => {
    let cancelled = false
    Promise.all([api.runs(), api.limitations(), api.health()])
      .then(([r, l, h]) => {
        if (cancelled) return
        setRuns(r.runs)
        setLimits(l)
        setHealth({ n_runs: r.n_runs, n_with_spans: r.n_with_spans })
        const preferred = r.runs.find((x) => x.run_id === PREFERRED)
        const fallback = r.runs.find((x) => x.has_metrics) ?? r.runs[0]
        setSelected((prev) => prev || (preferred ?? fallback)?.run_id || '')
        void h
      })
      .catch((err: unknown) => {
        if (!cancelled) setBootError(String((err as Error)?.message ?? err))
      })
      .finally(() => {
        if (!cancelled) setBootLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!selected) return
    let cancelled = false
    setDetail(null)
    setItemIdx(null)
    api
      .summary(selected)
      .then((d) => {
        if (!cancelled) setDetail(d)
      })
      .catch((err: unknown) => {
        if (!cancelled) setBootError(String((err as Error)?.message ?? err))
      })
    return () => {
      cancelled = true
    }
  }, [selected])

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="flex flex-wrap items-center gap-2 border-b border-slate-800 px-3 py-2 sm:px-4">
        <h1 className="text-sm font-semibold sm:text-base">P2 MiniAgent · Trace 面板</h1>
        <span className="rounded border border-emerald-700/60 bg-emerald-950/50 px-2 py-0.5 text-[11px] text-emerald-200">
          只读 · 不重跑推理 · 不读金标 · 无 GPU / 外网依赖
        </span>
        {health && (
          <span className="text-[11px] text-slate-400">
            {health.n_runs} 个 run · 其中 {health.n_with_spans ?? 0} 个带 spans.jsonl
          </span>
        )}
      </header>

      <LimitationsPanel limits={limits} />

      {bootError && (
        <div className="m-3 rounded border border-red-700 bg-red-950/60 p-3 text-xs text-red-200">
          加载失败：{bootError}（确认后端已启动：uvicorn trace_app:app --app-dir web/backend --port 8765）
        </div>
      )}

      <div className="flex flex-col gap-3 p-3 sm:p-4 lg:flex-row">
        <aside className="w-full shrink-0 lg:w-80">
          {bootLoading ? (
            <div className="rounded-lg border border-slate-800 p-3 text-xs text-slate-400">加载 run 列表…</div>
          ) : (
            <RunList
              runs={runs}
              selected={selected}
              onSelect={(id) => {
                setSelected(id)
                setItemIdx(null)
              }}
            />
          )}
        </aside>

        <main className="min-w-0 flex-1 space-y-3">
          {detail && <SummaryCard detail={detail} limits={limits} />}

          <nav className="flex flex-wrap gap-1">
            {TABS.map((t) => (
              <button
                key={t.key}
                type="button"
                onClick={() => setTab(t.key)}
                className={`rounded border px-2.5 py-1 text-xs transition ${
                  tab === t.key
                    ? 'border-sky-500 bg-sky-950/60 text-sky-100'
                    : 'border-slate-800 bg-slate-900/40 text-slate-300 hover:border-slate-600'
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>

          {itemIdx !== null && selected && (
            <ItemDetail runId={selected} idx={itemIdx} onClose={() => setItemIdx(null)} />
          )}

          <section className="rounded-lg border border-slate-800 bg-slate-900/40 p-3">
            {!selected && <div className="text-xs text-slate-400">从左侧选择一个 run。</div>}
            {selected && tab === 'tree' && (
              <TreeView runId={selected} limits={limits} onSelectItem={(i) => setItemIdx(i)} />
            )}
            {selected && tab === 'gantt' && (
              <GanttView runId={selected} limits={limits} onSelectItem={(i) => setItemIdx(i)} />
            )}
            {selected && tab === 'cost' && <CostView runId={selected} limits={limits} />}
            {selected && tab === 'items' && (
              <ItemTable runId={selected} limits={limits} onSelectItem={(i) => setItemIdx(i)} />
            )}
            {selected && tab === 'compare' && <CompareView runs={runs} defaultA={selected} />}
            {tab === 'results' && (
              <div className="space-y-2">
                <div className="rounded border border-amber-700/60 bg-amber-950/40 px-2 py-1 text-xs text-amber-200">
                  S4 的 17 项比较（results/s4_comparisons.csv）。主结论只取 locked / 官方 125；dev / p1dev 不是主结论；
                  A2 vs LG2 的分数比较仅作参考。
                </div>
                <ComparisonsTable />
              </div>
            )}
          </section>
        </main>
      </div>
    </div>
  )
}
