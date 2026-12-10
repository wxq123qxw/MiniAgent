import { useMemo, useState } from 'react'
import type { Run } from '../types'
import { Search } from 'lucide-react'

function uniq(values: (string | null | undefined)[]): string[] {
  return Array.from(new Set(values.filter((v): v is string => !!v))).sort()
}

export function RunList({
  runs,
  selected,
  onSelect,
}: {
  runs: Run[]
  selected: string
  onSelect: (runId: string) => void
}) {
  const [cfg, setCfg] = useState('')
  const [evalSet, setEvalSet] = useState('')
  const [split, setSplit] = useState('')
  const [group, setGroup] = useState('')
  const [track, setTrack] = useState('')
  const [seed, setSeed] = useState('')
  const [q, setQ] = useState('')

  const configs = useMemo(() => uniq(runs.map((r) => r.config_id)), [runs])
  const evalSets = useMemo(() => uniq(runs.map((r) => r.eval_set)), [runs])
  const splits = useMemo(() => uniq(runs.map((r) => r.split)), [runs])
  const groups = useMemo(() => uniq(runs.map((r) => r.group)), [runs])
  // 方案 §12.1：按轨 / seed 过滤（审计 P2-7）
  const tracks = useMemo(() => uniq(runs.map((r) => r.track)), [runs])
  const seeds = useMemo(
    () => Array.from(new Set(runs.map((r) => (r.seed === null || r.seed === undefined ? '' : String(r.seed))))).filter(Boolean).sort(),
    [runs],
  )

  const filtered = useMemo(
    () =>
      runs.filter((r) => {
        if (cfg && r.config_id !== cfg) return false
        if (evalSet && r.eval_set !== evalSet) return false
        if (split && r.split !== split) return false
        if (group && r.group !== group) return false
        if (track && r.track !== track) return false
        if (seed && String(r.seed ?? '') !== seed) return false
        if (q && !r.run_id.toLowerCase().includes(q.toLowerCase())) return false
        return true
      }),
    [runs, cfg, evalSet, split, group, track, seed, q],
  )

  const selectCls =
    'w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200 focus:border-sky-500 focus:outline-none'

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-sm font-semibold text-slate-200">Run 列表</h2>
        <span className="text-xs text-slate-400">
          {filtered.length} / {runs.length}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-2">
        <select className={selectCls} value={cfg} onChange={(e) => setCfg(e.target.value)} aria-label="配置">
          <option value="">全部配置</option>
          {configs.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <select className={selectCls} value={evalSet} onChange={(e) => setEvalSet(e.target.value)} aria-label="评测集">
          <option value="">全部评测集</option>
          {evalSets.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <select className={selectCls} value={split} onChange={(e) => setSplit(e.target.value)} aria-label="split">
          <option value="">全部 split</option>
          {splits.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <select className={selectCls} value={group} onChange={(e) => setGroup(e.target.value)} aria-label="来源">
          <option value="">全部来源</option>
          {groups.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <select className={selectCls} value={track} onChange={(e) => setTrack(e.target.value)} aria-label="轨">
          <option value="">全部轨</option>
          {tracks.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        <select className={selectCls} value={seed} onChange={(e) => setSeed(e.target.value)} aria-label="seed">
          <option value="">全部 seed</option>
          {seeds.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </div>

      <div className="relative mt-2">
        <Search className="pointer-events-none absolute left-2 top-1.5 h-3.5 w-3.5 text-slate-500" />
        <input
          className="w-full rounded border border-slate-700 bg-slate-900 py-1 pl-7 pr-2 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
          placeholder="搜 run_id"
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
      </div>

      <ul className="mt-2 max-h-[52vh] space-y-1 overflow-y-auto pr-1">
        {filtered.map((r) => {
          const active = r.run_id === selected
          return (
            <li key={r.run_id}>
              <button
                type="button"
                onClick={() => onSelect(r.run_id)}
                className={`w-full rounded border px-2 py-1.5 text-left text-xs transition ${
                  active
                    ? 'border-sky-500 bg-sky-950/60 text-sky-100'
                    : 'border-slate-800 bg-slate-900/40 text-slate-300 hover:border-slate-600'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium">
                    {r.config_id}
                    {r.variant ? `(${r.variant})` : ''}
                    <span className="ml-1 text-slate-500">· {r.framework}</span>
                  </span>
                  <span className="shrink-0 text-[11px] text-slate-400">
                    {r.score !== null && r.score !== undefined ? r.score.toFixed(4) : '无分数'}
                  </span>
                </div>
                <div className="mt-0.5 truncate text-[11px] text-slate-500">{r.run_id}</div>
                <div className="mt-1 flex flex-wrap gap-1">
                  <span className="rounded bg-slate-800 px-1 text-[10px] text-slate-400">
                    {r.eval_set}
                    {r.split ? `:${r.split}` : ''}
                  </span>
                  {r.manifest?.role === 'drift' && (
                    <span className="rounded bg-purple-950/70 px-1 text-[10px] text-purple-300">drift</span>
                  )}
                  {r.group === 's4_extra' && (
                    <span className="rounded bg-indigo-950/70 px-1 text-[10px] text-indigo-300">off-manifest</span>
                  )}
                  {!r.token_usable && (
                    <span className="rounded bg-red-950/70 px-1 text-[10px] text-red-300">token 不可用</span>
                  )}
                  {!r.has_spans && (
                    <span className="rounded bg-slate-800 px-1 text-[10px] text-slate-400">无 span</span>
                  )}
                  {!r.has_metrics && (
                    <span className="rounded bg-amber-950/60 px-1 text-[10px] text-amber-300">未打分</span>
                  )}
                </div>
              </button>
            </li>
          )
        })}
        {filtered.length === 0 && <li className="px-2 py-4 text-center text-xs text-slate-500">无匹配 run</li>}
      </ul>
    </div>
  )
}
