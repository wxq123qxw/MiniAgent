import { useEffect, useState } from 'react'
import { api } from '../api'
import { useAsync } from '../useAsync'
import type { CompareResponse, Run } from '../types'

function pickDefaultB(runs: Run[], a: string): string {
  const ra = runs.find((r) => r.run_id === a)
  if (!ra) return runs[1]?.run_id ?? a
  const other = runs.find(
    (r) => r.run_id !== a && r.eval_set === ra.eval_set && r.split === ra.split && r.framework !== ra.framework,
  )
  return other?.run_id ?? runs.find((r) => r.run_id !== a)?.run_id ?? a
}

export function CompareView({ runs, defaultA }: { runs: Run[]; defaultA: string }) {
  const [a, setA] = useState(defaultA)
  const [b, setB] = useState(() => pickDefaultB(runs, defaultA))
  const [idx, setIdx] = useState(0)

  // 审计 P2-8：左侧换 run 后，对比页的 A（以及与 A 撞车的 B）要跟随
  useEffect(() => {
    setA(defaultA)
    setB((prev) => (prev === defaultA ? pickDefaultB(runs, defaultA) : prev))
  }, [defaultA, runs])

  const { data, loading, error } = useAsync<CompareResponse | null>(
    () => (a && b ? api.compare(a, b, idx) : Promise.resolve(null)),
    [a, b, idx],
  )

  const selectCls =
    'w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200 focus:border-sky-500 focus:outline-none'

  return (
    <div className="space-y-2">
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
        <div>
          <label className="mb-1 block text-[11px] text-slate-400">run A</label>
          <select className={selectCls} value={a} onChange={(e) => setA(e.target.value)}>
            {runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_id}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="mb-1 block text-[11px] text-slate-400">run B</label>
          <select className={selectCls} value={b} onChange={(e) => setB(e.target.value)}>
            {runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_id}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="mb-1 block text-[11px] text-slate-400">item idx</label>
          <input
            type="number"
            min={0}
            className={selectCls}
            value={idx}
            onChange={(e) => setIdx(Math.max(0, Number(e.target.value) || 0))}
          />
        </div>
      </div>

      {loading && <div className="text-xs text-slate-400">加载对比…</div>}
      {error && <div className="text-xs text-red-300">对比失败：{error}</div>}
      {data && (
        <>
          <div className="space-y-1">
            {data.notes.map((n, i) => (
              <div
                key={i}
                className="rounded border border-amber-700/60 bg-amber-950/40 px-2 py-1 text-xs text-amber-200"
              >
                {n}
              </div>
            ))}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[560px] border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-700 text-left text-slate-400">
                  <th className="py-1 pr-2">指标</th>
                  <th className="py-1 pr-2">A · {data.a.run.config_id}</th>
                  <th className="py-1 pr-2">B · {data.b.run.config_id}</th>
                  <th className="py-1 pr-2">B − A</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.deltas).map(([k, v]) => (
                  <tr key={k} className="border-b border-slate-800/70">
                    <td className="py-1 pr-2 text-slate-300">{k}</td>
                    <td className="py-1 pr-2">{typeof v.a === 'number' ? v.a : String(v.a ?? '—')}</td>
                    <td className="py-1 pr-2">{typeof v.b === 'number' ? v.b : String(v.b ?? '—')}</td>
                    <td className="py-1 pr-2 text-slate-400">
                      {typeof v.delta === 'number' ? (
                        v.delta.toFixed(4)
                      ) : v.comparable === false ? (
                        <span className="text-amber-300">—（未记录，不做差）</span>
                      ) : (
                        '—'
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid gap-2 lg:grid-cols-2">
            {(['a', 'b'] as const).map((side) => (
              <div key={side} className="rounded border border-slate-800 bg-slate-950/60 p-2">
                <div className="text-xs font-semibold text-slate-200">
                  {side.toUpperCase()} · {data[side].run.run_id} · item #{data.idx}
                </div>
                <pre className="mt-1 max-h-48 overflow-auto text-[11px] leading-relaxed text-slate-300">
                  {JSON.stringify(data[side].item.record, null, 2)}
                </pre>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}
