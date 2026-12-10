import { api } from '../api'
import { useAsync } from '../useAsync'

export function ItemDetail({
  runId,
  idx,
  onClose,
}: {
  runId: string
  idx: number
  onClose: () => void
}) {
  const { data, loading, error } = useAsync(() => api.item(runId, idx), [runId, idx])

  if (loading) return <div className="p-3 text-xs text-slate-400">加载 item #{idx}…</div>
  if (error) return <div className="p-3 text-xs text-red-300">item 加载失败：{error}</div>
  if (!data) return null

  const row = data.row ?? {}
  return (
    <div className="rounded-lg border border-sky-800/60 bg-slate-900/80 p-3">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-100">
          {runId} · item #{idx}
        </h3>
        <button
          type="button"
          onClick={onClose}
          className="rounded border border-slate-700 px-2 py-0.5 text-xs text-slate-300 hover:bg-slate-800"
        >
          关闭
        </button>
      </div>

      <div className="mt-2 grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
        <div className="rounded border border-slate-800 px-2 py-1">
          <div className="text-slate-400">termination</div>
          <div className={row.termination === 'ok' ? 'text-emerald-300' : 'text-red-300'}>{row.termination}</div>
        </div>
        <div className="rounded border border-slate-800 px-2 py-1">
          <div className="text-slate-400">LLM / 工具调用</div>
          <div className="text-slate-100">
            {row.llm_calls} / {row.tool_calls}
          </div>
        </div>
        <div className="rounded border border-slate-800 px-2 py-1">
          <div className="text-slate-400">tokens（p/c/cached）</div>
          <div className={data.token_usable ? 'text-slate-100' : 'text-red-300 line-through'}>
            {data.tokens.prompt} / {data.tokens.completion} / {data.tokens.cached}
          </div>
        </div>
        <div className="rounded border border-slate-800 px-2 py-1">
          <div className="text-slate-400">latency_ms</div>
          <div className="text-slate-100">{data.latency_recorded ? row.latency_ms : '未记录（记 0）'}</div>
        </div>
      </div>

      {!data.token_usable && (
        <div className="mt-2 rounded border border-red-700/70 bg-red-950/60 px-2 py-1 text-xs text-red-200">
          本 run 是 LG2 → token / 成本数字不可用（记账缺陷修复前的旧口径）。
        </div>
      )}

      {data.failures.length > 0 && (
        <div className="mt-2 space-y-1">
          <div className="text-xs font-semibold text-red-300">失败 / 降级事件（items.jsonl 的 failures）</div>
          {data.failures.map((f, i) => (
            <div key={i} className="rounded border border-red-800/60 bg-red-950/40 px-2 py-1 text-xs text-red-200">
              <span className="font-mono text-[11px] text-red-300">[{f.level ?? '—'}]</span> {f.error}
            </div>
          ))}
        </div>
      )}

      {data.score && (
        <div className="mt-2">
          <div className="text-xs font-semibold text-emerald-300">
            item 分（item 级口径，不能与 P1 锚点 0.5668 / 0.6175 比）
          </div>
          <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-300">
            {Object.entries(data.score)
              .filter(([k]) => k !== 'idx')
              .map(([k, v]) => (
                <span key={k}>
                  {k}: <span className="text-slate-100">{typeof v === 'number' ? v.toFixed(4) : String(v)}</span>
                </span>
              ))}
          </div>
        </div>
      )}

      <div className="mt-2">
        <div className="text-xs font-semibold text-amber-300">预测记录（records/{idx}.json；面板不读金标）</div>
        <pre className="mt-1 max-h-64 overflow-auto rounded border border-slate-800 bg-slate-950 p-2 text-[11px] leading-relaxed text-slate-300">
          {JSON.stringify(data.record, null, 2)}
        </pre>
      </div>
    </div>
  )
}
