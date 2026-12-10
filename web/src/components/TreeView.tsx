import { useEffect, useState } from 'react'
import { api } from '../api'
import { useAsync } from '../useAsync'
import type { LimitationsResponse, TreeNode } from '../types'
import { LimitHint } from './LimitationsPanel'

const KIND_CLASS: Record<string, string> = {
  run: 'text-sky-300',
  item: 'text-slate-100',
  agent: 'text-sky-300',
  node: 'text-indigo-300',
  llm: 'text-violet-300',
  tool: 'text-teal-300',
  failure: 'text-red-300',
  prediction: 'text-amber-300',
  score: 'text-emerald-300',
  memory: 'text-pink-300',
  validator: 'text-orange-300',
}

function n(v: unknown): number {
  return typeof v === 'number' ? v : Number(v ?? 0) || 0
}

function metricText(node: TreeNode): string {
  const m = node.metrics ?? {}
  const tk = (m.tokens ?? {}) as Record<string, number>
  switch (node.kind) {
    case 'run':
      return `items ${m.n_items ?? '—'} · LLM ${m.llm_calls_total ?? '—'} · 工具 ${m.tool_calls_total ?? '—'} · prompt ${m.prompt_tokens ?? '—'} / completion ${m.completion_tokens ?? '—'}`
    case 'item': {
      const parts = [
        `termination=${m.termination ?? '—'}`,
        // 审计 P2-3：LG run 的 latency_ms 记 0（未测量），不能显示成「0 ms」
        m.latency_recorded === false ? '延迟未记录（latency_ms=0）' : `latency ${n(m.latency_ms)} ms`,
        `LLM ${n(m.llm_calls)} · 工具 ${n(m.tool_calls)}`,
        `tokens ${n(tk.total)}`,
      ]
      if (m.poem_item !== undefined) parts.push(`poem_item ${Number(m.poem_item).toFixed(4)}`)
      if (m.flag_item !== undefined) parts.push(`flag_item ${Number(m.flag_item).toFixed(4)}`)
      return parts.join(' · ')
    }
    case 'llm':
      return `prompt ${n(tk.prompt)} / completion ${n(tk.completion)} / cached ${n(tk.cached)} · finish=${m.finish_reason || '—'} · retries ${n(m.retries)} · truncated ${n(m.truncated_calls)}`
    case 'tool':
      return `tool_calls ${n(m.tool_calls)}`
    case 'failure':
      return `level=${m.level ?? '—'}`
    case 'prediction':
      if (!m.available) return '（无记录）'
      return `字段 ${(m.fields ?? []).join(', ')}${m.n_words !== undefined ? ` · words ${m.n_words}` : ''}${
        m.n_sents !== undefined ? ` · sents ${m.n_sents}` : ''
      }${m.choose_id !== undefined ? ` · choose_id ${m.choose_id}` : ''}${m.flag !== undefined ? ` · flag ${m.flag}` : ''}`
    case 'score':
      return Object.entries(m)
        .filter(([k]) => !k.endsWith('_scores') && !k.endsWith('_problems'))
        .map(([k, v]) => `${k} ${typeof v === 'number' ? v.toFixed(4) : String(v)}`)
        .join(' · ')
    default:
      return m.latency_ms !== undefined ? `${n(m.latency_ms)} ms` : ''
  }
}

function NodeRow({
  node,
  depth,
  expanded,
  toggle,
  onSelectItem,
}: {
  node: TreeNode
  depth: number
  expanded: Set<string>
  toggle: (id: string) => void
  onSelectItem: (idx: number) => void
}) {
  const open = expanded.has(node.id)
  const hasKids = node.children.length > 0
  const idx = node.metrics?.idx
  const statusCls =
    node.status === 'error' ? 'text-red-300' : node.status === 'warn' ? 'text-amber-300' : 'text-slate-400'

  return (
    <div>
      <div
        className="flex items-start gap-1 rounded px-1 py-0.5 hover:bg-slate-900/70"
        style={{ paddingLeft: depth * 14 + 4 }}
      >
        {hasKids ? (
          <button
            type="button"
            onClick={() => toggle(node.id)}
            className="w-4 shrink-0 text-slate-400 hover:text-slate-200"
            aria-label={open ? '折叠' : '展开'}
          >
            {open ? '▾' : '▸'}
          </button>
        ) : (
          <span className="w-4 shrink-0" />
        )}
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-baseline gap-x-2">
            {node.kind === 'item' && typeof idx === 'number' ? (
              <button
                type="button"
                onClick={() => onSelectItem(idx)}
                className="text-left font-medium text-sky-300 underline decoration-dotted hover:text-sky-200"
              >
                {node.label}
              </button>
            ) : (
              <span className={`font-medium ${KIND_CLASS[node.kind] ?? 'text-slate-200'}`}>{node.label}</span>
            )}
            <span className={`text-[11px] ${statusCls}`}>{metricText(node)}</span>
          </div>
        </div>
      </div>
      {open &&
        node.children.map((child) => (
          <NodeRow
            key={child.id}
            node={child}
            depth={depth + 1}
            expanded={expanded}
            toggle={toggle}
            onSelectItem={onSelectItem}
          />
        ))}
    </div>
  )
}

function collectIds(node: TreeNode, out: string[]) {
  out.push(node.id)
  for (const c of node.children) collectIds(c, out)
}

export function TreeView({
  runId,
  limits,
  onSelectItem,
}: {
  runId: string
  limits: LimitationsResponse | null
  onSelectItem: (idx: number) => void
}) {
  const { data, loading, error } = useAsync(() => api.tree(runId), [runId])
  const [expanded, setExpanded] = useState<Set<string>>(new Set())

  // 切换 run / 数据源时默认展开：run 根 + 前 3 个 item 的子树
  useEffect(() => {
    if (!data) return
    const ids = new Set<string>([data.root.id])
    for (const item of data.root.children.slice(0, 3)) {
      const buf: string[] = []
      collectIds(item, buf)
      buf.forEach((id) => ids.add(id))
    }
    setExpanded(ids)
  }, [data])

  const toggle = (id: string) => {
    setExpanded((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const expandAll = () => {
    if (!data) return
    const buf: string[] = []
    collectIds(data.root, buf)
    setExpanded(new Set(buf))
  }

  if (loading) return <div className="p-3 text-xs text-slate-400">加载执行树…</div>
  if (error) return <div className="p-3 text-xs text-red-300">执行树加载失败：{error}</div>
  if (!data) return null

  return (
    <div className="space-y-2">
      <div className="rounded border border-amber-700/60 bg-amber-950/40 px-2 py-1 text-xs text-amber-200">
        <span className="font-semibold">数据来源：{data.source}</span>
        {data.spans_available ? ` · ${data.n_spans} 个 span` : ' · 无 spans.jsonl'} —— {data.note}
      </div>
      <LimitHint
        limits={limits}
        ids={['no_spans_on_disk', 'role_breakdown_unavailable', 'langgraph_latency_not_recorded']}
      />

      <div className="flex flex-wrap items-center gap-2 text-xs">
        <button
          type="button"
          onClick={expandAll}
          className="rounded border border-slate-700 px-2 py-0.5 text-slate-300 hover:bg-slate-800"
        >
          全部展开
        </button>
        <button
          type="button"
          onClick={() => setExpanded(new Set([data.root.id]))}
          className="rounded border border-slate-700 px-2 py-0.5 text-slate-300 hover:bg-slate-800"
        >
          全部折叠
        </button>
        <span className="text-slate-500">
          共 {data.root.children.length} 个 item 节点；点 item 编号看预测记录与 item 分。
        </span>
      </div>

      <div className="max-h-[60vh] overflow-auto rounded border border-slate-800 bg-slate-950/60 p-2 text-xs">
        <NodeRow
          node={data.root}
          depth={0}
          expanded={expanded}
          toggle={toggle}
          onSelectItem={onSelectItem}
        />
      </div>
    </div>
  )
}
