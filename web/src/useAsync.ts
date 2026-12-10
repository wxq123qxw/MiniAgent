import { useEffect, useState } from 'react'

export interface AsyncState<T> {
  data: T | null
  loading: boolean
  error: string
}

/**
 * 极简异步数据钩子。
 * - 用 cancelled 标记避免 StrictMode 双调用与「组件卸载后 setState」；
 * - 不使用 useSyncExternalStore / module-level 可变状态（用户习惯平台项目踩过的坑）。
 */
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]): AsyncState<T> {
  const [state, setState] = useState<AsyncState<T>>({ data: null, loading: true, error: '' })

  useEffect(() => {
    let cancelled = false
    setState({ data: null, loading: true, error: '' })
    fn()
      .then((data) => {
        if (!cancelled) setState({ data, loading: false, error: '' })
      })
      .catch((err: unknown) => {
        if (!cancelled) setState({ data: null, loading: false, error: String((err as Error)?.message ?? err) })
      })
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  return state
}
