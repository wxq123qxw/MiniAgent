// 审计 P1-1：headless 实跑证据。
// 启动后端 → 打开页面 → 在 1440×900 与 375×812 两个视口截图（run 列表首屏 + 执行树 / 甘特 / 成本瀑布）
// → 捕获 console error/warning 与 pageerror → 写 web/screenshots/console.json。
//
// 用法（单行）：
//   node E:\B\P2_MiniAgent\web\shots.mjs
//
// 浏览器：用 playwright-core + 本机已装的 Edge/Chrome（不下载浏览器二进制）。
// 退出码：0 = 两个视口都跑完且没有 error / pageerror；非 0 = 有错误或浏览器不可用。
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(HERE, '..')
const OUT = path.join(HERE, 'screenshots')
const PORT = Number(process.env.P2_PANEL_PORT || 8765)
const BASE = `http://127.0.0.1:${PORT}`
const PY = process.env.P2_PANEL_PYTHON || path.join(ROOT, '.venv', 'Scripts', 'python.exe')

const VIEWPORTS = [
  { name: '1440', width: 1440, height: 900 },
  { name: '375', width: 375, height: 812 },
]
const VIEWS = [
  { key: 'tree', tab: '执行树' },
  { key: 'gantt', tab: '甘特' },
  { key: 'cost', tab: '成本瀑布' },
]

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

async function waitHealth(timeoutMs = 60000) {
  const deadline = Date.now() + timeoutMs
  let lastErr = ''
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${BASE}/api/health`)
      if (res.ok) return await res.json()
      lastErr = `HTTP ${res.status}`
    } catch (e) {
      lastErr = String(e?.message ?? e)
    }
    await sleep(500)
  }
  throw new Error(`后端未就绪：${lastErr}`)
}

async function launchBrowser() {
  const attempts = [{ channel: 'msedge' }, { channel: 'chrome' }]
  if (process.env.P2_PANEL_BROWSER) attempts.unshift({ executablePath: process.env.P2_PANEL_BROWSER })
  const errors = []
  for (const opt of attempts) {
    try {
      const browser = await chromium.launch({ headless: true, ...opt })
      return { browser, used: opt.channel ? `channel:${opt.channel}` : `executablePath:${opt.executablePath}` }
    } catch (e) {
      errors.push(`${JSON.stringify(opt)} → ${String(e?.message ?? e).split('\n')[0]}`)
    }
  }
  try {
    const browser = await chromium.launch({ headless: true })
    return { browser, used: 'playwright-bundled' }
  } catch (e) {
    errors.push(`bundled → ${String(e?.message ?? e).split('\n')[0]}`)
  }
  throw new Error(`没有可用的 headless 浏览器：\n${errors.join('\n')}`)
}

async function main() {
  fs.mkdirSync(OUT, { recursive: true })
  const report = {
    generated_at: new Date().toISOString(),
    base_url: BASE,
    browser: null,
    backend: null,
    viewports: [],
    total_errors: 0,
    total_warnings: 0,
    status: 'unknown',
  }

  const backend = spawn(
    PY,
    ['-m', 'uvicorn', 'trace_app:app', '--app-dir', path.join(HERE, 'backend'), '--host', '127.0.0.1', '--port', String(PORT)],
    { stdio: ['ignore', 'pipe', 'pipe'] },
  )
  let backendLog = ''
  backend.stdout.on('data', (d) => (backendLog += d.toString()))
  backend.stderr.on('data', (d) => (backendLog += d.toString()))

  let browser = null
  try {
    report.backend = await waitHealth()
    const launched = await launchBrowser()
    browser = launched.browser
    report.browser = launched.used

    for (const vp of VIEWPORTS) {
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height }, deviceScaleFactor: 1 })
      const page = await context.newPage()
      const messages = []
      page.on('console', (m) => {
        if (m.type() === 'error' || m.type() === 'warning') {
          messages.push({ type: m.type(), text: m.text().slice(0, 500) })
        }
      })
      page.on('pageerror', (e) => messages.push({ type: 'pageerror', text: String(e).slice(0, 500) }))

      const shots = []
      await page.goto(BASE + '/', { waitUntil: 'networkidle' })
      await page.waitForSelector('aside ul li button', { timeout: 30000 })
      const first = path.join(OUT, `runlist-${vp.name}.png`)
      await page.screenshot({ path: first })
      shots.push(path.basename(first))

      for (const view of VIEWS) {
        await page.getByRole('button', { name: view.tab, exact: true }).click()
        await page.waitForTimeout(500)
        await page.locator('main section').scrollIntoViewIfNeeded()
        const file = path.join(OUT, `${view.key}-${vp.name}.png`)
        await page.screenshot({ path: file })
        shots.push(path.basename(file))
      }

      const errors = messages.filter((m) => m.type === 'error' || m.type === 'pageerror')
      const warnings = messages.filter((m) => m.type === 'warning')
      report.viewports.push({
        name: vp.name,
        width: vp.width,
        height: vp.height,
        screenshots: shots,
        console: {
          errors: errors.length,
          warnings: warnings.length,
          pageerrors: messages.filter((m) => m.type === 'pageerror').length,
          messages,
        },
      })
      report.total_errors += errors.length
      report.total_warnings += warnings.length
      await context.close()
    }
    report.status = report.total_errors === 0 ? 'ok' : 'has_errors'
  } catch (e) {
    report.status = 'failed'
    report.error = String(e?.message ?? e)
    if (backendLog) report.backend_log_tail = backendLog.slice(-2000)
  } finally {
    if (browser) await browser.close().catch(() => {})
    backend.kill()
  }

  fs.writeFileSync(path.join(OUT, 'console.json'), JSON.stringify(report, null, 2) + '\n', 'utf-8')
  console.log(JSON.stringify({ status: report.status, browser: report.browser, total_errors: report.total_errors, total_warnings: report.total_warnings, shots: report.viewports.map((v) => v.screenshots) }, null, 2))
  process.exit(report.status === 'ok' ? 0 : 1)
}

main()
