import { test, expect, login } from './fixtures'
import setup from '../server'
import type { Page } from '@playwright/test'

// A private household cannot be downgraded to the legacy mode by an
// earlier tab. Exercise it in an isolated instance, including restarts of pages.
test.use({
  baseURL: async ({}, use) => {
    const original = process.env.NEXA_E2E_ORIGIN
    const stop = await setup()
    try {
      await use(process.env.NEXA_E2E_ORIGIN)
    } finally {
      await stop()
      if (original) process.env.NEXA_E2E_ORIGIN = original
      else delete process.env.NEXA_E2E_ORIGIN
    }
  },
})

test('Separa consentimiento, lectura anónima, borrado y nueva confirmación', async ({ page, context }) => {
  test.setTimeout(30_000)
  await login(page, 'OPERATOR')
  const group = page.getByRole('group', { name: 'Revisión local de pedidos' })
  await page.getByRole('button', { name: 'Acceso y sistema' }).click()
  const enable = group.getByRole('button', { name: 'Activar pedidos y conversaciones' })
  page.once('dialog', d => d.dismiss())
  await enable.click()
  await expect(group).toContainText('Revisión en pausa')
  page.once('dialog', async d => {
    expect(d.message()).toContain('incluso los descartados')
    expect(d.message()).toContain('Voz 1')
    expect(d.message()).toContain('24 horas')
    await d.accept()
  })
  await enable.click()
  await expect(group).toContainText('Pedidos y conversaciones')
  await expect(group).toContainText('Intentos guardados')
  await page.getByRole('button', { name: 'Casa', exact: true }).click()
  const reader = await context.newPage()
  let reads = 0
  reader.on('request', request => {
    if (request.url().endsWith('/api/voices/captures/query') && request.postDataJSON()?.view === 'private_review') reads++
  })
  await reader.goto('/obs')
  await reader.getByRole('button', { name: 'Voces', exact: true }).click()
  await reader.getByRole('button', { name: 'Analizar conversaciones' }).click()
  const room = reader.getByLabel('Sala para analizar')
  await room.selectOption('test-room')
  const open = reader.getByRole('button', { name: 'Leer transcripciones privadas' })
  const transcript = reader.getByRole('region', { name: 'Transcripciones privadas' })
  expect(reads).toBe(0)
  await open.click()
  await expect(transcript).toContainText('Primera frase de prueba')
  await expect(transcript).toContainText('Voz 1')
  await expect(transcript).toContainText('Voz 2')
  await expect(transcript).toContainText('Descartado')
  await expect(transcript).toContainText('Nexa, poné las luces amarillas')
  expect(reads).toBe(1)
  await reader.getByRole('button', { name: 'Limpiar vista' }).click()
  await expect(transcript).toHaveCount(0)
  await room.selectOption('test-room')
  await open.click()
  await expect(transcript).toBeVisible()
  await group.getByRole('button', { name: 'Pausar y borrar audios' }).click()
  await expect(group).toContainText('Modo visitas')
  await expect(transcript).toHaveCount(0)
  await expect(reader.getByText('Primera frase de prueba')).toHaveCount(0)
  await room.selectOption('test-room')
  await open.click()
  await expect(reader.getByRole('alert')).toContainText('No hay una revisión privada activa')
  expect(reads).toBe(2)
  await page.reload()
  await page.getByRole('button', { name: 'Acceso y sistema' }).click()
  await expect(group).toContainText('Modo visitas')
  await expect(group.getByRole('button', { name: 'Activar revisión', exact: true })).toHaveCount(0)
  await expect(enable).toBeVisible()
})

const review = '/api/admin/command-review'
const captures = '/api/voices/captures/query'

async function startPrivate(page: Page) {
  await login(page, 'OPERATOR')
  await page.getByRole('button', { name: 'Acceso y sistema' }).click()
  page.once('dialog', d => d.accept())
  await page.getByRole('button', { name: 'Activar pedidos y conversaciones' }).click()
  await expect(page.getByRole('group', { name: 'Revisión local de pedidos' })).toContainText('Pedidos y conversaciones')
}

async function openRoom(page: Page) {
  await page.getByRole('button', { name: 'Voces', exact: true }).click()
  await page.getByRole('button', { name: 'Analizar conversaciones' }).click()
  const room = page.getByLabel('Sala para analizar')
  await room.selectOption('test-room')
  const read = page.getByRole('button', { name: 'Leer transcripciones privadas' })
  const display = page.getByRole('region', { name: 'Transcripciones privadas' })
  return { room, read, display }
}

test('Otro dispositivo retira el texto al pausar y un cliente viejo no lo vuelve a activar', async ({ page, browser, baseURL }) => {
  test.setTimeout(40_000)
  await startPrivate(page)
  const other = await browser.newContext({ baseURL })
  try {
    const reader = await other.newPage()
    await login(reader, 'OPERATOR', '/obs')
    const { read, display } = await openRoom(reader)
    const response = reader.waitForResponse(r => r.url().endsWith(captures) && r.request().postDataJSON()?.view === 'private_review')
    await read.click()
    await expect(display).toContainText('Primera frase de prueba')
    const responseRead = await response
    expect(responseRead.headers()['cache-control']).toContain('no-store')
    const oldRevision = responseRead.request().postDataJSON().revision as string
    await page.getByRole('button', { name: 'Casa', exact: true }).click()
    const checked = reader.waitForResponse(async r => r.url().endsWith(review) && (await r.json()).enabled === false)
    await page.getByRole('button', { name: 'Pausar y borrar audios' }).click()
    await checked
    await expect(display).toHaveCount(0, { timeout: 7_000 })
    await expect(reader.getByText('Primera frase de prueba')).toHaveCount(0)
    const responses = await reader.evaluate(async ({ path, old }) => {
      const post = async (body: unknown) => (await fetch(path, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
      })).status
      const current = await (await fetch(path)).json()
      return [
        await post({ enabled: true, consent_confirmed: true, expected_revision: old }),
        await post({ enabled: true, consent_confirmed: true, expected_revision: current.revision }),
        await post({ enabled: false, conversation_consent_confirmed: true }),
        (await (await fetch(path)).json()).enabled,
      ]
    }, { path: review, old: oldRevision })
    expect(responses).toEqual([409, 409, 422, false])
  } finally {
    await other.close()
  }
})

test('Descarta respuestas en vuelo al dejar la sala y limpia al ocultar o perder sesión', async ({ page }) => {
  test.setTimeout(35_000)
  await startPrivate(page)
  await page.goto('/obs')
  const { room, read, display } = await openRoom(page)
  let send: (() => void) | undefined
  const proceed = new Promise<void>(resolve => { send = resolve })
  let pending = false
  await page.route('**' + captures, async route => {
    const response = await route.fetch()
    pending = true
    await proceed
    await route.fulfill({ response }).catch(() => {})
  }, { times: 1 })
  await read.click()
  try {
    await expect.poll(() => pending).toBe(true)
    await room.selectOption('')
  } finally { send?.() }
  await room.selectOption('test-room')
  await expect(read).toBeEnabled()
  await expect(display).toHaveCount(0)
  await read.click()
  await expect(display).toContainText('Primera frase de prueba')
  await page.evaluate(() => {
    Object.defineProperty(document, 'hidden', { value: true, configurable: true })
    document.dispatchEvent(new Event('visibilitychange'))
  })
  await expect(display).toHaveCount(0)
  await expect(room).toHaveValue('')
  await page.evaluate(() => {
    Reflect.deleteProperty(document, 'hidden')
    document.dispatchEvent(new Event('visibilitychange'))
  })
  await page.getByRole('button', { name: 'Buscar salas', exact: true }).click()
  await room.selectOption('test-room')
  await read.click()
  await expect(display).toContainText('Primera frase de prueba')
  await page.evaluate(async () => { await fetch('/api/admin/auth/logout', { method: 'POST' }) })
  await expect(display).toHaveCount(0, { timeout: 8_000 })
  await expect(page.getByText('Primera frase de prueba')).toHaveCount(0)
})

test('Compara máximos por ajuste y canal sin otra lectura ni desbordes', async ({ page }) => {
  test.setTimeout(30_000)
  await startPrivate(page)
  await page.goto('/obs')
  const { read, display } = await openRoom(page)
  let reads = 0
  await page.route('**' + captures, async route => {
    if (route.request().postDataJSON()?.view !== 'private_review') return route.continue()
    reads++
    const response = await route.fetch()
    const json = await response.json()
    const row = json.snapshot.rows[0]
    const replay = { primary_peak: Math.fround(0.4), probe_peak: Math.fround(0.9), primary_ms: 80, probe_ms: 2800 }
    const done = { status: 'done', text: row.text, guess: row.evaluation.first, replay }
    row.duration_ms = 2000
    row.evaluation.origin = 'ambiguous'
    row.channels = { live_channel: 1, frames: 25, voice_frames: 12, background_frames: 8,
      power_ratio_db: [23.8, -2.2], clipped_samples: [2, 1], zero_frames: [0, 1] }
    row.signal_trials = {
      neutral: done,
      other_neutral: { status: 'unavailable', failure: 'empty', text: null, guess: null,
        replay: { ...replay, probe_peak: 0.89999, probe_ms: 320 } },
      peak: { ...done, replay: { ...replay, primary_ms: 480 } },
      hp100: { ...done, replay: { ...replay, primary_peak: 0, probe_ms: 640 } },
    }
    await route.fulfill({ response, json })
  })
  await read.click()
  const summary = display.locator('summary').filter({ hasText: 'Comparar ajustes de señal' })
  const measurements = display.locator('dl.comparison .detector')
  await expect(summary).toBeVisible()
  await expect(measurements.first()).toBeHidden()
  await summary.click()
  await expect(measurements).toHaveCount(8)
  await expect(measurements.nth(1)).toContainText('Alcanza')
  await expect(measurements.nth(3)).toContainText('Menos de 0,900 a los 320 ms')
  await expect(display.locator('article .outcome, audio, video')).toHaveCount(0)
  for (const width of [1366, 375]) {
    await page.setViewportSize({ width, height: 840 })
    await expect(measurements.last()).toBeVisible()
    expect(await measurements.evaluateAll(nodes => nodes.every(node => {
      const box = node.getBoundingClientRect()
      return box.left >= 0 && box.right <= window.innerWidth && node.scrollWidth <= node.clientWidth
    }))).toBe(true)
  }
  expect(reads).toBe(1)
  await page.getByRole('button', { name: 'Limpiar vista' }).click()
  await expect(measurements).toHaveCount(0)
})

test('Un audio al límite solo admite revisión privada y un dato inválido retira la página', async ({ page }) => {
  test.setTimeout(30_000)
  await startPrivate(page)
  await page.goto('/obs')
  const { read, display } = await openRoom(page)
  let reads = 0
  await page.route('**' + captures, async route => {
    if (route.request().postDataJSON()?.view !== 'private_review') return route.continue()
    const response = await route.fetch()
    const json = await response.json()
    const row = json.snapshot.rows[0]
    const guess = row.evaluation.first
    row.kind = 'incomplete'
    row.duration_ms = 7000
    row.text = null
    row.changed = false
    row.evaluation.first = null
    row.evaluation.origin = 'incomplete'
    row.evaluation.vad_voice_ms = ++reads === 1 ? 5000 : 5001
    row.signal_trials = {
      neutral: { status: 'done', text: 'Nexa, poné la luz amarilla en el hall', guess },
      peak: { status: 'pending', text: null, guess: null },
      hp100: { status: 'unavailable', text: null, guess: null, failure: 'quality' },
    }
    await route.fulfill({ response, json })
  })
  await read.click()
  const card = display.getByRole('article').filter({ hasText: 'Audio incompleto' })
  await expect(card).toContainText('Límite de duración')
  await expect(card).toContainText('5000 ms de voz')
  await expect(card).toContainText('Sin transcripción en vivo')
  await expect(card).toContainText('No se envió a ejecución')
  await expect(card).toContainText('Nexa, poné las luces amarillas')
  await expect(card.locator('.outcome, a, audio, video, button, form')).toHaveCount(0)
  await card.locator('summary').click()
  await expect(card.locator('dt')).toHaveCount(3)
  await expect(card.getByText('Nexa, poné la luz amarilla en el hall', { exact: true })).toBeVisible()
  await page.setViewportSize({ width: 375, height: 800 })
  expect(await card.evaluate(node => node.scrollWidth <= node.clientWidth)).toBe(true)
  expect(reads).toBe(1)
  await display.getByRole('button', { name: 'Ver los más recientes' }).click()
  await expect(page.getByRole('alert')).toBeVisible()
  await expect(display).toHaveCount(0)
  await expect(page.getByText('Primera frase de prueba')).toHaveCount(0)
  expect(reads).toBe(2)
})

test('La fila con vencimiento más próximo retira toda la vista aunque siga activa la revisión', async ({ page }) => {
  test.setTimeout(25_000)
  await startPrivate(page)
  await page.goto('/obs')
  const { read, display } = await openRoom(page)
  await page.route('**' + captures, async route => {
    const response = await route.fetch()
    const json = await response.json()
    json.snapshot.rows[0].expires_at = Math.ceil(json.snapshot.observed_at + 2)
    await route.fulfill({ response, json })
  })
  await read.click()
  await expect(display).toContainText('Primera frase de prueba')
  await expect(display).toHaveCount(0, { timeout: 5_000 })
  expect(await page.evaluate(async path => (await (await fetch(path)).json()).enabled, review)).toBe(true)
})

for (const role of ['HOME', 'EVALUATOR'] as const) {
  test('El rol ' + role + ' no puede abrir la revisión privada por HTTP', async ({ page }) => {
    await login(page, role, role === 'HOME' ? '/' : '/obs')
    const status = await page.evaluate(async ({ url, settings }) => {
      const reply = await fetch(url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ view: 'private_review', room_id: 'test-room', revision: 'demo', before: 0 }),
      })
      return [reply.status, (await fetch(settings)).status]
    }, { url: captures, settings: review })
    expect(status).toEqual([403, 403])
  })
}
