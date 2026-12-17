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

function watchExtraRequests(page: Page) {
  // Consent and identity still renew while the panel is open.
  const renewals = [review, '/api/admin/auth/whoami'].map(path => new URL(path, page.url()).href)
  const extra: string[] = []
  page.on('request', r => {
    if (r.method() !== 'GET' || !renewals.includes(r.url())) extra.push(r.method() + ' ' + r.resourceType())
  })
  page.on('websocket', () => extra.push('websocket'))
  return extra
}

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

test('Compara palabras por lectura y borra la tabla al cerrar la revisión', async ({ page }) => {
  test.setTimeout(30_000)
  await startPrivate(page)
  await page.goto('/obs')
  const { read, display } = await openRoom(page)
  const original = 'Nexa, apagá la luz. Centinela sintética.'
  let reads = 0
  await page.route('**' + captures, async route => {
    if (route.request().postDataJSON()?.view !== 'private_review') return route.continue()
    reads++
    const response = await route.fetch()
    const json = await response.json()
    const row = json.snapshot.rows[0]
    const guess = { named: false, intent: 'unknown', target: null, percent: null }
    const done = (text: string) => ({ status: 'done', text, guess })
    json.snapshot.rows = [{
      room_id: row.room_id, index: row.index, at_ms: row.at_ms, expires_at: row.expires_at, duration_ms: 2000,
      kind: 'command', session: null, voice: null, continues: false, interrupted: false, older: false,
      admitted: false, text: original, alternative: 'Dijo «Nexa, no apagues la luz del escritorio»', check: 'done', changed: true,
      evaluation: { origin: 'ambiguous', status: 'done', text: 'Nexa, apagámelas', changed: true, possible_miss: false,
        first: guess, second: guess, third: guess },
      channels: { live_channel: 1, frames: 25, voice_frames: 12, background_frames: 8,
        power_ratio_db: [12, 10], clipped_samples: [0, 0], zero_frames: [0, 0] },
      signal_trials: { neutral: done(original), other_neutral: done('Nexa, prendé el escritorio'),
        peak: done('Nexa, Nexa, no enciendas ni apagues la luz'), hp100: done('¿Qué hora es?') },
    }]
    await route.fulfill({ response, json })
  })
  await read.click()
  const box = display.locator('details.private-words')
  const summary = box.locator(':scope > summary')
  const table = box.getByRole('table', { name: 'Palabras por lectura de este tramo' })
  await expect(summary).toHaveText('Comparar palabras · 7 lecturas')
  await expect(box.locator('table, p')).toHaveCount(0)
  const extra = watchExtraRequests(page)
  await page.setViewportSize({ width: 375, height: 840 })
  await summary.focus()
  await expect(summary).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(table).toBeVisible()
  await expect(table.getByRole('columnheader')).toHaveText(['Lectura', 'Nexa', 'Verbos y negación', 'Luz o sala'])
  await expect(table.getByRole('rowheader')).toHaveText([
    'Original', 'Segunda', 'Tercera', 'Activo · 1', 'Otro · 0', 'Pico', 'Pasaaltos',
  ])
  const rows = table.locator('tbody tr')
  await expect(rows.nth(0).getByRole('cell')).toHaveText(['Inicio', 'Apagar', 'Luz'])
  await expect(rows.nth(1)).toContainText('Luego')
  await expect(rows.nth(1)).toContainText('«no»')
  await expect(rows.nth(2).getByRole('cell')).toHaveText(['Inicio', 'Apagar', '—'])
  await expect(rows.nth(4).getByRole('cell')).toHaveText(['Inicio', 'Prender', 'Escritorio'])
  await expect(rows.nth(5)).toContainText('Ambos sentidos')
  await expect(rows.nth(5)).toContainText('«no» · «ni»')
  await expect(rows.nth(6).getByRole('cell')).toHaveText(['—', '—', '—'])
  await expect(box).not.toContainText(/Centinela|apagámelas|enciendas|hora es/)
  await expect(box.locator('button, a, form, audio, video, [hidden], [title]')).toHaveCount(0)
  for (const width of [375, 1366]) {
    await page.setViewportSize({ width, height: 840 })
    await expect(table).toBeVisible()
    expect(await box.evaluate(node => {
      const parts = [node, ...node.querySelectorAll('summary, table, th, td, p')]
      return parts.every(el => {
        const bounds = el.getBoundingClientRect()
        return bounds.left >= 0 && bounds.right <= innerWidth && el.scrollWidth <= el.clientWidth
      })
    })).toBe(true)
  }
  await summary.press('Space')
  await expect(box.locator('table, p')).toHaveCount(0)
  await summary.press('Enter')
  await expect(table).toBeVisible()
  await display.getByRole('button', { name: 'Ocultar transcripciones' }).click()
  await expect(display).toHaveCount(0)
  await expect(page.locator('.private-words, table[aria-label="Palabras por lectura de este tramo"]')).toHaveCount(0)
  await expect(page.getByText('Centinela sintética.', { exact: false })).toHaveCount(0)
  expect(reads).toBe(1)
  expect(extra).toEqual([])
})

test('Detalla filtros de calidad por lectura y retira la página ante un motivo inválido', async ({ page }) => {
  test.setTimeout(30_000)
  await startPrivate(page)
  await page.goto('/obs')
  const { read, display } = await openRoom(page)
  const marker = 'Lectura de referencia sintética.'
  let reads = 0
  await page.route('**' + captures, async route => {
    const body = route.request().postDataJSON()
    if (body?.view !== 'private_review') return route.continue()
    expect(body).toMatchObject({ rate_replay: true, quality_reasons: true })
    reads++
    const response = await route.fetch()
    expect(response.ok()).toBe(true)
    const json = await response.json()
    const { room_id, index, at_ms, expires_at } = json.snapshot.rows[0]
    const replay = { primary_peak: 0.45, probe_peak: 0.26, primary_ms: 80, probe_ms: 160 }
    const failed = (quality: number) => ({ status: 'unavailable', failure: 'quality', text: null, guess: null,
      ...(reads === 1 ? { quality } : {}) })
    const reasons = reads === 1 ? { second_quality: 3, third_quality: 7 } : reads === 2 ? {} : { third_quality: 9 }
    json.snapshot.rows = [{
      room_id, index, at_ms, expires_at, duration_ms: 2000, kind: 'command', session: null, voice: null,
      admitted: false, older: false, continues: false, interrupted: false, text: marker, alternative: null,
      changed: false, check: 'unavailable',
      evaluation: { origin: 'direct', status: 'unavailable', text: null, changed: false, possible_miss: false,
        first: { named: false, intent: 'unknown', target: null, percent: null }, second: null, third: null,
        second_failure: 'quality', third_failure: 'quality', replay, ...reasons },
      channels: { live_channel: 1, frames: 25, voice_frames: 12, background_frames: 8,
        power_ratio_db: [8, 7], clipped_samples: [0, 0], zero_frames: [0, 0] },
      signal_trials: { neutral: failed(1), other_neutral: { ...failed(2), replay }, peak: failed(4), hp100: failed(8) },
    }]
    await route.fulfill({ response, json })
  })
  await read.click()
  const base = display.locator('.reading')
  const signals = display.locator('.signal-trials')
  const summary = signals.locator(':scope > summary')
  const hints = display.locator('.quality-note')
  await expect(base.first()).toContainText(marker)
  await expect(base.first().locator('.quality-note')).toHaveCount(0)
  await expect(hints).toHaveCount(6)
  await expect(signals.locator('.quality-note').first()).toBeHidden()
  const extra = watchExtraRequests(page)
  await page.setViewportSize({ width: 375, height: 840 })
  await summary.press('Enter')
  const criteria = ['Probabilidad de ausencia de voz · 0 a 0,7', 'Confianza media en escala logarítmica · −1,1 a 0',
    'Compresión del texto · 0,1 a 2,4', 'formato o la preparación']
  for (const [i, code] of [3, 7, 1, 2, 4, 8].entries()) {
    await expect(hints.nth(i)).toBeVisible()
    const text = await hints.nth(i).innerText()
    for (const [bit, label] of criteria.entries()) expect(text.includes(label)).toBe(!!(code & (1 << bit)))
    expect(text.includes('no confirma que faltara voz')).toBe(!!(code & 1))
    expect(text).not.toContain(marker)
  }
  await expect(signals.locator('.detector')).toHaveCount(2)
  await expect(display.getByText(marker, { exact: true })).toHaveCount(1)
  for (const width of [375, 1366]) {
    await page.setViewportSize({ width, height: 840 })
    expect(await hints.evaluateAll(notes => notes.every(node =>
      [node, ...node.querySelectorAll('strong, span')].every(el => {
        const bounds = el.getBoundingClientRect()
        return bounds.left >= 0 && bounds.right <= innerWidth && el.scrollWidth <= el.clientWidth
      })))).toBe(true)
  }
  await summary.press('Space')
  await expect(signals.locator('.quality-note').first()).toBeHidden()
  expect(reads).toBe(1)
  expect(extra).toEqual([])
  const refresh = display.getByRole('button', { name: 'Ver los más recientes' })
  await refresh.click()
  await expect(base.nth(1)).toContainText('El resultado no pasó el filtro de calidad.')
  await expect(hints).toHaveCount(0)
  await refresh.click()
  await expect(page.getByRole('alert')).toBeVisible()
  await expect(display).toHaveCount(0)
  await expect(page.getByText(marker, { exact: true })).toHaveCount(0)
  expect(reads).toBe(3)
})

test('Compara máximos por ajuste y canal sin otra lectura ni desbordes', async ({ page }) => {
  test.setTimeout(30_000)
  await startPrivate(page)
  await page.goto('/obs')
  const { read, display } = await openRoom(page)
  let reads = 0
  await page.route('**' + captures, async route => {
    if (route.request().postDataJSON()?.view !== 'private_review') return route.continue()
    expect(route.request().postDataJSON()?.rate_replay).toBe(true)
    reads++
    const response = await route.fetch()
    const json = await response.json()
    const row = json.snapshot.rows[0]
    const replay = { primary_peak: Math.fround(0.4), probe_peak: Math.fround(0.9), primary_ms: 80, probe_ms: 2800 }
    const done = { status: 'done', text: row.text, guess: row.evaluation.first, replay }
    row.duration_ms = 2000
    row.evaluation = { ...row.evaluation, origin: 'ambiguous', status: 'done', text: row.text,
      third: row.evaluation.first, changed: false, possible_miss: false, replay,
      rate_replay: { peak_11: Math.fround(0.55) - 2 ** -24, frame_11: 28, peak_12: 0.55, frame_12: 30 } }
    delete row.evaluation.third_failure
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
  const rates = display.locator('.rate-replay .detector')
  await expect(summary).toBeVisible()
  const extra = watchExtraRequests(page)
  const disclosure = display.locator('details:has(.rate-replay) > summary')
  await expect(rates).toHaveCount(2)
  await expect(rates.first()).toBeHidden()
  await disclosure.focus()
  await page.keyboard.press('Enter')
  await expect(rates.first()).toContainText('Menos de 0,550 a unos 2036 ms')
  await expect(rates.first()).toContainText('No alcanza la referencia de 0,55')
  await expect(rates.first()).toContainText('Termina en el silencio añadido')
  await expect(rates.last()).toContainText('0,550 a unos 2000 ms')
  await expect(rates.last()).toContainText('Alcanza la referencia de 0,55')
  await expect(rates.last()).not.toContainText('silencio añadido')
  await expect(display.locator('.signal-levels')).toHaveCount(0)
  await expect(measurements.first()).toBeHidden()
  await summary.click()
  await expect(measurements).toHaveCount(8)
  await expect(measurements.nth(1)).toContainText('Alcanza')
  await expect(measurements.nth(3)).toContainText('Menos de 0,900 a los 320 ms')
  await expect(display.locator('article .outcome, audio, video')).toHaveCount(0)
  for (const width of [1366, 375]) {
    await page.setViewportSize({ width, height: 840 })
    await expect(measurements.last()).toBeVisible()
    await expect(rates.last()).toBeVisible()
    expect(await measurements.or(rates).evaluateAll(nodes => nodes.every(node => {
      const box = node.getBoundingClientRect()
      return box.left >= 0 && box.right <= window.innerWidth && node.scrollWidth <= node.clientWidth
    }))).toBe(true)
  }
  expect(reads).toBe(1)
  expect(extra).toEqual([])
  await page.getByRole('button', { name: 'Limpiar vista' }).click()
  await expect(measurements).toHaveCount(0)
  await expect(rates).toHaveCount(0)
})

test('Contrasta niveles privados con teclado, sin otra consulta ni desbordes', async ({ page }) => {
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
    const replay = { primary_peak: 0.5, probe_peak: 0.95, primary_ms: 80, probe_ms: 480 }
    const done = { status: 'done', text: row.text, guess: row.evaluation.first, replay }
    // Alternating S16 endpoints, quiet second channel and a legacy reading with no levels.
    expect(route.request().postDataJSON()).toMatchObject({
      signal_windows: true, trial_voice: true, turn_signals: true, voice_bounds: true, signal_bands: true,
    })
    const samples = 32000
    const loud = { blocks: 100, quiet: 0, strong: 100, near_full: 100, gap_runs: 0, gap_blocks: 0, max_gap: 0 }
    const quiet = { ...loud, quiet: 100, strong: 0, near_full: 0 }
    const full = { samples, peak_abs: 32768, rms_floor: 32767, bias_abs: 0, zeros: 0, zero_run: 0,
      repeat_frames: 24, near_full: samples, rails: samples, x2_limit: samples, x4_limit: samples }
    const silent = { samples, peak_abs: 0, rms_floor: 0, bias_abs: 0, zeros: samples, zero_run: samples,
      repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0 }
    row.duration_ms = 2000
    row.evaluation.origin = 'ambiguous'
    row.channels = { live_channel: 0, frames: 25, voice_frames: 12, background_frames: 8,
      power_ratio_db: [0, null], clipped_samples: [samples, 0], zero_frames: [0, 25] }
    row.signal_trials = {
      neutral: { ...done, levels: { ...full, windows: loud, bands: [0, 0, 0, 100] } },
      other_neutral: { status: 'unavailable', failure: 'empty', text: null, guess: null,
        replay: { ...replay, primary_peak: 0, probe_peak: 0 }, levels: { ...silent, windows: quiet } },
      peak: { ...done, levels: { ...full, peak_abs: 24576, rms_floor: 24575, near_full: 0, rails: 0 } },
      hp100: done,
    }
    await route.fulfill({ response, json })
  })
  await read.click()
  const levels = display.locator('details.signal-levels')
  const summary = levels.locator(':scope > summary')
  const table = levels.getByRole('table', { name: /Señal antes de transcribir.*32\.000 muestras/ })
  const windows = levels.locator('details.windows')
  const windowSummary = windows.locator('summary')
  const bands = levels.locator('details.signal-bands')
  const breakdown = bands.locator('summary')
  const extra = levels.locator('details.technical:not(.windows, .signal-bands) > summary')
  const cards = levels.locator('details.technical:not(.windows, .signal-bands) dl')
  await expect(summary).toHaveText('Niveles del recorte · 3 de 4 variantes')
  await expect(levels.locator('table, dl')).toHaveCount(0)
  const extraRequests = watchExtraRequests(page)
  await page.setViewportSize({ width: 375, height: 840 })
  await summary.focus()
  await expect(summary).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(table).toBeVisible()
  await expect(table.getByRole('columnheader')).toHaveText(['Señal', 'RMS (dBFS)', 'Pico (dBFS)'])
  await expect(table.getByRole('rowheader')).toHaveText([
    'Canal 0 activo', 'Canal 1 alternativo', 'Pico objetivo 75 %', 'Pasaaltos 100 Hz + pico',
  ])
  await expect(table.getByRole('row').filter({ hasText: 'alternativo' })).toContainText('Cero digital')
  await expect(table.getByRole('row').filter({ hasText: 'Pasaaltos' })).toContainText('Sin medición')
  await expect(levels).toContainText('Toca un extremo digital')
  await expect(levels.locator('audio, video, a, button, form, .outcome')).toHaveCount(0)
  await page.keyboard.press('Tab')
  await expect(breakdown).toBeFocused()
  await expect(breakdown).toHaveText('Energía por banda de frecuencia · 1 de 4 variantes')
  await expect(bands.locator('dl, svg')).toHaveCount(0)
  await page.keyboard.press('Space')
  await expect(bands.locator('dd')).toHaveText(['0 %', '0 %', '0 %', '100 %'])
  await expect(bands.locator('dt').last()).toHaveText('4.000 a 8.000 Hz')
  await expect(bands.getByText('Sin medición por banda')).toHaveCount(2)
  await expect(bands).toContainText('Cero digital')
  await page.keyboard.press('Tab')
  await expect(windowSummary).toBeFocused()
  await expect(windowSummary).toHaveText('Bloques de 20 ms · 2 de 4 variantes')
  await expect(windows.locator('dl')).toHaveCount(0)
  await page.keyboard.press('Enter')
  await expect(windows.locator('dl')).toHaveCount(2)
  await expect(windows.locator('dl').first().locator('dd').nth(2)).toHaveText('100 · 100%')
  await expect(windows.locator('dl').last().locator('dd').first()).toHaveText('100 · 100%')
  await expect(windows.getByText('Sin medición por bloques')).toHaveCount(2)
  await page.keyboard.press('Tab')
  await expect(extra).toBeFocused()
  await expect(cards.first()).toBeHidden()
  await page.keyboard.press('Space')
  await expect(cards).toHaveCount(3)
  await expect(cards.first()).toContainText('32.000 · 100%')
  await expect(cards.nth(1)).toContainText('2.000 ms')
  for (const width of [375, 1366]) {
    await page.setViewportSize({ width, height: 840 })
    await expect(cards.last()).toBeVisible()
    expect(await levels.evaluate(node => {
      const parts = [node, ...node.querySelectorAll('summary, table, th, td, .measure, dl, dt, dd, .signal-bands p')]
      return parts.every(el => {
        const box = el.getBoundingClientRect()
        return box.left >= 0 && box.right <= window.innerWidth && el.scrollWidth <= el.clientWidth
      })
    })).toBe(true)
    // SVG scroll metrics can be zero even when painted. Check the actual
    // track and fill in each cell, plus the line boxes of the number and %.
    expect(await bands.locator('dd').evaluateAll(cells => {
      if (cells.length !== 4) return false
      const tracks = cells.map(cell => cell.querySelector('svg')!)
      const width = tracks[0]!.getBoundingClientRect().width
      return cells.every((cell, i) => {
        const svg = tracks[i]!
        const box = cell.getBoundingClientRect()
        const track = svg.getBoundingClientRect()
        const fill = svg.querySelector('rect')!.getBoundingClientRect()
        const label = document.createRange()
        label.setStartAfter(svg)
        label.setEnd(cell, cell.childNodes.length)
        const text = [...label.getClientRects()].filter(r => r.width > 0)
        return track.width > 0 && track.height > 0 && Math.abs(track.width - width) < 1 &&
          track.left >= box.left - 0.5 && track.right <= box.right + 0.5 &&
          Math.abs(fill.width - (i === 3 ? track.width : 0)) < 0.5 &&
          label.toString().trim() === (i === 3 ? '100 %' : '0 %') && text.length > 0 &&
          text.every(r => r.left >= track.right - 0.5 && r.right <= box.right + 0.5 &&
            Math.abs(r.top - text[0]!.top) < 1)
      })
    })).toBe(true)
  }
  await page.setViewportSize({ width: 375, height: 840 })
  await extra.press('Enter')
  await expect(cards.first()).toBeHidden()
  await expect(table).toBeVisible()
  await summary.press('Space')
  await expect(levels.locator('table, dl')).toHaveCount(0)
  await summary.click()
  await expect(table).toBeVisible()
  await expect(windows.locator('dl')).toHaveCount(0)
  await expect(bands.locator('dl, svg')).toHaveCount(0)
  await expect(cards.first()).toBeHidden()
  await extra.click()
  await expect(cards.first()).toBeVisible()
  await expect(display.locator('.signal-pairs')).toHaveCount(1)
  await display.getByRole('button', { name: 'Ocultar transcripciones' }).click()
  await expect(display).toHaveCount(0)
  await expect(page.locator('.signal-levels, .signal-pairs, .signal-bands')).toHaveCount(0)
  await expect(page.getByText('Toca un extremo digital')).toHaveCount(0)
  expect(reads).toBe(1)
  expect(extraRequests).toEqual([])
})

test('Contrasta el desfase privado al abrir el detalle y lo retira al pausar', async ({ page, context }) => {
  test.setTimeout(35_000)
  await startPrivate(page)
  await page.getByRole('button', { name: 'Casa', exact: true }).click()
  const reader = await context.newPage()
  await reader.goto('/obs')
  const marker = 'Referencia sintética de canales.'
  let reads = 0
  await reader.route('**' + captures, async route => {
    const body = route.request().postDataJSON()
    if (body?.view !== 'private_review') {
      expect(body).not.toHaveProperty('channel_timing')
      expect(body).not.toHaveProperty('quality_reasons')
      return route.continue()
    }
    expect(route.request().method()).toBe('POST')
    expect(body).toMatchObject({ room_id: 'test-room', before: 0, signal_windows: true, paired_windows: true,
      rate_replay: true, quality_reasons: true, channel_timing: true })
    reads++
    const response = await route.fetch()
    expect(response.ok()).toBe(true)
    const json = await response.json()
    const { room_id, at_ms, expires_at } = json.snapshot.rows[0]
    const failed = { status: 'unavailable', failure: 'quality', quality: 2, text: null, guess: null }
    const measured = { ...failed, replay: { primary_peak: 0.3, probe_peak: 0.9, primary_ms: 80, probe_ms: 160 },
      levels: { samples: 38400, peak_abs: 4096, rms_floor: 1250, bias_abs: 1, zeros: 0, zero_run: 0,
        repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0,
        windows: { blocks: 120, quiet: 40, strong: 60, near_full: 0, gap_runs: 2, gap_blocks: 10, max_gap: 6 } } }
    const paired_windows = {
      aligned: { blocks: 120, both_quiet: 8, live_quiet_other_strong: 18, other_quiet_live_strong: 27, live_gap: 6, other_gap: 9 },
      shifted: { blocks: 119, both_quiet: 9, live_quiet_other_strong: 21, other_quiet_live_strong: 23, live_gap: 5, other_gap: 8 },
    }
    const contrast = { ticks_10ms: 10, live_zero: 34, live_corrected: 12, other_zero: 44, other_corrected: 9 }
    const timed = { strong_at_zero: 0, confident_halves: 2, contrast }
    const capture = (index: number, active: number, timing?: object) => ({
      room_id, index, at_ms, expires_at, duration_ms: 2400, kind: 'command', session: null, voice: null,
      admitted: false, older: false, continues: false, interrupted: false, text: marker, alternative: null,
      changed: false, check: 'unavailable',
      evaluation: { origin: 'direct', status: 'pending', text: null, changed: false, possible_miss: false,
        first: { named: false, intent: 'unknown', target: null, percent: null }, second: null, third: null },
      channels: { live_channel: active, frames: 30, voice_frames: 1, background_frames: 0,
        power_ratio_db: [null, null], zero_frames: [0, 0], clipped_samples: [0, 0] },
      signal_trials: { neutral: measured, other_neutral: { ...measured, paired_windows,
        ...(timing ? { channel_timing: timing } : {}) }, peak: failed, hp100: failed },
    })
    // Only one shifted block differs. There is no supported gap in this crop.
    const edge = capture(4, 0)
    const raw = { ...measured, levels: { ...measured.levels,
      windows: { ...measured.levels.windows, gap_runs: 0, gap_blocks: 0, max_gap: 0 } } }
    const quiet = { ...paired_windows.aligned, live_quiet_other_strong: 0, other_quiet_live_strong: 0, live_gap: 0, other_gap: 0 }
    edge.signal_trials.neutral = raw
    edge.signal_trials.other_neutral = { ...raw, paired_windows: {
      aligned: quiet, shifted: { ...quiet, blocks: 119, other_quiet_live_strong: 1 },
    } }
    json.snapshot.rows = [edge, capture(3, 1, { ...timed, contrast: null }),
      capture(2, 1, { ...timed, contrast: { ...contrast, ticks_10ms: -12 } }), capture(1, 0, timed)]
    await route.fulfill({ response, json })
  })
  const { read, display } = await openRoom(reader)
  expect(reads).toBe(0)
  await expect(display).toHaveCount(0)
  await read.click()
  const levels = display.locator('details.signal-levels')
  const evidence = reader.locator('.channel-timing, .timing-absent')
  const detailText = reader.getByText(/Desfase entre canales|100 ms después|120 ms antes|No se pudo estimar el desfase|no incluye medición de desfase/)
  await expect(levels).toHaveCount(4)
  await expect(display).toContainText(marker)
  await expect(evidence).toHaveCount(0)
  await expect(detailText).toHaveCount(0)
  const extra = watchExtraRequests(reader)
  const url = reader.url()
  await reader.setViewportSize({ width: 375, height: 840 })
  const guide = display.locator('.paired-guide')
  const point = display.locator('.signal-step p')
  await expect(guide).toHaveCount(0)
  await display.locator('.signal-guide > summary').press('Enter')
  await expect(guide.locator('caption')).toContainText('medidos · 4')
  await expect(guide.locator('td')).toHaveText(['3', '3', '0', '0', '0', '1', '0', '0'])
  await expect(guide).toContainText('0 ms en 0 · distinto de cero en 2 · sin estimación en 1 · sin datos en 1')
  await expect(guide).not.toContainText(marker)
  await expect(guide.locator('[id], a, input, audio, video, form')).toHaveCount(0)
  await guide.getByRole('button', { name: 'Alternativo tenue · 4 recortes' }).press('Enter')
  await expect(point).toBeFocused()
  for (let i = 0; i < 3; i++) await display.getByRole('button', { name: 'Siguiente', exact: true }).press('Space')
  await expect(point).toBeFocused()
  await expect(point).toContainText('Tramo 4 · Alternativo tenue · 4 de 4')
  await expect(point).toContainText('Canal 1 alternativo · tenue con el otro canal fuerte solo en la cuadrícula de 10 ms')
  await expect(point).not.toContainText('racha')
  await expect(detailText).toHaveCount(0)
  for (let i = 0; i < 4; i++) {
    const level = levels.nth(i)
    await level.locator(':scope > summary').press('Enter')
    const pair = level.locator('details.paired-windows')
    const summary = pair.locator(':scope > summary')
    await expect(summary).toHaveText('Los dos canales al mismo tiempo')
    await expect(pair.locator('.channel-timing, .timing-absent, table')).toHaveCount(0)
    await expect(level.getByText(/desfase|100 ms después|120 ms antes/i)).toHaveCount(0)
    await summary.press('Enter')
    const card = pair.locator('.channel-timing')
    if (i === 3) {
      await expect(pair.locator('.timing-absent')).toHaveText('Este registro no incluye medición de desfase.')
      await expect(card).toHaveCount(0)
      continue
    }
    await expect(card).toBeVisible()
    await expect(card).toContainText('no confirman que se hayan perdido palabras')
    await expect(card).not.toContainText(marker)
    await expect(card.locator('audio, video, a, button, form')).toHaveCount(0)
    if (i === 2) {
      await expect(card).toContainText('No se pudo estimar el desfase. Las dos mitades dieron estimaciones distintas.')
      await expect(card.locator('table')).toHaveCount(0)
      continue
    }
    await expect(card).toContainText(i === 0
      ? 'canal 1 alternativo aparecen unos 100 ms después que en el canal 0 activo'
      : 'canal 0 alternativo aparecen unos 120 ms antes que en el canal 1 activo')
    await expect(card).toContainText('215 ventanas de 20 ms')
    await expect(card).toContainText('los recuentos no miden duración')
    const table = card.getByRole('table', { name: 'Ventanas con un canal tenue y el otro fuerte' })
    await expect(table.getByRole('columnheader')).toHaveText(['Canal tenue', 'Sin alinear', 'Al alinear'])
    await expect(table.getByRole('rowheader')).toHaveText([i + ' · Activo', (1 - i) + ' · Alternativo'])
    await expect(table.locator('td')).toHaveText(['34', '12', '44', '9'])
  }
  await expect(evidence).toHaveCount(4)
  for (const width of [375, 1366]) {
    await reader.setViewportSize({ width, height: 840 })
    expect(await evidence.or(guide).evaluateAll(cards => cards.every(node =>
      [node, ...node.querySelectorAll('table, caption, th, td, p, button')].every(el => {
        const bounds = el.getBoundingClientRect()
        return bounds.left >= 0 && bounds.right <= innerWidth && el.scrollWidth <= el.clientWidth
      })))).toBe(true)
  }
  const detail = levels.first().locator('.paired-windows > summary')
  await detail.press('Space')
  await expect(levels.first().locator('.channel-timing')).toHaveCount(0)
  await detail.press('Enter')
  await expect(levels.first().locator('.channel-timing')).toContainText('100 ms después')
  expect(reader.url()).toBe(url)
  expect(reads).toBe(1)
  expect(extra).toEqual([])
  await page.getByRole('button', { name: 'Pausar y borrar audios' }).click()
  await expect(display).toHaveCount(0, { timeout: 7_000 })
  await expect(evidence).toHaveCount(0)
  await expect(reader.locator('.paired-windows, .signal-levels, .paired-guide, .signal-step')).toHaveCount(0)
  await expect(reader.getByText(marker, { exact: true })).toHaveCount(0)
  await expect(detailText).toHaveCount(0)
  expect(reads).toBe(1)
})

test('Compara pares de esta página y salta a las diferencias sin copiar lecturas', async ({ page }) => {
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
    const replay = { primary_peak: 0.40 - 1e-9, probe_peak: 0, primary_ms: 80, probe_ms: 80 }
    const done = { status: 'done', text: row.text, guess: row.evaluation.first, replay }
    const silent = { samples: 32000, peak_abs: 0, rms_floor: 0, bias_abs: 0, zeros: 32000, zero_run: 32000,
      repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0 }
    row.duration_ms = 2000
    row.evaluation.origin = 'ambiguous'
    row.channels = { live_channel: 0, frames: 25, voice_frames: 12, background_frames: 8,
      power_ratio_db: [12, null], clipped_samples: [0, 0], zero_frames: [0, 25] }
    row.signal_trials = ++reads === 1 ? {
      neutral: done,
      other_neutral: { status: 'unavailable', failure: 'quality', text: null, guess: null, levels: silent,
        replay: { ...replay, primary_peak: Math.fround(0.40) - 2 ** -25, probe_peak: 1 } },
      peak: { ...done, text: 'Lectura sintética distinta.' },
      hp100: { status: 'pending', text: null, guess: null },
    } : { neutral: done, peak: done, hp100: done }
    await route.fulfill({ response, json })
  })
  await read.click()
  const box = display.locator('details.signal-pairs')
  const summary = box.locator(':scope > summary')
  await expect(summary).toContainText('Diferencias en 1 de 1')
  await expect(box.locator('table, button')).toHaveCount(0)
  const cards = display.getByRole('article')
  const count = await cards.count()
  const url = page.url()
  const extra = watchExtraRequests(page)
  await page.setViewportSize({ width: 375, height: 840 })
  await summary.press('Enter')
  const table = box.getByRole('table', { name: /Canal alternativo/ })
  await expect(table.getByRole('columnheader')).toHaveText(['Recortes', 'Activo', 'Variante'])
  await expect(table.getByRole('row').filter({ hasText: 'Cruce exclusivo' }).getByRole('cell'))
    .toHaveText(['1 de 1', '0 de 1'])
  await expect(table.getByRole('row').filter({ hasText: 'Ceros' }).getByRole('cell'))
    .toHaveText(['Sin datos', '1 de 1'])
  await expect(box).toContainText('Textos distintos · 1 de 1')
  await expect(box).toContainText('Pares con ambos ensayos · 0 de 1')
  await expect(box).not.toContainText('Lectura sintética distinta.')
  await expect(box.locator('audio, video, a, form, [id]')).toHaveCount(0)
  await page.keyboard.press('Tab')
  await expect(box.locator('.jumps > summary').first()).toBeFocused()
  await page.keyboard.press('Space')
  const jump = box.getByRole('button', { name: /Tramo .*Canal alternativo/ })
  await page.keyboard.press('Tab')
  await expect(jump).toBeFocused()
  for (const width of [375, 1366]) {
    await page.setViewportSize({ width, height: 840 })
    await expect(jump).toBeVisible()
    expect(await box.evaluate(node => {
      const parts = [node, ...node.querySelectorAll('summary, .pair, table, caption, th, td, button')]
      return parts.every(el => {
        const bounds = el.getBoundingClientRect()
        return bounds.left >= 0 && bounds.right <= window.innerWidth && el.scrollWidth <= el.clientWidth
      })
    })).toBe(true)
  }
  await page.setViewportSize({ width: 375, height: 840 })
  await jump.press('Enter')
  const destination = cards.filter({ hasText: 'Lectura sintética distinta.' })
  await expect(destination.locator('details.signal-trials[open] > summary')).toBeFocused()
  await expect(destination.getByText('Lectura sintética distinta.')).toBeVisible()
  await expect(cards).toHaveCount(count)
  await page.keyboard.press('Escape')
  await expect(summary).toBeFocused()
  await summary.press('Space')
  await expect(box.locator('table, button')).toHaveCount(0)
  await summary.click()
  await expect(table).toBeVisible()
  expect(page.url()).toBe(url)
  expect(reads).toBe(1)
  expect(extra).toEqual([])
  await display.getByRole('button', { name: 'Ver los más recientes' }).click()
  await expect(summary).toContainText('Diferencias en 0 de 1')
  await expect(box.locator('table, button')).toHaveCount(0)
  await expect(display.getByText('Lectura sintética distinta.')).toHaveCount(0)
  await summary.click()
  await expect(box.getByRole('table')).toHaveCount(2)
  await expect(box.locator('button')).toHaveCount(0)
  expect(reads).toBe(2)
  await page.evaluate(async () => { await fetch('/api/admin/auth/logout', { method: 'POST' }) })
  await expect(display).toHaveCount(0, { timeout: 8_000 })
  await expect(page.locator('.signal-pairs, .signal-trials')).toHaveCount(0)
})

test('Recorre indicios de señal con teclado en una sola página y despeja el foco al cambiarla', async ({ page }) => {
  test.setTimeout(30_000)
  await startPrivate(page)
  await page.goto('/obs')
  const { read, display } = await openRoom(page)
  let reads = 0
  const marker = 'Lectura sintética del canal sin ajustes.'
  await page.route('**' + captures, async route => {
    if (route.request().postDataJSON()?.view !== 'private_review') return route.continue()
    reads++
    const response = await route.fetch()
    const json = await response.json()
    const row = json.snapshot.rows[0]
    const replay = { primary_peak: 0.40 - 1e-9, probe_peak: 0, primary_ms: 80, probe_ms: 80 }
    const done = { status: 'done', text: marker, guess: row.evaluation.first, replay }
    const faint = { ...done, replay: { ...replay, primary_peak: Math.fround(0.40) - 2 ** -25 } }
    delete row.evaluation.replay
    delete row.evaluation.rate_replay
    row.evaluation.origin = 'ambiguous'
    json.snapshot.rows = Array.from({ length: 24 }, (_, i) => ({
      ...row, index: 9024 - i, duration_ms: 2000, older: false,
      channels: { live_channel: 1, frames: 25, voice_frames: 12, background_frames: 8,
        power_ratio_db: [12, 10], clipped_samples: [0, 0], zero_frames: [reads === 1 && i === 0 ? 1 : 0, 0] },
      signal_trials: { neutral: done, other_neutral: reads === 1 && i === 22 ? faint : done, peak: done, hp100: done },
    }))
    await route.fulfill({ response, json })
  })
  await read.click()
  const guide = display.locator('.signal-guide')
  const summary = guide.locator('summary')
  const entry = guide.getByRole('button', { name: 'Pedidos y audios incompletos · 2 tramos' })
  const cards = display.getByRole('article')
  const step = display.locator('.signal-step')
  const point = step.locator('p')
  await expect(cards).toHaveCount(24)
  await expect(step).toHaveCount(0)
  const url = page.url()
  const extra = watchExtraRequests(page)
  await page.setViewportSize({ width: 375, height: 840 })
  await summary.press('Enter')
  await page.keyboard.press('Tab')
  await expect(entry).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(point).toBeFocused()
  await expect(point).toContainText('Tramo 2 · Pedidos y audios incompletos · 1 de 2')
  await expect(point).toContainText('Canal 1 activo · solo este canal alcanza 0,40 en el ensayo OWW')
  expect(await cards.nth(1).evaluate(el => el.previousElementSibling?.classList.contains('signal-step'))).toBe(true)
  await cards.nth(1).locator('.signal-trials > summary').press('Escape')
  await expect(point).toBeFocused()
  for (const box of [guide, step]) {
    await expect(box).not.toContainText(marker)
    await expect(box.locator('[id], a, input, audio, video, form')).toHaveCount(0)
    expect(await box.innerHTML()).not.toMatch(/9024|9002|data-index/)
  }
  for (const width of [1366, 375]) {
    await page.setViewportSize({ width, height: 840 })
    expect(await guide.or(step).evaluateAll(nodes => nodes.every(node =>
      [node, ...node.querySelectorAll('button, p, summary, span')].every(el => {
        const bounds = el.getBoundingClientRect()
        return bounds.left >= 0 && bounds.right <= innerWidth && el.scrollWidth <= el.clientWidth
      })))).toBe(true)
  }
  await page.keyboard.press('Tab')
  await expect(step.getByRole('button', { name: 'Siguiente' })).toBeFocused()
  await page.keyboard.press('Space')
  await expect(point).toBeFocused()
  await expect(point).toContainText('Tramo 24 · Pedidos y audios incompletos · 2 de 2')
  await expect(point).toContainText('Canal 0 alternativo · 80 ms o más en cero digital')
  await expect(step.getByRole('button', { name: 'Siguiente' })).toBeDisabled()
  await expect(cards).toHaveCount(24)
  await step.getByRole('button', { name: 'Anterior' }).press('Enter')
  await expect(point).toContainText('Tramo 2 ·')
  await step.getByRole('button', { name: 'Terminar recorrido' }).press('Enter')
  await expect(summary).toBeFocused()
  await expect(entry).toBeHidden()
  await expect(step).toHaveCount(0)
  await summary.press('Space')
  await entry.press('Enter')
  await expect(point).toBeFocused()
  expect(page.url()).toBe(url)
  expect(reads).toBe(1)
  expect(extra).toEqual([])
  await display.getByRole('button', { name: 'Ver los más recientes' }).click()
  await expect(display.locator('.signal-pairs > summary')).toContainText('Diferencias en 0 de 24')
  await expect(guide.or(step)).toHaveCount(0)
  await expect(cards).toHaveCount(24)
  expect(reads).toBe(2)
})

test('Compara 24 pares de textos sin mediciones OWW y navega a la última diferencia', async ({ page }) => {
  test.setTimeout(30_000)
  await startPrivate(page)
  await page.goto('/obs')
  const { read, display } = await openRoom(page)
  const phrase = 'Nexa, prendé la luz de prueba.'
  let reads = 0
  await page.route('**' + captures, async route => {
    if (route.request().postDataJSON()?.view !== 'private_review') return route.continue()
    reads++
    const response = await route.fetch()
    const json = await response.json()
    const row = json.snapshot.rows[0]
    delete row.evaluation.replay
    row.duration_ms = 2000
    row.evaluation.origin = 'ambiguous'
    row.channels = { live_channel: 0, frames: 25, voice_frames: 12, background_frames: 8,
      power_ratio_db: [12, 10], clipped_samples: [0, 0], zero_frames: [0, 0] }
    const done = { status: 'done', text: row.text, guess: row.evaluation.first }
    const changed = { status: 'done', text: phrase,
      guess: { named: true, intent: 'light_on', target: null, percent: null } }
    json.snapshot.rows = Array.from({ length: 24 }, (_, i) => ({
      ...row, index: 524 - i, older: false, signal_trials: {
        neutral: done, peak: i < 12 ? changed : done, hp100: done,
      },
    }))
    await route.fulfill({ response, json })
  })
  await read.click()
  const box = display.locator('details.text-pairs')
  const summary = box.locator(':scope > summary')
  const cards = display.getByRole('article')
  await expect(summary).toContainText('Diferencias en 12 de 24')
  await expect(cards).toHaveCount(24)
  await expect(display.locator('.signal-pairs, .signal-levels')).toHaveCount(0)
  const url = page.url()
  const extra = watchExtraRequests(page)
  await page.setViewportSize({ width: 375, height: 840 })
  await summary.press('Enter')
  await expect(box).toContainText('Textos distintos · 12 de 24')
  await expect(box).toContainText('Textos distintos · 0 de 24')
  await expect(box).not.toContainText(phrase)
  await expect(box.locator('audio, video, a, table, form, [id]')).toHaveCount(0)
  await page.keyboard.press('Tab')
  await expect(box.locator('.jumps > summary')).toBeFocused()
  await page.keyboard.press('Space')
  const jumps = box.getByRole('button')
  await expect(jumps).toHaveCount(12)
  await page.keyboard.press('Tab')
  await expect(jumps.first()).toBeFocused()
  await expect(jumps.first()).toHaveAccessibleName('Tramo 13 · Pico al 75 %')
  await expect(jumps.last()).toHaveAccessibleName('Tramo 24 · Pico al 75 %')
  for (const width of [1366, 375]) {
    await page.setViewportSize({ width, height: 840 })
    await expect(jumps.last()).toBeVisible()
    expect(await box.evaluate(node => {
      const parts = [node, ...node.querySelectorAll('summary, .pair, button, span')]
      return parts.every(el => {
        const bounds = el.getBoundingClientRect()
        return bounds.left >= 0 && bounds.right <= window.innerWidth && el.scrollWidth <= el.clientWidth
      })
    })).toBe(true)
  }
  await jumps.last().press('Enter')
  await expect(cards.last().locator('details.signal-trials[open] > summary')).toBeFocused()
  await expect(cards.last().getByText(phrase, { exact: true })).toBeVisible()
  await expect(cards).toHaveCount(24)
  await page.keyboard.press('Escape')
  await expect(summary).toBeFocused()
  await summary.press('Space')
  await expect(box.locator('button, .grid')).toHaveCount(0)
  await summary.click()
  await expect(box.locator('.jumps > summary')).toBeVisible()
  await display.getByRole('button', { name: 'Ocultar transcripciones' }).click()
  await expect(page.locator('.text-pairs, .signal-trials')).toHaveCount(0)
  await expect(page.getByText(phrase)).toHaveCount(0)
  expect(page.url()).toBe(url)
  expect(reads).toBe(1)
  expect(extra).toEqual([])
})

test('Separa la señal ambiental de los pedidos, sin ensayo, y la retira al pausar', async ({ page, context }) => {
  test.setTimeout(35_000)
  await startPrivate(page)
  await page.getByRole('button', { name: 'Casa', exact: true }).click()
  const reader = await context.newPage()
  await reader.goto('/obs')
  const { read, display } = await openRoom(reader)
  const phrase = 'Nexa, prendé la luz del hall.'
  const marker = 'Variante ambiental sintética.'
  let reads = 0
  await reader.route('**' + captures, async route => {
    if (route.request().postDataJSON()?.view !== 'private_review') return route.continue()
    expect(route.request().postDataJSON()?.ambient_signals).toBe(true)
    expect(route.request().postDataJSON()?.signal_windows).toBe(true)
    reads++
    const response = await route.fetch()
    expect(response.ok()).toBe(true)
    const json = await response.json()
    const row = json.snapshot.rows[0]
    const guess = { named: true, intent: 'light_on', target: 'hall', percent: null }
    const replay = { primary_peak: 0.99, probe_peak: 1, primary_ms: 80, probe_ms: 160 }
    const done = { status: 'done', text: phrase, guess, replay }
    const levels = { samples: 12800, peak_abs: 1000, rms_floor: 500, bias_abs: 0, zeros: 0,
      zero_run: 0, repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0 }
    const evaluation = { status: 'pending', text: null, changed: false, possible_miss: false,
      first: guess, second: null, third: null }
    const base = { room_id: row.room_id, at_ms: row.at_ms, expires_at: row.expires_at, duration_ms: 800,
      older: false, continues: false, interrupted: false, text: phrase, voice: null, alternative: null,
      changed: false, check: 'pending' }
    json.snapshot.rows = [
      { ...base, index: 302, kind: 'command', session: null, admitted: false, evaluation: { ...evaluation, origin: 'direct' },
        signal_trials: { neutral: done, peak: done, hp100: done } },
      { ...base, index: 301, kind: 'conversation', session: 301, admitted: null,
        evaluation: { ...evaluation, origin: 'ambient' },
        channels: { live_channel: 1, frames: 10, voice_frames: 6, background_frames: 2,
          power_ratio_db: [4, 8], clipped_samples: [0, 0], zero_frames: [0, 0] },
        signal_trials: { neutral: { ...done, levels }, peak: { ...done, text: marker, levels },
          hp100: { status: 'done', text: marker, guess } } },
    ]
    await route.fulfill({ response, json })
  })
  await read.click()
  const summary = display.locator('.ambient-signals > summary')
  await expect(summary).toHaveText('Conversaciones · 1 tramo con análisis de señal')
  await expect(display.locator('.signal-pairs > summary')).toContainText('Diferencias en 0 de 1')
  await expect(display.locator('.text-pairs')).toHaveCount(0)
  const url = reader.url()
  const extra = watchExtraRequests(reader)
  await reader.setViewportSize({ width: 375, height: 840 })
  await summary.press('Enter')
  const jump = display.getByRole('button', { name: 'Tramo 1 · Conversación' })
  await expect(jump).toBeVisible()
  await expect(display.locator('.ambient-signals')).not.toContainText(marker)
  await jump.press('Enter')
  const card = display.getByRole('article').first()
  const destination = card.locator('.signal-trials[open] > summary')
  await expect(destination).toBeFocused()
  await expect(card).toContainText('Audio ambiental · Sin simulación')
  await expect(card).toContainText('ni autoriza a actuar')
  await expect(card.locator('dt')).toHaveCount(3)
  await expect(card.locator('dt').first()).toHaveText('Canal 1 activo · Sin ajustes')
  await expect(card.getByText(marker, { exact: true }).first()).toBeVisible()
  await expect(card.locator('.outcome, input, a, audio, video, button, form')).toHaveCount(0)
  await expect(card).not.toContainText(/Ensayo|Casa ficticia|Admitido|Descartado/)
  await expect(display.getByRole('article').last().locator('.outcome')).toHaveCount(1)
  await reader.keyboard.press('Escape')
  await expect(summary).toBeFocused()
  const measurements = card.locator('.signal-levels')
  await measurements.locator(':scope > summary').press('Enter')
  await expect(measurements.locator('caption')).toContainText('800 ms · 12.800 muestras')
  await expect(measurements).toContainText('Sin medición')
  for (const width of [375, 1366]) {
    await reader.setViewportSize({ width, height: 840 })
    await expect(destination).toBeVisible()
    await expect(measurements.getByRole('table')).toBeVisible()
    expect(await card.evaluate(node => {
      const parts = [node, ...node.querySelectorAll('.signal-trials, .signal-levels, .signal-levels table, .signal-trials dd')]
      return parts.every(el => {
        const bounds = el.getBoundingClientRect()
        return bounds.left >= 0 && bounds.right <= innerWidth && el.scrollWidth <= el.clientWidth
      })
    })).toBe(true)
  }
  expect(reader.url()).toBe(url)
  expect(reads).toBe(1)
  expect(extra).toEqual([])
  await page.getByRole('button', { name: 'Pausar y borrar audios' }).click()
  await expect(display).toHaveCount(0, { timeout: 7_000 })
  await expect(reader.locator('.ambient-signals, .signal-levels, .signal-trials')).toHaveCount(0)
  await expect(reader.getByText(marker, { exact: true })).toHaveCount(0)
  expect(reads).toBe(1)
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
  await card.locator('summary').filter({ hasText: 'Comparar ajustes de señal' }).click()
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
