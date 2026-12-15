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
