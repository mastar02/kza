import { test, expect, login, expectStatus } from './fixtures'

const assets = ['/api/home/model', '/api/home/plan']

test('El login público no solicita activos privados', async ({ page }) => {
  const requests: string[] = []
  page.on('request', request => requests.push(new URL(request.url()).pathname))
  await page.goto('/')
  await expect(page.getByLabel('Credencial de acceso')).toBeVisible()
  expect(requests).toContain('/api/admin/auth/whoami')
  expect(requests.filter(path => assets.includes(path))).toEqual([])
})

test('Los activos privados exigen sesión', async ({ page }) => {
  await page.goto('/')
  for (const path of assets) await expectStatus(page, path, 401)
})

test('Casa carga con cookie protegida y recursos privados sin caché', async ({ page, context }) => {
  const paths = ['/api/home/catalog', ...assets]
  const [responses] = await Promise.all([
    Promise.all(paths.map(path => page.waitForResponse(r => r.url().endsWith(path)))),
    login(page, 'HOME'),
  ])
  for (const response of responses) {
    expect(response.status(), response.url()).toBe(200)
    expect(response.headers()['cache-control'], response.url()).toMatch(/\bno-store\b/)
  }
  expect(await context.cookies()).toContainEqual(expect.objectContaining({
    name: 'kza_dashboard_token', httpOnly: true, sameSite: 'Strict',
  }))
  await expect(page.getByRole('heading', { name: 'Casa', exact: true })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Fixture light' })).toBeVisible()
})

for (const role of ['HOME', 'OPERATOR'] as const) {
  test('D1: ninguna sección NEXO enlaza a observabilidad para ' + role, async ({ page }) => {
    await login(page, role)
    const nav = page.getByRole('navigation', { name: 'Secciones del hogar' })
    const names = await nav.getByRole('button').allTextContents()
    expect(names).toContain('Casa')
    for (const name of names) {
      const tab = nav.getByRole('button', { name, exact: true })
      await tab.click()
      await expect(tab).toHaveAttribute('aria-current', 'page')
      const targets = await page.locator('[href], [formaction], [action]').evaluateAll(nodes =>
        nodes.map(node => node.getAttribute('href') || node.getAttribute('formaction') || node.getAttribute('action'))
          .filter(value => value && /^\/obs(?:\/|$)/.test(new URL(value, location.href).pathname)))
      expect(targets, name).toEqual([])
      for (const control of ['link', 'button'] as const) {
        await expect(page.getByRole(control, { name: /\bobs\b|observabilidad/i })).toHaveCount(0)
      }
    }
  })
}

test('Casa envía la acción tipada y muestra su recibo', async ({ page }) => {
  await login(page, 'HOME')
  const card = page.getByRole('article').filter({ has: page.getByRole('heading', { name: 'Fixture light' }) })
  const on = card.getByRole('button', { name: 'Encender' })
  await expect(on).toBeEnabled()
  const [receipt] = await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/api/home/actions') && r.request().method() === 'POST'),
    on.click(),
  ])
  const action = receipt.request().postDataJSON()
  expect(action).toMatchObject({ entity_id: 'light.fixture', operation: 'turn_on' })
  expect(receipt.ok()).toBe(true)
  expect(await receipt.json()).toMatchObject({ request_id: action.request_id, entity_id: action.entity_id, status: 'confirmed' })
  await expect(card.getByRole('status')).toHaveText('Confirmado por Home Assistant')
  await expect(page.getByRole('alert')).toHaveCount(0)
})

test('HOME queda fuera de administración y evaluación', async ({ page }) => {
  await login(page, 'HOME')
  for (const path of ['/api/admin/users', '/api/evaluation/grants', '/api/ha/actions']) await expectStatus(page, path, 403)
})

test('Cerrar sesión purga Casa y retira la cookie de sesión', async ({ page }) => {
  await login(page, 'HOME')
  const device = page.getByRole('heading', { name: 'Fixture light' })
  await expect(device).toBeVisible()
  await page.getByRole('button', { name: 'Cerrar sesión' }).click()
  await expect(page.getByLabel('Credencial de acceso')).toBeVisible()
  await expect(device).toHaveCount(0)
  await expect(page.getByRole('navigation', { name: 'Secciones del hogar' })).toHaveCount(0)
  await expectStatus(page, '/api/admin/auth/whoami', 401)
  expect((await page.context().cookies()).map(cookie => cookie.name)).not.toContain('kza_dashboard_token')
})

test('Casa controla brillo, clima y escenas sin confundir aceptación con confirmación', async ({ page }) => {
  await login(page, 'HOME')
  const card = (name: string) => page.getByRole('article').filter({ has: page.getByRole('heading', { name }) })
  const light = card('Fixture light')
  const climate = card('Fixture climate')
  const scene = card('Fixture scene')
  await expect(scene).toContainText('Nexa, activá la escena general fixture')
  for (const [parent, label, value, params] of [
    [light, 'Color de la luz', 'Amarillo', { entity_id: 'light.fixture', operation: 'rgb_color', rgb_color: [255, 255, 0] }],
    [light, 'Brillo (%)', '42', { entity_id: 'light.fixture', operation: 'brightness', brightness_pct: 42 }],
    [climate, 'Temperatura objetivo (°C)', '22.5', { entity_id: 'climate.fixture', operation: 'set_temperature', temperature: 22.5 }],
    [climate, 'Modo del aire', 'cool', { entity_id: 'climate.fixture', operation: 'set_hvac_mode', hvac_mode: 'cool' }],
    [scene, 'Activar escena', '', { entity_id: 'scene.fixture', operation: 'activate_scene' }],
  ] as const) {
    const form = parent.locator('form').filter({ hasText: label })
    if (params.operation === 'rgb_color') {
      await expect(form.getByLabel(label)).toHaveValue('')
      await expect(form.locator('select:invalid')).toHaveCount(1)
      let sent = false
      const observe = (event: import('@playwright/test').Request) => {
        if (event.url().endsWith('/api/home/actions') && event.method() === 'POST') sent = true
      }
      page.on('request', observe)
      await form.getByRole('button', { name: 'Aplicar' }).click()
      await expect(form.locator('select:invalid')).toHaveCount(1)
      page.off('request', observe)
      expect(sent).toBe(false)
      await form.getByLabel(label).selectOption(value)
    } else if (params.operation === 'set_hvac_mode') await form.getByLabel(label).selectOption(value)
    else if (value) await form.getByLabel(label).fill(value)
    const button = value ? form.getByRole('button', { name: 'Aplicar' }) : parent.getByRole('button', { name: label })
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url().endsWith('/api/home/actions') && r.request().method() === 'POST'),
      button.click(),
    ])
    expect(response.request().postDataJSON()).toMatchObject(params)
    expect(await response.json()).toMatchObject({ status: 'accepted', dispatch: 'accepted', effect: 'unknown' })
    await expect(parent.getByRole('status')).toContainText('Cambio sin verificar')
  }
})

test('El panel pausa los controles al perder acceso y se recupera sin reenviar acciones', async ({ page }) => {
  let blocked = true
  let posts = 0
  page.on('request', req => { if (req.url().endsWith('/api/home/actions') && req.method() === 'POST') posts++ })
  await page.route('**/api/home/catalog', async route => {
    const response = await route.fetch()
    const catalog = await response.json()
    if (blocked) Object.assign(catalog, { reason: 'forbidden', stale: true, observed_at: null, consecutive_failures: 8 })
    await route.fulfill({ response, json: catalog })
  })
  await login(page, 'HOME')
  await expect(page.getByText(/denegó el acceso \(403\)/)).toBeVisible()
  await expect(page.getByRole('button', { name: 'Encender' })).toBeDisabled()
  await expect(page.getByRole('button', { name: 'Activar escena' })).toBeDisabled()
  await expect(page.getByLabel('Modo del aire')).toBeDisabled()
  blocked = false
  await page.getByRole('button', { name: 'Actualizar', exact: true }).click()
  await expect(page.getByRole('button', { name: 'Encender' })).toBeEnabled()
  await expect(page.getByText(/denegó el acceso/)).toHaveCount(0)
  expect(posts).toBe(0)
})

test('Operación distingue micrófono congelado, salida de voz fallida y silencio intencional', async ({ page }) => {
  await page.route('**/api/home/microphones', route => route.fulfill({ json: {
    stale: true, command_subscribers: 0,
    microphones: [
      { room_name: 'Estudio', capture: { state: 'receiving', frame_age_ms: 48 }, playback: { state: 'degraded', failures: 2 },
        voice: { peak: { score: 0.257, threshold: 0.4, age_ms: 170 }, wake: { detected: 23, no_speech: 10, incomplete: 2, yielded: 1, selected: 10, recovered: 2, published: 9, dropped: 1 } } },
      { room_name: 'Sala', capture: { state: 'waiting', stale: true }, playback: { state: 'ok' } },
      { room_name: 'Cocina', capture: { state: 'muted' } },
    ],
  } }))
  await login(page, 'OPERATOR')
  const card = (name: string) => page.getByRole('article').filter({ has: page.getByRole('heading', { name }) })
  await expect(card('Estudio')).toContainText('Recibiendo audio')
  await expect(card('Estudio')).toContainText('Falló la última reproducción')
  await expect(card('Sala')).toContainText('Sin audio reciente')
  await expect(card('Sala')).toContainText('Última reproducción correcta')
  await expect(card('Cocina')).toContainText('Silenciado')
  await expect(page.getByRole('alert')).toContainText('El canal de voz no tiene receptores')
  await card('Estudio').getByText('Actividad de voz').click()
  await expect(card('Estudio')).toContainText('Pico ≈ 0,257')
  await expect(card('Estudio')).toContainText('Umbral ≈ 0,400')
  await expect(card('Estudio')).toContainText('Por debajo del umbral')
  await expect(card('Cocina').getByText('Pico de activación', { exact: false })).toHaveCount(0)
  await expect(card('Estudio').getByText('Sin habla').locator('..')).toContainText('10')
  await expect(card('Estudio').getByText('Recuperadas tras descarte de otra sala').locator('..')).toContainText('2')
  await expect(card('Estudio').getByText('Enviadas al canal de voz').locator('..')).toContainText('9')
  await expect(card('Estudio').getByText('Sin entregar').locator('..')).toContainText('1')
})

test('Una respuesta perdida se recupera por el mismo recibo sin repetir la orden', async ({ page }) => {
  let posts = 0
  let reads = 0
  let id = ''
  await page.route('**/api/home/actions*', async route => {
    const request = route.request()
    if (request.method() === 'POST') {
      posts++
      id = request.postDataJSON().request_id
      const response = await route.fetch()
      expect(response.ok()).toBe(true)
      await route.abort('failed')
    } else {
      reads++
      expect(new URL(request.url()).searchParams.get('request_id')).toBe(id)
      if (reads === 1) {
        await route.fulfill({ json: { request_id: id, entity_id: 'light.fixture', status: 'in_progress' } })
      } else await route.continue()
    }
  })
  await login(page, 'HOME')
  const card = page.getByRole('article').filter({ hasText: 'Fixture light' })
  const on = card.getByRole('button', { name: 'Encender' })
  await on.click()
  await expect(card.getByRole('button', { name: 'Consultar recibo' })).toBeVisible()
  await expect(on).toBeDisabled()
  await expect(card.getByRole('status')).toHaveText('Confirmado por Home Assistant')
  await expect(on).toBeEnabled()
  expect([posts, reads]).toEqual([1, 2])
})

test('Un recibo ausente permite volver a operar tras una revisión explícita sin repetir la orden', async ({ page }) => {
  let reads = 0
  const ids: string[] = []
  await page.route('**/api/home/actions*', async route => {
    const request = route.request()
    if (request.method() === 'POST') {
      ids.push(request.postDataJSON().request_id)
      if (ids.length === 1) await route.abort('failed')
      else await route.continue()
    } else {
      expect(new URL(request.url()).searchParams.get('request_id')).toBe(ids[0])
      reads++
      await route.fulfill({ status: 404, json: {} })
    }
  })
  await login(page, 'HOME')
  const card = page.getByRole('article').filter({ hasText: 'Fixture light' })
  const on = card.getByRole('button', { name: 'Encender' })
  const reviewed = card.getByRole('button', { name: 'Ya revisé el dispositivo' })
  await on.click()
  await expect(on).toBeDisabled()
  await expect(reviewed).toHaveCount(0)
  await expect(reviewed).toBeVisible({ timeout: 9000 })
  expect(reads).toBe(4)
  await expect(on).toBeDisabled()
  await reviewed.click()
  await expect(on).toBeEnabled()
  await expect(card).toContainText('La orden anterior sigue sin confirmar')
  expect(ids).toHaveLength(1)
  await on.click()
  await expect(card.getByRole('status')).toHaveText('Confirmado por Home Assistant')
  expect(ids).toHaveLength(2)
  expect(ids[1]).not.toBe(ids[0])
})

test('Una escena parcial permite revisar qué se verificó en cada dispositivo', async ({ page }) => {
  await page.route('**/api/home/actions', async route => {
    const request = route.request().postDataJSON()
    await route.fulfill({ json: { ...request, status: 'partial', effects: [
      { entity_id: 'light.sala', operation: 'turn_on', status: 'confirmed' },
      { entity_id: 'light.mesa', operation: 'turn_off', status: 'not_sent', reason: 'Unavailable' },
      { entity_id: 'light.techo', operation: 'turn_off', status: 'not_sent', reason: 'PriorFailure' },
    ] } })
  })
  await login(page, 'HOME')
  const scene = page.getByRole('article').filter({ hasText: 'Fixture scene' })
  await scene.getByRole('button', { name: 'Activar escena' }).click()
  await expect(scene.getByRole('status')).toContainText('Orden incompleta')
  await scene.getByText('Resultado por dispositivo').click()
  await expect(scene.getByText('light.sala · Encender · Confirmado por Home Assistant')).toBeVisible()
  await expect(scene.getByText('light.mesa · Apagar · El dispositivo no está disponible.')).toBeVisible()
  await expect(scene.getByText('light.techo · Apagar · No se envió por un fallo anterior.')).toBeVisible()
})

test('Casa controla luces y Cosmos en un solo pedido y detalla el resultado parcial', async ({ page }) => {
  const orders: string[] = []
  await page.route('**/api/home/catalog', async route => {
    const response = await route.fetch()
    const data = await response.json()
    const id = 'nexa_room.fixture'
    data.rooms[0].entity_ids.push(id)
    data.entities.push({ ...data.entities[0], entity_id: id, domain: 'nexa_room',
      name: 'Sala · Luces y Cosmos', capabilities: ['turn_on', 'turn_off'], state: 'mixed',
      voice_example: 'Nexa, prendé el living' })
    await route.fulfill({ response, json: data })
  })
  await page.route('**/api/home/actions', async route => {
    const req = route.request().postDataJSON()
    expect(req.entity_id).toBe('nexa_room.fixture')
    orders.push(req.operation)
    const on = req.operation === 'turn_on'
    await route.fulfill({ json: { ...req, status: on ? 'confirmed' : 'partial', effects: [
      { entity_id: on ? 'light.fixture' : 'switch.fixture', operation: req.operation, status: 'confirmed' },
      { entity_id: on ? 'switch.fixture' : 'light.fixture', operation: req.operation, status: on ? 'confirmed' : 'not_sent',
        reason: on ? '' : 'Unavailable' },
    ] } })
  })
  await login(page, 'HOME')
  const card = page.getByRole('article').filter({ hasText: 'Sala · Luces y Cosmos' })
  await expect(card).toContainText('Estado mixto')
  await expect(card).toContainText('Nexa, prendé el living')
  await card.getByRole('button', { name: 'Encender conjunto' }).click()
  await expect(card.getByRole('status')).toHaveText('Confirmado por Home Assistant')
  await card.getByRole('button', { name: 'Apagar conjunto' }).click()
  await expect(card.getByRole('status')).toContainText('Orden incompleta')
  await card.getByText('Resultado por dispositivo').click()
  await expect(card.getByText('light.fixture · Apagar · El dispositivo no está disponible.')).toBeVisible()
  expect(orders).toEqual(['turn_on', 'turn_off'])
})
