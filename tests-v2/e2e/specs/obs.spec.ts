import { test, expect, login, expectStatus } from './fixtures'

test('EVALUATOR abre evaluación y queda fuera de Casa y administración', async ({ page }) => {
  await login(page, 'EVALUATOR', '/obs')
  await page.getByRole('button', { name: 'Evaluación' }).click()
  await expect(page.getByRole('heading', { name: 'Evaluación' })).toBeVisible()
  await expectStatus(page, '/api/evaluation/grants', 200)
  for (const path of ['/api/home/model', '/api/admin/users']) await expectStatus(page, path, 403)
})

test('OPERATOR negocia WS v3 y accede a diagnóstico y captura', async ({ page }) => {
  const frames: string[] = []
  page.on('websocket', socket => {
    if (new URL(socket.url()).pathname !== '/ws/live') return
    socket.on('framesent', ({ payload }) => {
      const frame = JSON.parse(String(payload))
      frames.push('send:' + frame.type + (frame.type === 'live_hello' ? ':' + frame.version : ''))
    })
    socket.on('framereceived', ({ payload }) => frames.push('receive:' + JSON.parse(String(payload)).type))
  })
  await login(page, 'OPERATOR', '/obs')
  await expect(page.getByRole('status')).toHaveText('Conectado')
  expect(frames.slice(0, 4)).toEqual(['send:live_hello:3', 'receive:live_reset', 'send:live_reset_ack', 'receive:rest_ready'])
  await expect(page.getByRole('heading', { name: 'En vivo' })).toBeVisible()
  await page.getByRole('button', { name: 'Diagnóstico' }).click()
  await expect(page.getByRole('heading', { name: 'Diagnóstico' })).toBeVisible()
  await page.getByRole('button', { name: 'Captura' }).click()
  await expect(page.getByRole('button', { name: 'Pausar captura global' })).toBeVisible()
})

test('Revocar la sesión activa cierra WS con 1008 y purga el panel', async ({ page }) => {
  // Observe the native close event without handling frames or replacing the transport.
  await page.addInitScript(() => {
    window.WebSocket = new Proxy(window.WebSocket, {
      construct(target, args) {
        const socket: WebSocket = Reflect.construct(target, args)
        if (new URL(socket.url).pathname === '/ws/live') {
          socket.addEventListener('close', event => {
            Reflect.set(window, 'liveCloseCode', event.code)
          })
        }
        return socket
      },
    })
  })
  await login(page, 'OPERATOR', '/obs')
  await expect(page.getByRole('status')).toHaveText('Conectado')
  const response = await page.evaluate(async () =>
    (await fetch('/api/admin/auth/logout', { method: 'POST' })).status)
  expect(response).toBeGreaterThanOrEqual(200)
  expect(response).toBeLessThan(300)
  await expect.poll(() => page.evaluate(() => Reflect.get(window, 'liveCloseCode')), { timeout: 3000 }).toBe(1008)
  await expect(page.getByLabel('Credencial de acceso')).toBeVisible({ timeout: 1000 })
  await expect(page.getByRole('heading', { name: 'Conversaciones' })).toHaveCount(0)
  await expectStatus(page, '/api/admin/auth/whoami', 401)
})

test('Las rutas retiradas y la documentación OpenAPI devuelven 404', async ({ page }) => {
  await login(page, 'OPERATOR', '/obs')
  for (const path of ['/openapi.json', '/docs', '/redoc', '/api/metrics',
    '/api/subsystems', '/api/failures', '/api/presence']) {
    await expectStatus(page, path, 404)
  }
})

test('Operación puede revisar en diagnóstico una orden enviada desde Casa', async ({ page }) => {
  await login(page, 'OPERATOR')
  await page.getByRole('button', { name: 'Encender' }).click()
  await expect(page.getByText('Confirmado por Home Assistant')).toBeVisible()
  await page.goto('/obs')
  await page.getByRole('button', { name: 'Diagnóstico' }).click()
  await page.getByRole('button', { name: 'Acciones recientes' }).click()
  const last = page.getByRole('article').filter({ hasText: 'light.fixture' }).first()
  await expect(last).toContainText('Encender')
  await expect(last).toContainText('Confirmado por Home Assistant')
  await expect(last).toContainText('Hora local')
})

test('En vivo conserva 50 turnos y distingue la orden verificada de una respuesta sin audio', async ({ page }) => {
  let deliver: (() => void) | undefined
  let recorded = false
  await page.routeWebSocket('**/ws/live', socket => {
    socket.connectToServer()
    deliver = () => socket.send(JSON.stringify({
      type: 'turn', event_id: crypto.randomUUID(), expires_at: Math.floor(Date.now() / 1000) + 120,
      payload: { status: 'action_recorded', zone: 'Sala' },
      receipt: { ticket: crypto.randomUUID(), nonce: crypto.randomUUID() },
    }))
  })
  await page.route('**/api/conversations*', async route => {
    // Preserve the server's real connection and receipt across the two reads.
    const response = await route.fetch()
    const data = await response.json()
    data.snapshot.rows[0].tts = 'Luz encendida en la sala.'
    if (recorded) data.snapshot.rows[0].routing.actions = [
      { entity_id: 'light.sala', operation: 'turn_on', status: 'confirmed' },
    ]
    await route.fulfill({ response, json: data })
  })
  await login(page, 'OPERATOR', '/obs')
  await expect(page.getByText(/^Pedido de prueba /)).toHaveCount(50)
  const turn = page.getByRole('article').filter({ hasText: 'Pedido de prueba 0' })
  await expect(turn).toContainText('No se confirmó la reproducción')
  await expect(turn).toContainText('Nexa respondió · Luz encendida en la sala.')
  await expect(page.getByText(/Podés leer las respuestas sin parlantes/)).toBeVisible()
  await expect(turn).not.toContainText('light.sala')
  recorded = true
  if (!deliver) throw new Error('Falta la conexión en vivo')
  deliver()
  await expect(turn).toContainText('light.sala · Encender · Confirmado por Home Assistant')
  await expect(turn).toContainText('No se confirmó la reproducción')
})

test('En vivo muestra el pedido de aclaración sin agregarlo a conversaciones', async ({ page }) => {
  const prompt = 'Repetí mi nombre y el pedido con la habitación.'
  let deliver: (() => void) | undefined
  await page.routeWebSocket('**/ws/live', socket => {
    socket.connectToServer()
    deliver = () => socket.send(JSON.stringify({
      type: 'tts', event_id: crypto.randomUUID(), expires_at: Math.floor(Date.now() / 1000) + 120,
      payload: { status: 'completed', zone: 'Sala', text: prompt },
      receipt: { ticket: crypto.randomUUID(), nonce: crypto.randomUUID() },
    }))
  })
  await login(page, 'OPERATOR', '/obs')
  await expect(page.getByText(/^Pedido de prueba /)).toHaveCount(50)
  if (!deliver) throw new Error('Falta la conexión en vivo')
  const turn = page.getByRole('article').filter({ hasText: 'Pedido de prueba 0' })
  const refreshed = page.waitForResponse('**/api/conversations*')
  deliver()
  await refreshed
  await expect(page.getByText(prompt)).toBeVisible()
  await expect(page.getByText('Salida de audio finalizada')).toBeVisible()
  await expect(turn).not.toContainText(prompt)
  await expect(turn).toContainText('No se confirmó la reproducción')
})

test('Sistema separa conexión de voz, admisión, acceso a HA y fallos del parlante', async ({ page }) => {
  await page.route('**/api/system/daemons', route => route.fulfill({ json: { daemons: {
    brain: { service: 'nexa-brain', state: 'degraded', detail: 'ha=forbidden; voice_stream=connected; voice_admitted=6; unverified_wake=12; queue_full=0' },
    audio: { service: 'nexa-audiod', state: 'degraded', detail: 'room playback unavailable; stale_rooms=0; playback_degraded_rooms=1' },
  } } }))
  await login(page, 'OPERATOR', '/obs')
  await page.getByRole('button', { name: 'Sistema', exact: true }).click()
  await page.getByRole('button', { name: 'Daemons y ML' }).click()
  const brain = page.getByRole('article').filter({ hasText: 'nexa-brain' })
  const audio = page.getByRole('article').filter({ hasText: 'nexa-audiod' })
  await expect(brain.getByText('Acceso denegado (403)', { exact: true })).toBeVisible()
  await expect(brain.getByText('Conectado', { exact: true })).toBeVisible()
  await expect(brain.locator('dl > div').filter({ hasText: 'Turnos admitidos' }).locator('dd')).toHaveText('6')
  await expect(brain.locator('dl > div').filter({ hasText: 'Activaciones sin verificar' }).locator('dd')).toHaveText('12')
  await expect(audio.locator('dl > div').filter({ hasText: 'Salas sin tramas recientes' }).locator('dd')).toHaveText('0')
  await expect(audio.locator('dl > div').filter({ hasText: 'Salas con fallos de salida' }).locator('dd')).toHaveText('1')
})

test('Voces analiza una sola sala sin identificar ni leer texto al abrir', async ({ page }) => {
  const queries: unknown[] = []
  const previews: URL[] = []
  page.on('request', request => {
    const url = new URL(request.url())
    if (url.pathname === '/api/voices/captures/query' && request.postDataJSON()?.view) {
      queries.push(request.postDataJSON())
    }
    if (/^\/api\/voices\/captures\/[^/]+\/transcript$/.test(url.pathname)) previews.push(url)
  })
  await login(page, 'OPERATOR', '/obs')
  await page.getByRole('button', { name: 'Voces', exact: true }).click()
  await page.getByRole('button', { name: 'Analizar conversaciones' }).click()
  const room = page.getByLabel('Sala para analizar')
  const submit = page.getByRole('button', { name: 'Consultar grupos' })
  await expect(submit).toBeDisabled()
  await room.selectOption('test-room')
  expect(queries).toEqual([])
  await submit.click()
  await expect(page.getByRole('heading', { name: 'Grupo 1' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Grupo 2' })).toBeVisible()
  expect(queries).toEqual([{ view: 'analysis', room_id: 'test-room', limit: 50 }])
  await expect(page.getByText('Patrón 1 repetido en este grupo')).toHaveCount(2)
  await expect(page.getByText('Sin repetición en este grupo')).toHaveCount(1)
  await expect(page.getByText('Sin patrón disponible', { exact: true })).toHaveCount(1)
  await expect(page.getByRole('checkbox')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Consultar audio' })).toHaveCount(0)
  expect(previews).toHaveLength(0)
  await page.getByRole('button', { name: 'Leer', exact: true }).first().click()
  await expect(page.getByText('Luz luz luz…')).toBeVisible()
  await expect(page.getByText('Repetición interna')).toBeVisible()
  await expect(page.getByText('Posible final incompleto')).toBeVisible()
  expect(previews).toHaveLength(1)
  expect(previews[0]?.searchParams.get('room_id')).toBe('test-room')
  expect(previews[0]?.searchParams.get('view')).toBe('analysis')
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
  await page.getByRole('button', { name: 'Limpiar vista' }).click()
  await expect(page.getByText('Luz luz luz…')).toHaveCount(0)
  await expect(page.getByRole('heading', { name: 'Grupo 1' })).toHaveCount(0)
  await expect(submit).toBeDisabled()
  await room.selectOption('test-room')
  await submit.click()
  await expect(page.getByRole('heading', { name: 'Grupo 2' })).toBeVisible()
  await page.getByRole('button', { name: 'Volver a perfiles' }).click()
  await expect(page.getByRole('heading', { name: 'Capturas vigentes' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Grupo 2' })).toHaveCount(0)
  expect(previews).toHaveLength(1)
})

test('Una vista de voz oculta cancela el texto y retira los grupos', async ({ page }) => {
  let resume: (() => void) | undefined
  let requested = false
  await page.route('**/api/voices/captures/*/transcript?*', async route => {
    const response = await route.fetch()
    requested = true
    await new Promise<void>(resolve => { resume = resolve })
    await route.fulfill({ response }).catch(() => {})
  })
  await login(page, 'OPERATOR', '/obs')
  await page.getByRole('button', { name: 'Voces', exact: true }).click()
  await page.getByRole('button', { name: 'Analizar conversaciones' }).click()
  const room = page.getByLabel('Sala para analizar')
  await room.selectOption('test-room')
  await page.getByRole('button', { name: 'Consultar grupos' }).click()
  await page.getByRole('button', { name: 'Leer', exact: true }).first().click()
  try {
    await expect.poll(() => requested).toBe(true)
    await page.evaluate(() => {
      Object.defineProperty(document, 'hidden', { value: true, configurable: true })
      document.dispatchEvent(new Event('visibilitychange'))
    })
  } finally { resume?.() }
  await expect(room).toHaveValue('')
  await expect(page.getByRole('heading', { name: 'Grupo 1' })).toHaveCount(0)
  await page.evaluate(() => {
    Reflect.deleteProperty(document, 'hidden')
    document.dispatchEvent(new Event('visibilitychange'))
  })
  await expect(page.getByRole('button', { name: 'Volver a perfiles' })).toBeEnabled()
  await expect(room.locator('option')).toHaveCount(1)
  await page.getByRole('button', { name: 'Buscar salas', exact: true }).click()
  await expect(room.locator('option')).toHaveCount(2)
  await expect(room).toHaveValue('')
  await expect(page.getByRole('button', { name: 'Consultar grupos' })).toBeDisabled()
  await expect(page.getByText('Luz luz luz…')).toHaveCount(0)
  await expect(page.getByText('Patrón 1 repetido en este grupo')).toHaveCount(0)
})
