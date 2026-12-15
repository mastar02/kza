import { afterEach, describe, expect, it } from 'vitest'
import { audioStatus, canControl, catalogFrom, catalogNotice, commandFor, readReceipt, receiptLabel, submitAction } from '../src/lib/home'
import { Session } from '../src/lib/session'
import { devices, identity, json, transport } from './helpers'

const sessions: Session[] = []
afterEach(() => { for (const session of sessions.splice(0)) session.dispose() })

describe('typed home operations', () => {
  it('explains unsupported settings without suggesting a rounded or repeated command', () => {
    expect(receiptLabel({ status: 'failed', reason: 'Capability(WholeDegreesRequired)' }))
      .toBe('No se envió la orden. Usá grados enteros para este aire.')
    expect(receiptLabel({ status: 'failed', reason: 'Capability(Unsupported)' }))
      .toContain('admita ese ajuste')
    expect(receiptLabel({ status: 'uncertain', reason: 'Capability(WholeDegreesRequired)' }))
      .not.toContain('grados enteros')
  })

  it('negates actions without a grant, capability, or current observation', async () => {
    const fetcher = transport(() => identity(['home:read'])())
    const session = new Session(fetcher)
    sessions.push(session)
    await session.start()
    const catalog = catalogFrom(devices())
    const entity = catalog.entities[0]!
    expect(canControl(session, catalog, entity, 'turn_on')).toBe(false)
    await expect(submitAction(session, catalog, entity, { operation: 'turn_on' }, 'test-id')).rejects.toMatchObject({ status: 403 })
    expect(fetcher.mock.calls.map(([url]) => url)).toEqual(['/api/admin/auth/whoami'])
  })

  it('limits reviewed room lighting to binary controls with current observations of both effects', async () => {
    const session = new Session(transport(() => identity(['home:read', 'home:control'])()))
    sessions.push(session)
    await session.start()
    const data = devices()
    Object.assign(data.entities[0]!, {
      entity_id: 'nexa_room.laboratory', domain: 'nexa_room', state: 'mixed',
      capabilities: ['turn_on', 'turn_off', 'brightness', 'activate_scene'],
    })
    const catalog = catalogFrom(data)
    const room = catalog.entities[0]!
    expect(room.capabilities).toEqual(['turn_on', 'turn_off'])
    expect(canControl(session, catalog, room, 'turn_on')).toBe(true)
    expect(commandFor(room, 'turn_off')).toEqual({ operation: 'turn_off' })
    expect(commandFor(room, 'brightness', '80')).toBeNull()
    for (const patch of [{ available: false }, { state: 'unknown' }, { state: 'unavailable' }]) {
      expect(canControl(session, catalog, { ...room, ...patch }, 'turn_on')).toBe(false)
    }
  })

  it('offers a deliberate color choice only on compatible lights and sends exact channels once', async () => {
    const receipt = { request_id: 'color-id', entity_id: 'light.fixture', status: 'confirmed' }
    const fetcher = transport(path => path === '/api/admin/auth/whoami'
      ? identity(['home:read', 'home:control'])() : json(receipt))
    const session = new Session(fetcher)
    sessions.push(session)
    await session.start()
    const data = devices()
    expect(commandFor(catalogFrom(data).entities[0]!, 'rgb_color', 'Amarillo')).toBeNull()
    Object.assign(data.entities[0]!, { capabilities: ['rgb_color', 'color_temp_kelvin'] })
    const catalog = catalogFrom(data)
    const entity = catalog.entities[0]!
    for (const raw of [undefined, '', '2700', 'Negro', 'toString', '255,255,0']) {
      expect(commandFor(entity, 'rgb_color', raw)).toBeNull()
    }
    const command = commandFor(entity, 'rgb_color', 'Amarillo')
    expect(command).toEqual({ operation: 'rgb_color', rgb_color: [255, 255, 0] })
    expect(commandFor({ ...entity, domain: 'switch' }, 'rgb_color', 'Amarillo')).toBeNull()
    await expect(submitAction(session, catalog, entity, { operation: 'rgb_color', rgb_color: [0, 0, 0] })).rejects.toThrow()
    expect(await submitAction(session, catalog, entity, command!, 'color-id')).toEqual(receipt)
    expect(fetcher.mock.calls).toHaveLength(2)
    expect(JSON.parse(String(fetcher.mock.calls[1]![1]?.body))).toEqual({
      entity_id: 'light.fixture', request_id: 'color-id', operation: 'rgb_color', rgb_color: [255, 255, 0],
    })
  })

  it('admits only the declared parameters and confirms the original receipt', async () => {
    const home = identity(['home:read', 'home:control'])
    const receipt = { request_id: 'test-id', entity_id: 'light.fixture', status: 'confirmed' } as const
    const fetcher = transport((path, init) => {
      if (path === '/api/admin/auth/whoami') return home()
      if (init.method === 'POST') {
        expect(path).toBe('/api/home/actions')
        expect(JSON.parse(String(init.body))).toEqual({
          entity_id: 'light.fixture', operation: 'brightness', brightness_pct: 40, request_id: 'test-id',
        })
        return json({ ...receipt, request_id: 'wrong-id' })
      }
      expect(path).toBe('/api/home/actions?request_id=test-id')
      return json(receipt)
    })
    const session = new Session(fetcher)
    sessions.push(session)
    await session.start()
    const catalog = catalogFrom(devices())
    const entity = catalog.entities[0]!
    expect(entity.capabilities).not.toContain('restart')
    expect(canControl(session, catalog, entity, 'brightness', Date.now() + 7000)).toBe(false)
    expect(canControl(session, catalog, entity, 'activate_scene')).toBe(false)
    for (const value of ['', '5', '81', '40.5', 'Infinity']) expect(commandFor(entity, 'brightness', value)).toBeNull()
    const command = commandFor(entity, 'brightness', '40')
    expect(command).toEqual({ operation: 'brightness', brightness_pct: 40 })
    const withExtraFields = { ...command!, role: 'operator', request_id: 'other' }
    expect(await submitAction(session, catalog, entity, withExtraFields, 'test-id')).toEqual(receipt)
    expect(await readReceipt(session, receipt)).toEqual(receipt)
    expect(fetcher.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(1)
  })

  it('blocks denied, expired and missing snapshots even when cached entities still look valid', async () => {
    const fetcher = transport(identity(['home:read', 'home:control']))
    const session = new Session(fetcher)
    sessions.push(session)
    await session.start()
    for (const reason of ['forbidden', 'unauthorized', 'credentials_paused', 'starting', 'disabled']) {
      const catalog = catalogFrom({ ...devices(), reason, consecutive_failures: 4, snapshot_age_ms: null })
      expect(canControl(session, catalog, catalog.entities[0]!, 'turn_on')).toBe(false)
      expect(catalogNotice(catalog, Date.now())).toContain('Home Assistant')
      expect(catalog.consecutiveFailures).toBe(4)
    }
    const now = Date.now()
    const catalog = catalogFrom({ ...devices(), reason: 'transport',
      observation: { state: 'fresh', observed_at: now / 1000, expires_at: now / 1000 + 1 } })
    expect(canControl(session, catalog, catalog.entities[0]!, 'turn_on', now)).toBe(true)
    expect(canControl(session, catalog, catalog.entities[0]!, 'turn_on', now + 1000)).toBe(false)
    expect(catalogNotice(catalog, now + 1000)).toContain('pausados')
    expect(fetcher).toHaveBeenCalledTimes(1)
  })

  it('reports acceptance, failure and partial completion without replay', async () => {
    const expected = { request_id: 'test-id', entity_id: 'light.fixture' }
    const statuses = ['accepted', 'partial', 'failed']
    const fetcher = transport((path) => path === '/api/admin/auth/whoami'
      ? identity(['home:read', 'home:control'])()
      : json({ ...expected, status: statuses.shift(), reason: 'AccessDenied' }))
    const session = new Session(fetcher)
    sessions.push(session)
    await session.start()
    const catalog = catalogFrom(devices())
    const receipt = await submitAction(session, catalog, catalog.entities[0]!, { operation: 'turn_on' }, 'test-id')
    expect(receipt.status).toBe('accepted')
    expect(receiptLabel(receipt)).toContain('sin verificar')
    expect(receiptLabel(await readReceipt(session, receipt))).toContain('incompleta')
    expect(receiptLabel(await readReceipt(session, receipt))).toContain('denegó')
    expect(fetcher.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(1)
  })

  it('keeps output faults separate from capture staleness and intentional mute', () => {
    const row = { capture: { state: 'receiving', frame_age_ms: 47 }, playback: { state: 'degraded', failures: 2 } }
    expect(audioStatus(row)).toMatchObject({ inputFault: false, outputFault: true, age: '47 ms', failures: 2 })
    expect(audioStatus(row, true)).toMatchObject({ input: 'Lectura vencida', output: 'Lectura vencida', age: null })
    expect(audioStatus({ capture: { state: 'muted', stale: true } })).toMatchObject({ input: 'Silenciado', inputFault: false })
    expect(audioStatus({ capture: { state: 'receiving', stale: true } })).toMatchObject({ inputFault: true, outputFault: false })
  })

  it('separates wake score from trigger counts and compares before rounding', () => {
    const capture = { state: 'receiving', stale: false }
    const peak = { score: 0.257, threshold: 0.4, age_ms: 4000 }
    const row = { capture, voice: { peak } }
    expect(audioStatus(row, false, 10999).peak).toMatchObject({
      scoreText: '0,257', thresholdText: '0,400', reached: false,
    })
    expect(audioStatus(row).activity).toHaveLength(0)
    expect(audioStatus(row, false, 11000).peak).toBeNull()
    expect(audioStatus(row, true).peak).toBeNull()
    expect(audioStatus(row, false, -1).peak).toBeNull()
    expect(audioStatus(row, false, Number.NaN).peak).toBeNull()
    for (const state of ['waiting', 'recovering', 'offline', 'muted']) {
      expect(audioStatus({ ...row, capture: { state } }).peak).toBeNull()
    }
    expect(audioStatus({ ...row, capture: { ...capture, stale: true } }).peak).toBeNull()
    for (const score of [0, 0.39999, 0.4, 0.42, 1]) {
      expect(audioStatus({ capture, voice: { peak: { ...peak, score } } }).peak?.reached).toBe(score >= 0.4)
    }
    for (const invalid of [{ score: -1 }, { score: 1.2 }, { score: '0.7' }, { threshold: 0 },
      { threshold: 1.2 }, { threshold: NaN }, { age_ms: -1 }, { age_ms: 0.7 }, { age_ms: 15_000 }]) {
      expect(audioStatus({ capture, voice: { peak: { ...peak, ...invalid } } }).peak).toBeNull()
    }
    expect(audioStatus({ capture }).peak).toBeNull()
  })

  it('keeps pre-trigger audio frames separate from lost commands and hides invalid readings', () => {
    const row = { voice: { wake: { detected: 3, dropped: 1, guard_blocked_frames: 17, playback_blocked_frames: 0 } } }
    const mic = audioStatus(row)
    expect(mic.activity.map(item => [item.count, item.lost])).toEqual([[3, false], [1, true]])
    expect(mic.blockedFrames.map(item => [item.count, item.lost])).toEqual([[17, false], [0, false]])
    expect(audioStatus(row, true).blockedFrames).toEqual([])
    expect(audioStatus({ voice: { wake: { guard_blocked_frames: -1, playback_blocked_frames: 0.5 } } }).blockedFrames).toEqual([])
    expect(audioStatus({ voice: { wake: { detected: 2 } } }).blockedFrames).toEqual([])
  })

  it('extracts HA attributes and room defaults from catalog', () => {
    const catalog = catalogFrom({
      rooms: [{
        room_id: 'living', name: 'Living', entity_ids: ['light.living'],
        current_temperature: 23.5, current_humidity: 45, default_light: 'light.living', default_climate: null,
      }],
      entities: [{
        entity_id: 'light.living', domain: 'light', name: 'Luz Living', state: 'on', available: true,
        brightness_pct: 65, color_temp_kelvin: 3200,
        capabilities: ['turn_on', 'turn_off', 'brightness'], control_limits: { brightness_min: 0, brightness_max: 100 },
      }],
      observed_at: Date.now() / 1000 - 0.1,
      stale: false,
      observation: { state: 'fresh', observed_at: Date.now() / 1000 - 0.1, expires_at: Date.now() / 1000 + 30 },
    })
    expect(catalog.rooms[0]?.humidity).toBe(45)
    expect(catalog.entities[0]?.brightnessPct).toBe(65)
    expect(catalog.entities[0]?.colorTempKelvin).toBe(3200)
  })
})
