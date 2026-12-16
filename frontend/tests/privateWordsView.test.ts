import { mount, tick, unmount } from 'svelte'
import { fromStore, writable } from 'svelte/store'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { privatePage, type PrivatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import VoiceReview from '../src/shared/VoiceReview.svelte'
import { Session } from '../src/lib/session'
import { clickButton, identity, json, transport } from './helpers'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'
import incomplete from './privateIncomplete.json'

const original = 'Nexa, apagá la luz. MarcaSintética.'
const repeated = 'Dijo «Nexa, no apagues la luz del escritorio»'
const active = { ...sample.signal_trials.neutral, text: original }
const complete = {
  ...sample, text: original, alternative: repeated, check: 'done', changed: true, channels: wire.channels,
  evaluation: { ...sample.evaluation, status: 'done', text: original, second: active.guess, third: active.guess },
  signal_trials: {
    neutral: active, other_neutral: { ...active, text: 'Nexa, prendé el escritorio' },
    peak: { ...active, text: 'Nexa, Nexa, no enciendas ni apagues la luz' },
    hp100: { ...active, text: '¿Qué hora es?' },
  },
}
const page = (...rows: object[]) =>
  privatePage(rows.map((row, index) => ({ ...row, index: 820 + index })).reverse(), 'fixture', 'test-revision', 0)
const cleanup: (() => Promise<void>)[] = []
afterEach(async () => {
  for (const clean of cleanup.splice(0)) await clean()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

function render(initial: PrivatePage) {
  const target = document.createElement('div')
  document.body.append(target)
  const input = writable(initial)
  const current = fromStore(input)
  const load = vi.fn()
  const view = mount(PrivateTranscripts, {
    target, props: { get page() { return current.current }, busy: false, load, close() {} },
  })
  cleanup.push(async () => {
    await unmount(view)
    expect(target.textContent).toBe('')
    target.remove()
  })
  return { target, input, load }
}

async function open(target: HTMLElement) {
  const detail = target.querySelector<HTMLDetailsElement>('details.private-words')!
  const title = detail.querySelector('summary')!
  expect(detail.open).toBe(false)
  expect(detail.querySelector('table, p')).toBeNull()
  title.focus()
  expect(document.activeElement).toBe(title)
  title.click()
  await vi.waitFor(() => expect(detail.querySelector('table')).not.toBeNull())
  return { detail, title }
}

describe('private lexical comparison', () => {
  it.each([0, 1])('compares seven actual readings for channel %i without copying a transcript', async live => {
    const { target, load } = render(page({ ...complete, channels: { ...wire.channels, live_channel: live } }))
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const url = location.href
    expect(target.querySelectorAll('details.private-words')).toHaveLength(1)
    const { detail, title } = await open(target)
    expect(title.textContent).toContain('7 lecturas')
    expect(detail.querySelector('table')?.getAttribute('aria-label')).toContain('Palabras por lectura')
    expect([...detail.querySelectorAll('th[scope="col"]')].map(h => h.textContent))
      .toEqual(['Lectura', 'Nexa', 'Verbos y negación', 'Luz o sala'])
    expect([...detail.querySelectorAll('th[scope="row"]')].map(h => h.textContent))
      .toEqual(['Original', 'Segunda', 'Tercera', 'Activo · ' + live, 'Otro · ' + (1 - live), 'Pico', 'Pasaaltos'])
    const rows = [...detail.querySelectorAll('tbody tr')].map(tr =>
      [...tr.querySelectorAll('td')].map(td => td.textContent?.trim()))
    expect(rows[0]).toEqual(['Inicio', 'Apagar', 'Luz'])
    expect(rows[1]?.[0]).toBe('Luego')
    expect(rows[1]?.[1]).toContain('«no»')
    expect(rows[1]?.[2]).toBe('Luz · Escritorio')
    expect(rows[2]).toEqual(rows[0])
    expect(rows[3]).toEqual(rows[0])
    expect(rows[4]).toEqual(['Inicio', 'Prender', 'Escritorio'])
    expect(rows[5]?.[0]).toContain('2 veces')
    expect(rows[5]?.[1]).toContain('Ambos sentidos')
    expect(rows[5]?.[1]).toContain('«no» · «ni»')
    expect(rows[6]).toEqual(['—', '—', '—'])
    expect(detail.textContent).toContain('no hubo coincidencias con este vocabulario limitado')
    expect(detail.textContent).toContain('Las citas también cuentan')
    expect(detail.innerHTML).not.toMatch(/MarcaSintética|fixture|test-revision|apagues|hora es|820|data-index/)
    expect(detail.querySelector('button, input, a, form, audio, video, [hidden], [id], [title]')).toBeNull()
    title.click()
    await vi.waitFor(() => expect(detail.querySelector('table, p')).toBeNull())
    expect(detail.textContent).not.toContain('«ni»')
    expect(request).not.toHaveBeenCalled()
    expect(storage).not.toHaveBeenCalled()
    expect(load).not.toHaveBeenCalled()
    expect(location.href).toBe(url)
  })

  it('omits partial and absent sources and never merges identical readings', async () => {
    const { signal_trials: _, ...one } = sample
    const absent = { ...one, text: null, evaluation: { ...one.evaluation, first: null, primary_status: 'pending' } }
    const ambient = { ...sample, kind: 'conversation', session: 1, admitted: null, channels: wire.channels,
      evaluation: { ...sample.evaluation, origin: 'ambient' } }
    const same = { ...one, alternative: one.text, check: 'done', evaluation: { ...one.evaluation, second: one.evaluation.first } }
    const { target } = render(page(one, absent, incomplete, same, ambient))
    const articles = target.querySelectorAll('article')
    expect(articles).toHaveLength(5)
    expect(articles[0]!.querySelector('.private-words')).toBeNull()
    expect(articles[1]!.querySelector('.private-words')).toBeNull()
    for (const [offset, expected] of [['Segunda', 'Tercera', 'Activo'], ['Original', 'Segunda'],
      ['Original', 'Activo · 1']].entries()) {
      const { detail } = await open(articles[offset + 2]!)
      expect([...detail.querySelectorAll('tbody th')].map(node => node.textContent)).toEqual(expected)
    }
  })

  it('resets even with the same indices, and removes every disclosure with the private page', async () => {
    const { target, input } = render(page(...Array.from({ length: 24 }, () => complete)))
    expect(target.querySelectorAll('.private-words')).toHaveLength(24)
    expect(target.querySelectorAll('.private-words table')).toHaveLength(0)
    const { detail } = await open(target)
    expect(target.querySelectorAll('.private-words table')).toHaveLength(1)
    input.set(page(incomplete))
    await tick()
    expect(detail.isConnected).toBe(false)
    expect(target.querySelector('.private-words[open], .private-words table')).toBeNull()
    expect(target.textContent).not.toContain('MarcaSintética')
    const later = await open(target)
    input.set(page())
    await tick()
    expect(later.detail.isConnected).toBe(false)
    expect(target.querySelector('.private-words, article')).toBeNull()
  })
})

// Verify disposal against the actual parent and receipt barrier. Only the
// remote endpoints and the notification transport are simulated.
it.each(['close', 'pause', 'expiry'])('removes the expanded comparison before acknowledging %s', async reason => {
  const target = document.createElement('div')
  document.body.append(target)
  const live = new EventTarget()
  const ack = vi.fn()
  const reset = vi.fn()
  const pause = { onmessage: null as null | (() => void), close() {} }
  vi.stubGlobal('BroadcastChannel', class { constructor() { return pause } })
  vi.stubGlobal('WebSocket', class {
    readyState = 1
    addEventListener = live.addEventListener.bind(live)
    close() { this.readyState = 3 }
    send(data: string) {
      const type = JSON.parse(data).type
      if (type === 'live_ack') ack(target.querySelector('.private-words, .review-text'))
      if (type === 'live_reset_ack') reset()
    }
  })
  const receive = (value: object) => live.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(value) }))
  const connection_id = crypto.randomUUID()
  const channels = ['voices:captures', 'voices:profiles', 'voices:review']
  const who = identity(['home:read', 'voices:read', 'voices:review', 'admin:manage', 'conversations:read'], 'operator')
  const fetcher = transport((path, options) => {
    if (path === '/api/admin/auth/whoami') return who()
    if (path === '/api/home/catalog') return json({ rooms: [{ room_id: 'fixture', name: 'Prueba' }] })
    if (path === '/api/admin/command-review') {
      return json({ enabled: true, private_mode: true, persistence_failed: false, revision: 'test' })
    }
    if (path === '/api/voices/profiles') return json({ connection_id, channel: 'voices:profiles', snapshot: null })
    if (path !== '/api/voices/captures/query') throw new Error('Unexpected path')
    const channel = 'voices:captures'
    if (JSON.parse(String(options.body)).view !== 'private_review') return json({ connection_id, channel, snapshot: null })
    const now = Date.now()
    return json({ connection_id, channel, snapshot: {
      channel, event_id: crypto.randomUUID(), observed_at: now / 1000, expires_at: Math.floor(now / 1000) + 120,
      receipt: { ticket: crypto.randomUUID(), nonce: crypto.randomUUID() },
      rows: [{ ...complete, at_ms: now, expires_at: Math.floor(now / 1000) + 60 }],
    } })
  })
  const session = new Session(fetcher)
  await session.start()
  const view = mount(VoiceReview, { target, props: { session } })
  cleanup.push(async () => { await unmount(view); session.dispose(); target.remove() })
  await tick()
  live.dispatchEvent(new Event('open'))
  receive({ type: 'live_reset', payload: { id: crypto.randomUUID(), nonce: crypto.randomUUID() } })
  await vi.waitFor(() => expect(reset).toHaveBeenCalledOnce())
  receive({ type: 'rest_ready', connection_id, channels })
  await vi.waitFor(() => expect(target.querySelector<HTMLButtonElement>('button')?.disabled).toBe(false))
  clickButton(target, 'Analizar conversaciones')
  await vi.waitFor(() => expect(target.querySelector('option[value="fixture"]')).not.toBeNull())
  const room = target.querySelector('select')!
  room.value = 'fixture'
  room.dispatchEvent(new Event('change', { bubbles: true }))
  await tick()
  clickButton(target, 'Leer transcripciones privadas')
  await vi.waitFor(() => expect(target.querySelector('.private-words')).not.toBeNull())
  const requests = fetcher.mock.calls.length
  const { detail } = await open(target)
  expect(detail.textContent).toContain('Ambos sentidos')
  if (reason === 'pause') pause.onmessage!()
  else if (reason === 'expiry') {
    vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 61_000)
    window.dispatchEvent(new Event('focus'))
  } else clickButton(target, 'Ocultar transcripciones')
  await vi.waitFor(() => expect(ack).toHaveBeenCalledWith(null))
  expect(ack).toHaveBeenCalledOnce()
  expect(detail.isConnected).toBe(false)
  expect(target.textContent).not.toContain('MarcaSintética')
  expect(fetcher).toHaveBeenCalledTimes(requests)
})
