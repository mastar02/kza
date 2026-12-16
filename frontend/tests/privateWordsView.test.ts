import { mount, tick, unmount } from 'svelte'
import { fromStore, writable } from 'svelte/store'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { privatePage, type PrivatePage } from '../src/lib/privateReview'
import { spokenPhrases } from '../src/lib/privateWords'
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
const { signal_trials: _unused, ...base } = sample
const single = { ...base, text: 'NEXA. ¡Apaga\u0301 la luz!' }
const page = (...rows: object[]) =>
  privatePage(rows.map((row, index) => ({ ...row, index: 820 + index })).reverse(), 'fixture', 'test-revision', 0)
const cleanup: (() => Promise<void>)[] = []
afterEach(async () => {
  try {
    for (const clean of cleanup.splice(0)) await clean()
  } finally {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  }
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

async function openReference(parent: HTMLElement) {
  const detail = parent.querySelector<HTMLDetailsElement>('details.private-reference')!
  const title = detail.querySelector('summary')!
  expect(detail.open).toBe(false)
  expect(detail.querySelector('select, table')).toBeNull()
  title.focus()
  expect(document.activeElement).toBe(title)
  title.click()
  await vi.waitFor(() => expect(detail.querySelector('select')).not.toBeNull())
  const select = detail.querySelector('select')!
  expect(select.value).toBe('')
  expect(detail.querySelector('table')).toBeNull()
  const choose = async (id: string) => {
    select.value = id
    select.dispatchEvent(new Event('change', { bubbles: true }))
    await tick()
  }
  return { detail, select, choose, title }
}

describe('private declared reference', () => {
  it('distinguishes a transcription consisting of punctuation from a missing reading', async () => {
    const { target } = render(page({ ...single, text: '¿…?' }))
    const { detail, choose } = await openReference(target)
    await choose('light-off')
    const cells = [...detail.querySelectorAll('tbody td:first-of-type')].map(td => td.textContent)
    expect(cells).toEqual(['Sin palabras', 'Sin lectura', 'Sin lectura'])
    expect(detail.querySelector('tbody')!.textContent).not.toContain('%')
  })

  it('explains absent word segmentation without rendering a score or a phrase selector', async () => {
    const absent = { ...base, text: null, evaluation: { ...base.evaluation, first: null } }
    const onlyTrial = { ...absent, signal_trials: sample.signal_trials }
    const rejected = { ...absent, signal_trials: { ...sample.signal_trials, neutral: sample.signal_trials.hp100 } }
    const fixture = page(single, absent, onlyTrial, rejected, complete)
    const original = Intl
    try {
      vi.stubGlobal('Intl', Object.defineProperty(Object.create(original), 'Segmenter', { value: undefined }))
      const { target } = render(fixture)
      const shown = [...target.querySelectorAll('article')].map(article =>
        article.textContent?.includes('El navegador no permite separar palabras'))
      expect(shown).toEqual([true, false, true, false, true])
      expect(target.querySelector('.private-words, .private-reference')).toBeNull()
    } finally {
      vi.unstubAllGlobals()
    }
    expect(Intl).toBe(original)
    const fresh = render(page(onlyTrial))
    expect(fresh.target.querySelector('.private-reference')).not.toBeNull()
  })

  it('aligns all seven readings and reserves the two score cells for an actual word sequence', async () => {
    const { target } = render(page({
      ...complete, text: null, alternative: '¿…?', changed: false,
      evaluation: { ...complete.evaluation, first: null, primary_status: 'empty', text: spokenPhrases['light-off'] },
      signal_trials: { ...sample.signal_trials, neutral: { ...active, text: '🌙' },
        other_neutral: { ...active, text: 'Nexa, la luz' } },
    }))
    const outer = await open(target)
    const { detail, choose } = await openReference(outer.detail)
    await choose('light-off')
    const rows = [...detail.querySelectorAll('tbody tr')]
    expect(rows.map(tr => tr.querySelector('th')?.textContent)).toEqual([
      'Original', 'Segunda', 'Tercera', 'Activo · 1', 'Otro · 0', 'Pico', 'Pasaaltos',
    ])
    expect(rows.map(tr => tr.querySelector('td')?.textContent)).toEqual([
      'Sin lectura', 'Sin palabras', expect.stringMatching(/^0\s*%$/), 'Sin palabras',
      expect.stringMatching(/^25\s*%$/), 'Sin lectura', 'Sin lectura',
    ])
    expect(rows.map(tr => [...tr.querySelectorAll('td')].map(cell => cell.colSpan)))
      .toEqual([[2], [2], [1, 1], [2], [1, 1], [2], [2]])
  })

  it('requires a local explicit choice and never sends, stores or repeats a reading', async () => {
    const { target, load } = render(page(complete))
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue()
    const clipboard = { writeText: vi.fn(), readText: vi.fn() }
    vi.stubGlobal('navigator', { clipboard })
    const url = location.href
    const outer = await open(target)
    const { detail, select, choose } = await openReference(outer.detail)
    expect(select.labels?.[0]?.textContent).toContain('Frase de referencia')
    expect(select.getAttribute('autocomplete')).toBe('off')
    expect([...select.options].map(o => o.label)).toEqual(['Sin referencia', ...Object.values(spokenPhrases)])
    expect(detail.textContent).toContain('solo si sabés de antemano')
    expect(detail.querySelector('input, textarea, form, [contenteditable], button, a, audio, video')).toBeNull()
    await choose('light-off')
    expect(detail.querySelector('caption')?.textContent).toContain('Referencia declarada · 4 palabras')
    expect(detail.textContent).toContain('Las tildes cuentan')
    const rows = () => [...detail.querySelectorAll('tbody tr')]
    expect(rows().map(tr => tr.querySelector('th[scope="row"]')?.textContent))
      .toEqual(['Original', 'Segunda', 'Tercera', 'Activo · 1', 'Otro · 0', 'Pico', 'Pasaaltos'])
    expect(rows()[0]?.querySelector('td')?.textContent).toMatch(/^25\s*%$/)
    expect(rows()[0]?.textContent).toContain('Añadidas 1')
    expect(rows()[4]?.textContent).toContain('Sustituciones 3')
    expect(detail.innerHTML).not.toMatch(/MarcaSintética|fixture|test-revision|apagues|820|data-index/)
    await choose('desk-on')
    expect(rows()[4]?.querySelector('td')?.textContent).toMatch(/^0\s*%$/)
    await choose('desk-state')
    expect(detail.querySelector('caption')?.textContent).toContain('7 palabras')
    expect(detail.querySelector('caption')?.textContent).toContain(spokenPhrases['desk-state'])
    await choose('')
    expect(detail.querySelector('table')).toBeNull()
    expect(request).not.toHaveBeenCalled()
    expect(storage).not.toHaveBeenCalled()
    expect(play).not.toHaveBeenCalled()
    expect(clipboard.writeText).not.toHaveBeenCalled()
    expect(clipboard.readText).not.toHaveBeenCalled()
    expect(load).not.toHaveBeenCalled()
    expect(location.href).toBe(url)
  })

  it('offers one reading independently, with no score for missing readings or absent profiles', async () => {
    const { target } = render(page(single, { ...base, text: null, evaluation: { ...base.evaluation, first: null } }))
    const articles = target.querySelectorAll('article')
    expect(articles[0]!.querySelector('.private-words')).toBeNull()
    expect(articles[1]!.querySelector('.private-reference')).toBeNull()
    const { detail, choose } = await openReference(articles[0]!)
    await choose('light-off')
    const cells = [...detail.querySelectorAll('tbody td:first-of-type')].map(td => td.textContent)
    expect(cells).toEqual([expect.stringMatching(/^0\s*%$/), 'Sin lectura', 'Sin lectura'])
  })

  it.each(['inner', 'outer'])('resets a selection after coalesced close and open events on the %s disclosure', async which => {
    const { target } = render(page(complete))
    const outer = await open(target)
    const first = await openReference(outer.detail)
    await first.choose('time')
    const disclosure = which === 'outer' ? outer : first
    const toggled = new Promise(resolve => disclosure.detail.addEventListener('toggle', resolve, { once: true }))
    disclosure.title.click()
    disclosure.title.click()
    await toggled
    await tick()
    expect(disclosure.detail.open).toBe(true)
    expect(target.querySelector('.private-reference table')).toBeNull()
    if (which === 'outer') await openReference(outer.detail)
    else expect(first.select.value).toBe('')
  })

  it('isolates choices by turn and clears both disclosures and a replacement page with the same indices', async () => {
    const { target, input } = render(page(complete, single))
    const articles = target.querySelectorAll('article')
    const outer = await open(articles[0]!)
    const first = await openReference(outer.detail)
    await first.choose('time')
    const second = await openReference(articles[1]!)
    await second.choose('desk-on')
    expect(first.select.value).toBe('time')
    first.title.click()
    await vi.waitFor(() => expect(first.select.isConnected).toBe(false))
    const again = await openReference(outer.detail)
    await again.choose('light-off')
    outer.title.click()
    await vi.waitFor(() => expect(again.select.isConnected).toBe(false))
    const reopened = await openReference((await open(articles[0]!)).detail)
    await reopened.choose('time')
    expect(second.select.value).toBe('desk-on')
    input.set(page(complete, single))
    await tick()
    expect(reopened.detail.isConnected || second.detail.isConnected).toBe(false)
    expect(target.querySelector('.private-reference[open], .private-reference select')).toBeNull()
    await openReference((await open(target)).detail)
  })
})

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
it.each(['close', 'pause', 'pause-single', 'expiry', 'pagehide'])('removes the expanded comparison before acknowledging %s', async reason => {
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
      if (type === 'live_ack') ack(target.querySelector('.private-reference, .private-words, .review-text'))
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
      rows: [{ ...(reason === 'pause-single' ? single : complete), at_ms: now, expires_at: Math.floor(now / 1000) + 60 }],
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
  const once = reason === 'pause-single'
  await vi.waitFor(() => expect(target.querySelector(once ? '.private-reference' : '.private-words')).not.toBeNull())
  const requests = fetcher.mock.calls.length
  const detail = once ? target.querySelector<HTMLElement>('.review-text article')! : (await open(target)).detail
  if (!once) expect(detail.textContent).toContain('Ambos sentidos')
  const reference = await openReference(detail)
  await reference.choose('light-off')
  expect(reference.detail.querySelector('table')).not.toBeNull()
  if (reason === 'pause' || once) pause.onmessage!()
  else if (reason === 'pagehide') window.dispatchEvent(new Event('pagehide'))
  else if (reason === 'expiry') {
    vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 61_000)
    window.dispatchEvent(new Event('focus'))
  } else clickButton(target, 'Ocultar transcripciones')
  await vi.waitFor(() => expect(ack).toHaveBeenCalledWith(null))
  expect(ack).toHaveBeenCalledOnce()
  expect(reference.select.isConnected).toBe(false)
  expect(detail.isConnected).toBe(false)
  expect(target.textContent).not.toContain('MarcaSintética')
  expect(fetcher).toHaveBeenCalledTimes(requests)
})
