import { mount, tick, unmount } from 'svelte'
import { fromStore, writable } from 'svelte/store'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { privatePage, type PrivatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'
import incomplete from './privateIncomplete.json'

const { neutral: done, peak: pending, hp100: unavailable } = sample.signal_trials
const replay = { primary_peak: 0.40, probe_peak: 1, primary_ms: 80, probe_ms: 80 }
const levels = { samples: 32000, peak_abs: 0, rms_floor: 0, bias_abs: 0, zeros: 32000, zero_run: 32000,
  repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0 }
const active = { ...done, replay }
const other = { ...unavailable, failure: 'quality', replay: { ...replay, primary_peak: 0 }, levels }
const changed = { ...active, text: 'Muestra de contraste.' }
const pair = { ...sample, channels: wire.channels,
  signal_trials: { neutral: active, other_neutral: other, peak: changed, hp100: pending } }
const cap = { ...incomplete, signal_trials: { neutral: active, peak: changed, hp100: unavailable } }
const page = (...items: object[]) => privatePage(items.map((item, i) => ({ ...item, index: i + 730 })).reverse(),
  'fixture', 'hidden-fixture-revision', 0)
const dispose: (() => Promise<void>)[] = []
afterEach(async () => {
  for (const clean of dispose.splice(0)) await clean()
  vi.restoreAllMocks()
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
  dispose.push(async () => {
    await unmount(view)
    expect(target.textContent).toBe('')
    target.remove()
  })
  return { target, input, load }
}

async function open(target: HTMLElement) {
  const box = target.querySelector<HTMLDetailsElement>('details.signal-pairs')!
  expect(box.open).toBe(false)
  expect(box.querySelector('table, button')).toBeNull()
  box.querySelector('summary')!.click()
  await vi.waitFor(() => expect(box.querySelector('table')).not.toBeNull())
  return box
}

function openJumps(panel: HTMLDetailsElement) {
  const jumps = panel.querySelector<HTMLDetailsElement>('details.jumps')!
  jumps.querySelector('summary')!.click()
  expect(jumps.open).toBe(true)
  return jumps.querySelectorAll('button')
}

describe('page-local signal comparisons', () => {
  const withoutReplay = (i: number) => ({ ...sample, signal_trials: {
    ...sample.signal_trials, peak: i < 12 ? done : { ...done, text: changed.text },
  } })

  it('finds 12 different texts in 24 completed pairs with no detector results, then discards the page', async () => {
    const { target, input, load } = render(page(...Array.from({ length: 24 }, (_, i) => withoutReplay(i))))
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const url = location.href
    expect(target.querySelector('.signal-pairs')).toBeNull()
    const box = target.querySelector<HTMLDetailsElement>('details.text-pairs')!
    expect(box).not.toBeNull()
    const title = box.querySelector('summary')!
    expect(title.textContent).toContain('Diferencias en 12 de 24')
    expect(box.querySelector('button')).toBeNull()
    title.click()
    await vi.waitFor(() => expect(box.querySelector('.jumps')).not.toBeNull())
    expect(box.textContent).toContain('Textos distintos · 12 de 24')
    expect(box.innerHTML).not.toMatch(/Nexa|Muestra de contraste|Prueba sintética|fixture|730|753|data-index/)
    expect(box.querySelector('audio, video, form, a, [id], input, table')).toBeNull()
    const jumps = openJumps(box)
    expect(jumps).toHaveLength(12)
    expect(jumps[0]?.textContent).toContain('Tramo 13')
    expect(jumps[11]?.textContent).toContain('Tramo 24')
    jumps[11]!.click()
    const rows = target.querySelectorAll('article')
    expect(rows).toHaveLength(24)
    const destination = rows[23]?.querySelector('details.signal-trials[open] > summary')
    expect(document.activeElement).toBe(destination)
    destination!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    expect(document.activeElement).toBe(title)
    title.click()
    await vi.waitFor(() => expect(box.querySelector('button, .grid')).toBeNull())
    expect(request).not.toHaveBeenCalled()
    expect(storage).not.toHaveBeenCalled()
    expect(load).not.toHaveBeenCalled()
    expect(location.href).toBe(url)
    input.set(page(sample))
    await tick()
    expect(target.querySelector('.text-pairs, .signal-pairs')).toBeNull()
    expect(box.isConnected).toBe(false)
  })

  it.each(['active', 'variant', 'both'])('keeps the original OWW counts with missing replay on %s', async side => {
    // Same 24 text pairs. Only the last 12 differ, all outside the paired OWW subset.
    const rows = Array.from({ length: 24 }, (_, i) => ({
      ...sample, signal_trials: {
        neutral: i < 12 || side === 'variant' ? active : done,
        peak: i < 12 ? active : side === 'active' ? changed : { ...done, text: changed.text },
        hp100: pending,
      },
    }))
    const { target } = render(page(...rows))
    const acoustic = await open(target)
    expect(acoustic.querySelector('summary')?.textContent).toContain('Diferencias en 0 de 12')
    expect(acoustic.textContent).toContain('Textos distintos · 0 de 12')
    expect(acoustic.querySelector('button')).toBeNull()
    const text = target.querySelector<HTMLDetailsElement>('details.text-pairs')!
    expect(text).not.toBeNull()
    const title = text.querySelector('summary')!
    expect(title.textContent).toContain('Diferencias en 12 de 12')
    title.click()
    await vi.waitFor(() => expect(text.querySelectorAll('button')).toHaveLength(12))
    openJumps(text)[0]!.click()
    const destination = target.querySelectorAll('article')[12]?.querySelector('details.signal-trials[open] > summary')
    expect(document.activeElement).toBe(destination)
    destination!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    expect(document.activeElement).toBe(title)
    expect(acoustic.open).toBe(true)
  })

  it('does not compare an unreadable result or a missing trial as text when OWW is absent', () => {
    const invalid = [pending, unavailable, { ...unavailable, failure: 'quality' }, other]
    const rows = invalid.flatMap(value => [
      { ...sample, signal_trials: { neutral: done, peak: value, hp100: pending } },
      { ...sample, signal_trials: { neutral: value, peak: done, hp100: pending } },
    ])
    const { target } = render(page(...rows))
    expect(target.querySelector('.text-pairs, .signal-pairs')).toBeNull()
  })

  it('navigates ambient clips separately without exposing their text or changing command positions', async () => {
    const marker = '<em>Conversación sintética</em>'
    const ambient = { ...sample, kind: 'conversation', session: 1, admitted: null, channels: wire.channels,
      evaluation: { ...sample.evaluation, origin: 'ambient' }, signal_trials: {
        neutral: { ...active, levels, text: marker }, peak: changed, hp100: done,
      } }
    const { signal_trials: _, ...legacy } = ambient
    const { target, input, load } = render(page(ambient, pair, ambient, legacy))
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const url = location.href
    const box = target.querySelector<HTMLDetailsElement>('details.ambient-signals')!
    expect(box.open).toBe(false)
    expect(box.querySelector('button')).toBeNull()
    const title = box.querySelector('summary')!
    expect(title.textContent).toContain('Conversaciones · 2 tramos')
    title.click()
    await vi.waitFor(() => expect(box.querySelectorAll('button')).toHaveLength(2))
    expect(box.innerHTML).not.toMatch(/Nexa|sintética|fixture|730|732|data-index|probe_peak/)
    expect(box.querySelector('input, audio, video, a, form, [id]')).toBeNull()
    expect(target.querySelector('.text-pairs')).toBeNull()
    const acoustic = await open(target)
    expect(acoustic.querySelector('summary')?.textContent).toContain('Diferencias en 1 de 1')
    const jumps = openJumps(acoustic)
    expect(jumps[0]?.textContent).toContain('Tramo 2')
    jumps[0]!.click()
    const cards = target.querySelectorAll('article')
    expect(document.activeElement).toBe(cards[1]!.querySelector('.signal-trials[open] > summary'))
    const jump = box.querySelectorAll('button')[1]!
    expect(jump.textContent).toContain('Tramo 3')
    jump.click()
    const card = cards[2]!
    const detail = card.querySelector<HTMLDetailsElement>('.signal-trials[open]')!
    const destination = detail.querySelector('summary')!
    expect(document.activeElement).toBe(destination)
    expect(detail.textContent).toContain('ni autoriza a actuar')
    expect(detail.querySelectorAll('dt')).toHaveLength(3)
    expect(detail.querySelector('dt')?.textContent).toContain('Canal 1 activo')
    expect(detail.textContent).toContain(marker)
    expect(card.textContent).toContain('Audio ambiental · Sin simulación')
    expect(card.textContent).not.toMatch(/Casa ficticia|Ensayo|Admitido|Descartado|Canal 0 alternativo/)
    expect(card.querySelector('em, .outcome, button, a, input, audio, video, form')).toBeNull()
    destination.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    expect(document.activeElement).toBe(title)
    const measurements = card.querySelector<HTMLDetailsElement>('.signal-levels')!
    expect(measurements.querySelector('summary')?.textContent).toContain('1 de 3 variantes')
    measurements.querySelector('summary')!.click()
    await vi.waitFor(() => expect(measurements.querySelector('table')).not.toBeNull())
    expect(measurements.textContent).toContain('Cero digital')
    expect(measurements.textContent).toContain('Sin medición')
    expect(request).not.toHaveBeenCalled()
    expect(storage).not.toHaveBeenCalled()
    expect(load).not.toHaveBeenCalled()
    expect(location.href).toBe(url)
    input.set(page(sample))
    await tick()
    expect(box.isConnected).toBe(false)
    expect(target.querySelector('.ambient-signals, .signal-levels')).toBeNull()
    expect(target.textContent).not.toContain(marker)
  })

  it('counts overlapping rows once per summary and returns to the correct comparison on Escape', async () => {
    const different = { ...done, text: changed.text }
    const item = { ...pair, signal_trials: { neutral: active, other_neutral: different, peak: changed, hp100: done } }
    const { target } = render(page(item))
    const acoustic = await open(target)
    expect(acoustic.querySelector('summary')?.textContent).toContain('Diferencias en 1 de 1')
    const text = target.querySelector<HTMLDetailsElement>('details.text-pairs')!
    expect(text).not.toBeNull()
    expect(text.querySelector('summary')?.textContent).toContain('Diferencias en 1 de 1')
    text.querySelector('summary')!.click()
    await vi.waitFor(() => expect(text.querySelectorAll('.pair')).toHaveLength(2))
    expect(text.querySelectorAll('button')).toHaveLength(1)
    expect(text.textContent).toContain('Textos distintos · 0 de 1')
    expect(text.textContent).toContain('Textos distintos · 1 de 1')
    expect(text.textContent).not.toContain('Pico al 75 %')
    for (const panel of [text, acoustic]) {
      openJumps(panel)[0]!.click()
      const destination = target.querySelector('.signal-trials[open] > summary')!
      expect(document.activeElement).toBe(destination)
      destination.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
      expect(document.activeElement).toBe(panel.querySelector('summary'))
    }
  })

  it('hides legacy or one-sided trials and shows only counts and differences when a pair exists', async () => {
    const { target, input } = render(page(sample, { ...sample, signal_trials: { ...sample.signal_trials, neutral: active } }))
    expect(target.querySelector('.signal-pairs')).toBeNull()
    input.set(page(sample, pair, cap))
    await tick()
    const box = await open(target)
    expect(box.querySelector('summary')?.textContent).toContain('Diferencias en 2 de 2')
    expect(box.querySelectorAll('table')).toHaveLength(2)
    const cards = box.querySelectorAll('.pair')
    expect(cards).toHaveLength(3)
    expect(cards[0]?.querySelector('caption')?.textContent).toContain('1 de 1')
    expect(cards[0]?.textContent).toContain('Sin pares con dos textos')
    expect(cards[1]?.querySelector('caption')?.textContent).toContain('2 de 3')
    expect(cards[1]?.textContent).toContain('Textos distintos · 2 de 2')
    expect(cards[2]?.textContent).toContain('Pares con ambos ensayos · 0 de 3')
    expect(cards[2]?.querySelector('table, button')).toBeNull()
    expect([...cards[0]!.querySelectorAll('tbody tr')].map(tr => [...tr.querySelectorAll('td')].map(td => td.textContent)))
      .toEqual([['1 de 1', '0 de 1'], ['1 de 1', '0 de 1'], ['Sin datos', '0 de 1'], ['Sin datos', '1 de 1']])
    expect(box.innerHTML).not.toMatch(/Nexa|Muestra de contraste|Prueba sintética|fixture|730|731|732|data-index/)
    expect(box.querySelector('a, [id], audio, video, input, form, .outcome')).toBeNull()
    expect(target.querySelectorAll('article')).toHaveLength(3)
    box.querySelector('summary')!.click()
    await vi.waitFor(() => expect(box.querySelector('table, button, .grid')).toBeNull())
  })

  it('jumps by position without moving or filtering cards, copying text, persisting or requesting anything', async () => {
    const { target, load } = render(page(sample, pair, cap))
    const url = location.href
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const writes = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const box = await open(target)
    const matches = box.querySelectorAll<HTMLDetailsElement>('.jumps')
    const rows = [...target.querySelectorAll('article')]
    expect(matches).toHaveLength(2)
    matches[1]!.querySelector('summary')!.click()
    const jumps = matches[1]!.querySelectorAll('button')
    expect(jumps).toHaveLength(2)
    expect(jumps[1]?.textContent).toContain('Tramo 3')
    jumps[1]!.click()
    const destination = rows[2]?.querySelector('details.signal-trials > summary')
    expect(document.activeElement).toBe(destination)
    expect(rows[2]?.querySelector('details.signal-trials[open]')).not.toBeNull()
    expect(rows[1]?.querySelector('details[open]')).toBeNull()
    expect(rows[2]?.textContent).toContain(changed.text)
    expect(target.querySelector('article button, article a, article .outcome')).toBeNull()
    destination!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    expect(document.activeElement).toBe(box.querySelector('summary'))
    expect([...target.querySelectorAll('article')]).toEqual(rows)
    expect(target.querySelector('article[hidden]')).toBeNull()
    expect(request).not.toHaveBeenCalled()
    expect(load).not.toHaveBeenCalled()
    expect(writes).not.toHaveBeenCalled()
    expect(location.href).toBe(url)
  })

  it('discards expanded pairs and their jumps when replacing the page even at the same positions', async () => {
    const { target, input } = render(page(pair))
    const prior = await open(target)
    expect(prior.querySelector('button')).not.toBeNull()
    input.set(page({ ...sample, signal_trials: { neutral: active, peak: active, hp100: active } }))
    await tick()
    expect(prior.isConnected).toBe(false)
    const next = await open(target)
    expect(next.querySelector('summary')?.textContent).toContain('Diferencias en 0 de 1')
    expect(next.textContent).not.toContain('Canal alternativo')
    expect(next.querySelector('button')).toBeNull()
    input.set(page())
    await tick()
    expect(target.querySelector('.signal-pairs, article')).toBeNull()
  })
})
