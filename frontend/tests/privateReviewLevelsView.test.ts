import { mount, tick, unmount } from 'svelte'
import { fromStore, writable } from 'svelte/store'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { privatePage, privateReviewDetails, type ClipLevels } from '../src/lib/privateReview'
import { Session } from '../src/lib/session'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import VoiceReview from '../src/shared/VoiceReview.svelte'
import { clickButton, deferred, identity, json, transport } from './helpers'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'
import incomplete from './privateIncomplete.json'

const active: ClipLevels = {
  samples: 32000, peak_abs: 16384, rms_floor: 8192, bias_abs: 10, zeros: 3200, zero_run: 1920,
  repeat_frames: 2, near_full: 0, rails: 0, x2_limit: 1, x4_limit: 16000,
}
const silent = {
  samples: 32000, peak_abs: 0, rms_floor: 0, bias_abs: 0, zeros: 32000, zero_run: 32000,
  repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0,
}
const near = { ...active, peak_abs: 32767, near_full: 1, rails: 1, zero_run: 250, repeat_frames: 0 }
const weak = { ...silent, peak_abs: 1, zeros: 31999, zero_run: 31999 }
const replay = { primary_peak: 0.42, probe_peak: 0.92, primary_ms: 80, probe_ms: 480 }
const trial = { ...sample.signal_trials.neutral, replay, levels: active }
const missing = { ...sample.signal_trials.hp100, failure: 'quality', replay, levels: silent }
const row = {
  ...sample, channels: wire.channels,
  signal_trials: { neutral: trial, other_neutral: missing, peak: { ...trial, levels: near }, hp100: { ...trial, levels: weak } },
}
const windows = { blocks: 100, quiet: 20, strong: 65, near_full: 0, gap_runs: 2, gap_blocks: 9, max_gap: 5 }
const blank = { ...windows, quiet: 100, strong: 0, gap_runs: 0, gap_blocks: 0, max_gap: 0 }
const windowed = {
  ...row, signal_trials: {
    ...row.signal_trials,
    neutral: { ...trial, levels: { ...active, windows } },
    other_neutral: { ...missing, levels: { ...silent, windows: blank } },
    peak: { ...trial, levels: { ...near, windows: { ...windows, near_full: 1 } } },
  },
}
const paired = {
  ...windowed, signal_trials: {
    ...windowed.signal_trials,
    other_neutral: { ...missing, levels: { ...active, windows }, paired_windows: {
      aligned: { blocks: 100, both_quiet: 2, live_quiet_other_strong: 11, other_quiet_live_strong: 12,
        live_gap: 4, other_gap: 2 },
      shifted: { blocks: 99, both_quiet: 1, live_quiet_other_strong: 13, other_quiet_live_strong: 14,
        live_gap: 3, other_gap: 1 },
    } },
  },
}

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

async function openLevels(root: HTMLElement, index = 0) {
  const box = root.querySelectorAll<HTMLDetailsElement>('details.signal-levels')[index]!
  expect(box.open).toBe(false)
  expect(box.querySelector('table')).toBeNull()
  box.querySelector('summary')!.click()
  await vi.waitFor(() => expect(box.querySelector('table')).not.toBeNull())
  return box
}

async function openBands(box: HTMLElement) {
  const detail = box.querySelector<HTMLDetailsElement>('details.signal-bands')!
  expect(detail.open).toBe(false)
  expect(detail.querySelector('dl, p, svg')).toBeNull()
  detail.querySelector('summary')!.click()
  await vi.waitFor(() => expect(detail.querySelector('dl')).not.toBeNull())
  return detail
}

async function openVoice(box: HTMLElement) {
  const detail = box.querySelector<HTMLDetailsElement>('details.trial-voice')!
  expect(detail.open).toBe(false)
  expect(detail.querySelector('dl, p')).toBeNull()
  detail.querySelector('summary')!.click()
  await vi.waitFor(() => expect(detail.querySelector('dl')).not.toBeNull())
  return detail
}

async function openWindows(box: HTMLElement) {
  const detail = box.querySelector<HTMLDetailsElement>('details.windows')!
  expect(detail.open).toBe(false)
  expect(detail.querySelector('dl, p')).toBeNull()
  detail.querySelector('summary')!.click()
  await vi.waitFor(() => expect(detail.querySelector('p')).not.toBeNull())
  return detail
}

async function openPair(box: HTMLElement) {
  const detail = box.querySelector<HTMLDetailsElement>('details.paired-windows')!
  expect(detail.open).toBe(false)
  expect(detail.querySelector('table, p')).toBeNull()
  detail.querySelector('summary')!.click()
  await vi.waitFor(() => expect(detail.querySelector('table')).not.toBeNull())
  return detail
}

describe('clip levels in private transcripts', () => {
  it.each([0, 1])('compares the two channels and adjustments for active channel %i without adding requests', async live => {
    const page = privatePage([{ ...row, channels: { ...wire.channels, live_channel: live } },
      { ...sample, index: 1 }], 'fixture', 'revision', 0)
    const target = document.createElement('div')
    const load = vi.fn()
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load, close() {} } })
    try {
      expect(target.querySelectorAll('details.signal-levels')).toHaveLength(1)
      const box = await openLevels(target)
      expect(box.querySelector('details.windows, .trial-voice, .signal-bands')).toBeNull()
      expect(box.querySelector('summary')?.textContent).toContain('4 de 4 variantes')
      expect(box.querySelector('caption')?.textContent).toContain('2.000 ms · 32.000 muestras')
      expect([...box.querySelectorAll('th[scope="col"]')].map(t => t.textContent))
        .toEqual(['Señal', 'RMS (dBFS)', 'Pico (dBFS)'])
      expect([...box.querySelectorAll('th[scope="row"]')].map(t => t.textContent)).toEqual([
        'Canal ' + live + ' activo', 'Canal ' + (1 - live) + ' alternativo', 'Pico objetivo 75 %', 'Pasaaltos 100 Hz + pico',
      ])
      const rows = [...box.querySelectorAll('tbody tr')].map(t => [...t.querySelectorAll('td')].map(c => c.textContent))
      expect(rows[0]).toEqual(['-12,0', '-6,0'])
      expect(rows[1]).toEqual(['Cero digital'])
      expect(rows[2]?.[1]).toBe('> -0,1')
      expect(rows[3]).toEqual(['< -90,3', '-90,3'])
      expect(box.textContent).toContain('120 ms seguidos en cero')
      expect(box.textContent).toContain('Toca un extremo digital')
      expect(box.textContent).toContain('2 bloques repetidos')
      const extra = box.querySelector('details')!
      expect(extra.open).toBe(false)
      extra.querySelector('summary')!.click()
      const cards = [...extra.querySelectorAll('dl')]
      expect(cards).toHaveLength(4)
      expect(cards[0]?.textContent).toContain('3.200 · 10%')
      expect(cards[0]?.textContent).toContain('1 · 0,0031%')
      expect(cards[0]?.textContent).toContain('16.000 · 50%')
      expect(cards[1]?.textContent).toContain('2.000 ms')
      expect(cards[2]?.textContent).toContain('32.767')
      expect(cards[3]?.textContent).toContain('1.999,9375 ms')
      expect(box.textContent).not.toMatch(/NaN|Infinity|-0,0\b|Nexa, poné|Casa ficticia/)
      expect(box.querySelector('button, a, input, audio, video, form, .outcome')).toBeNull()
      box.querySelector('summary')!.click()
      await vi.waitFor(() => expect(box.querySelector('table, dl')).toBeNull())
      expect(box.textContent).not.toContain('32.000')
      expect(load).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
      expect(request).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
    }
    expect(target.textContent).toBe('')
  })

  it('compares only measured band shares on demand and distinguishes faint signals, silence and missing data', async () => {
    const source = { ...row, signal_trials: {
      ...row.signal_trials,
      neutral: { ...trial, levels: { ...active, bands: [0, 19, 81, 0] } },
      hp100: { ...trial, levels: { ...weak, bands: [1, 11, 38, 50] } },
    } }
    const page = privatePage([source], 'fixture', 'revision', 0, privateReviewDetails)
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const target = document.createElement('div')
    const load = vi.fn()
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load, close() {} } })
    try {
      expect(target.querySelector('.signal-bands')).toBeNull()
      const box = await openLevels(target)
      expect(box.querySelector('.trial-voice')).toBeNull()
      const detail = await openBands(box)
      expect(detail.querySelector('summary')?.textContent).toContain('2 de 4 variantes')
      expect(detail.textContent).toContain('En señales muy tenues')
      const cards = [...detail.querySelectorAll('.measure')]
      expect(cards.map(c => c.querySelector('strong')?.textContent)).toEqual([
        'Canal 1 activo', 'Canal 0 alternativo', 'Pico objetivo 75 %', 'Pasaaltos 100 Hz + pico',
      ])
      expect(cards.map(c => [...c.querySelectorAll('dd')].map(x => x.textContent?.trim()))).toEqual([
        ['0 %', '19 %', '81 %', '0 %'], [], [], ['1 %', '11 %', '38 %', '50 %'],
      ])
      expect(cards[1]?.textContent).toContain('Cero digital')
      expect(cards[2]?.textContent).toContain('Sin medición por banda')
      expect(cards[3]?.textContent).toContain('Señal muy tenue')
      for (const card of cards.slice(0, 3)) expect(card.textContent).not.toContain('Señal muy tenue')
      for (const card of [cards[0]!, cards[3]!]) {
        expect(card.querySelector('dl')?.getAttribute('aria-label')).toBe(card.querySelector('strong')!.textContent)
        expect([...card.querySelectorAll('dt')].map(x => x.textContent)).toEqual([
          'Menos de 125 Hz', '125 a menos de 1.000 Hz', '1.000 a menos de 4.000 Hz', '4.000 a 8.000 Hz',
        ])
        expect(card.querySelectorAll('svg[aria-hidden="true"]')).toHaveLength(4)
        for (const dd of card.querySelectorAll('dd')) {
          expect(dd.textContent?.trim()).toBe(dd.querySelector('rect')!.getAttribute('width') + ' %')
        }
      }
      expect(detail.querySelector('audio, video, button, a, form, input, [title], [hidden], .outcome')).toBeNull()
      expect(detail.textContent).not.toMatch(/NaN|Infinity|Nexa|Casa ficticia/)
      detail.querySelector('summary')!.click()
      await vi.waitFor(() => expect(detail.querySelector('dl, p, svg')).toBeNull())
      await openBands(box)
      box.querySelector('summary')!.click()
      await vi.waitFor(() => expect(target.querySelector('.signal-bands')).toBeNull())
      expect((await openLevels(target)).querySelector('.signal-bands[open], .signal-bands dd')).toBeNull()
      expect(request).not.toHaveBeenCalled()
      expect(load).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
    }
    expect(target.textContent).toBe('')
  })

  it('keeps bands closed across new receipts even when the room, revision and row index are reused', async () => {
    const make = (bands?: number[]) => privatePage([{ ...row, signal_trials: {
      ...row.signal_trials, neutral: { ...trial, levels: bands ? { ...active, bands } : active },
    } }], 'fixture', 'revision', 0, privateReviewDetails)
    const pages = writable(make([73, 12, 10, 5]))
    const current = fromStore(pages)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, {
      target, props: { get page() { return current.current }, busy: false, load() {}, close() {} },
    })
    try {
      const previous = await openBands(await openLevels(target))
      expect(previous.textContent).toContain('73 %')
      pages.set(make())
      await tick()
      expect(target.contains(previous)).toBe(false)
      expect((await openLevels(target)).querySelector('.signal-bands')).toBeNull()
      pages.set(make([11, 12, 16, 61]))
      await tick()
      const next = await openBands(await openLevels(target))
      expect(next.textContent).toContain('61 %')
      expect(next.textContent).not.toContain('73 %')
      pages.set(make([73, 12, 10, 5]))
      await tick()
      expect(target.contains(next)).toBe(false)
      expect((await openLevels(target)).querySelector('.signal-bands[open], .signal-bands dd')).toBeNull()
    } finally {
      await unmount(view)
    }
  })

  it('compares activity only on request and keeps a missing reading distinct from zero', async () => {
    const activity = { frames: 25, voiced: 16, strong: 12, longest: 6 }
    const source = { ...row, signal_trials: {
      ...row.signal_trials,
      neutral: { ...trial, trial_voice: activity },
      other_neutral: { ...missing, trial_voice: { frames: 25, voiced: 0, strong: 0, longest: 0 } },
      peak: { ...row.signal_trials.peak, trial_voice: { ...activity, strong: 1, longest: 1 } },
    } }
    const page = privatePage([source], 'fixture', 'revision', 0)
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const target = document.createElement('div')
    const load = vi.fn()
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load, close() {} } })
    try {
      expect(target.querySelector('.trial-voice')).toBeNull()
      const box = await openLevels(target)
      const detail = await openVoice(box)
      expect(detail.querySelector('summary')?.textContent).toContain('3 de 4 variantes')
      expect(detail.textContent).toContain('bloques completos de 80 ms')
      expect(detail.textContent).toContain('0,5')
      expect(detail.textContent).toContain('RMS ≥ 0,006')
      expect(detail.textContent).toContain('no identifican palabras')
      expect(detail.querySelector('.voice-bounds')).toBeNull()
      const cards = [...detail.querySelectorAll('.measure')]
      expect(cards.map(c => c.querySelector('strong')?.textContent)).toEqual([
        'Canal 1 activo', 'Canal 0 alternativo', 'Pico objetivo 75 %', 'Pasaaltos 100 Hz + pico',
      ])
      expect(cards.map(c => [...c.querySelectorAll('dd')].map(x => x.textContent?.trim()))).toEqual([
        ['16 de 25', '12', '480 ms · 6 bloques'], ['0 de 25', '0', '0 ms · 0 bloques'],
        ['16 de 25', '1', '80 ms · 1 bloque'], [],
      ])
      expect(cards[3]?.textContent).toContain('Sin medición de voz')
      expect(detail.querySelector('audio, video, button, a, form, input, [title], [hidden]')).toBeNull()
      expect(detail.textContent).not.toMatch(/NaN|Infinity|Nexa|Casa ficticia/)
      detail.querySelector('summary')!.click()
      await vi.waitFor(() => expect(detail.querySelector('dl, p')).toBeNull())
      await openVoice(box)
      box.querySelector('summary')!.click()
      await vi.waitFor(() => expect(target.querySelector('.trial-voice')).toBeNull())
      expect((await openLevels(target)).querySelector('.trial-voice[open]')).toBeNull()
      expect(request).not.toHaveBeenCalled()
      expect(load).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
    }
    expect(target.textContent).toBe('')
  })

  it('distinguishes separated, zero, single and unknown activity intervals on the same crop', async () => {
    const none = { frames: 25, voiced: 0, strong: 0, longest: 0 }
    const source = { ...row, signal_trials: {
      neutral: { ...trial, trial_voice: { frames: 25, voiced: 16, strong: 12, longest: 6,
        bounds: { first: 1, last: 25, first_strong: 2, last_strong: 23 } } },
      other_neutral: { ...missing, trial_voice: { ...none,
        bounds: { first: 0, last: 0, first_strong: 0, last_strong: 0 } } },
      peak: { ...trial, trial_voice: { frames: 25, voiced: 1, strong: 1, longest: 1,
        bounds: { first: 7, last: 7, first_strong: 7, last_strong: 7 } } },
      hp100: { ...trial, trial_voice: none },
    } }
    const page = privatePage([source], 'fixture', 'revision', 0)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const box = await openLevels(target)
      expect(box.querySelector('.voice-bounds')).toBeNull()
      const detail = await openVoice(box)
      const cards = [...detail.querySelectorAll('.measure')]
      const times = cards.map(card => [...card.querySelectorAll('.voice-bounds dd')].map(el =>
        el.children.length ? [...el.children].map(child => child.textContent?.trim()) : el.textContent?.trim()))
      expect(times).toEqual([
        [['Primero · 0–80 ms', 'Último · 1.920–2.000 ms'], ['Primero · 80–160 ms', 'Último · 1.760–1.840 ms']],
        ['Sin bloques positivos', 'Sin bloques positivos'],
        ['Único · 480–560 ms', 'Único · 480–560 ms'], [],
      ])
      expect(cards[3]?.textContent).toContain('Sin posiciones registradas')
      expect(detail.textContent).toContain('desde el inicio del recorte')
      expect(detail.textContent).toContain('Puede haber pausas')
      expect(detail.textContent).toContain('no confirman que se haya cortado')
      expect(detail.querySelector('audio, video, button, a, form, input, [title], [hidden]')).toBeNull()
      detail.querySelector('summary')!.click()
      await vi.waitFor(() => expect(box.querySelector('.voice-bounds')).toBeNull())
    } finally { await unmount(view) }
  })

  it('labels counted blocks and time ranges separately when Silero alone detects voice', async () => {
    const activity = { frames: 25, voiced: 2, strong: 0, longest: 0,
      bounds: { first: 3, last: 10, first_strong: 0, last_strong: 0 } }
    const source = { ...row, signal_trials: { ...row.signal_trials,
      neutral: { ...trial, trial_voice: activity } } }
    const page = privatePage([source], 'fixture', 'revision', 0)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const detail = await openVoice(await openLevels(target))
      const card = detail.querySelector('.measure')!
      expect([...card.querySelectorAll('dt')].map(t => t.textContent)).toEqual([
        'Voz según Silero', 'De ellos, con RMS ≥ 0,006', 'Racha máxima con voz y nivel',
        'Límites de voz', 'Límites de voz y nivel',
      ])
      expect([...card.querySelectorAll('dd')].slice(0, 3).map(t => t.textContent?.trim()))
        .toEqual(['2 de 25', '0', '0 ms · 0 bloques'])
      const positions = card.querySelectorAll('.voice-bounds dd')
      expect([...positions[0]!.children].map(el => el.textContent?.trim()))
        .toEqual(['Primero · 160–240 ms', 'Último · 720–800 ms'])
      expect(positions[1]?.textContent?.trim()).toBe('Sin bloques positivos')
      expect(card.textContent).not.toMatch(/Sin medición|Sin posiciones/)
    } finally { await unmount(view) }
  })

  it('isolates whole-window measurements, missing counts and digital zero by variant', async () => {
    const page = privatePage([windowed], 'fixture', 'revision', 0)
    const target = document.createElement('div')
    const load = vi.fn()
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load, close() {} } })
    try {
      const levels = await openLevels(target)
      expect(levels.querySelector('.paired-windows')).toBeNull()
      const detail = await openWindows(levels)
      expect(detail.querySelector('summary')?.textContent).toContain('20 ms · 3 de 4 variantes')
      expect(detail.textContent).toContain('100 bloques completos')
      const cards = [...detail.querySelectorAll('.measure')]
      expect(cards).toHaveLength(4)
      expect(cards[0]?.querySelector('strong')?.textContent).toContain('activo')
      expect([...cards[0]!.querySelectorAll('dd')].map(d => d.textContent?.trim())).toEqual([
        '20 · 20%', '65 · 65%', '0 · 0%', '2', '180 ms · 9 bloques', '100 ms · 5 bloques',
      ])
      expect(cards[1]?.querySelector('strong')?.textContent).toContain('alternativo')
      expect(cards[1]?.textContent).toContain('100 · 100%')
      expect(cards[2]?.textContent).toContain('1 · 1%')
      expect(cards[3]?.textContent).toContain('Sin medición por bloques')
      expect(cards[3]?.querySelector('dl')).toBeNull()
      expect(detail.textContent).toContain('pausa natural')
      expect(detail.textContent).toContain('mismo tiempo')
      expect(detail.textContent).not.toMatch(/NaN|Infinity/)
      expect(detail.querySelector('audio, video, input, form, a, button')).toBeNull()
      detail.querySelector('summary')!.click()
      await vi.waitFor(() => expect(detail.querySelector('dl, p')).toBeNull())
      await openWindows(levels)
      levels.querySelector('summary')!.click()
      await vi.waitFor(() => expect(levels.querySelector('.windows')).toBeNull())
      expect(load).not.toHaveBeenCalled()
      expect(request).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
    }
  })

  it.each([0, 1])('keeps simultaneous blocks separate for each crop with channel %i active', async live => {
    const page = privatePage([{ ...paired, channels: { ...wire.channels, live_channel: live } },
      { ...windowed, index: 1 }], 'fixture', 'revision', 0)
    const target = document.createElement('div')
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      expect((await openLevels(target)).querySelector('.paired-windows')).toBeNull()
      const levels = await openLevels(target, 1)
      const detail = await openPair(levels)
      expect(target.querySelectorAll('.paired-windows')).toHaveLength(1)
      expect(detail.querySelector('caption')?.textContent)
        .toContain('canal ' + live + ' activo y el canal ' + (1 - live) + ' alternativo')
      expect([...detail.querySelectorAll('th[scope="col"]')].map(c => c.textContent))
        .toEqual(['Bloques', 'Desde el inicio', 'Desde los 10 ms'])
      expect([...detail.querySelectorAll('th[scope="row"]')].map(c => c.textContent)).toEqual([
        'Bloques completos', 'Ambos tenues', 'Activo tenue y alternativo fuerte', 'Alternativo tenue y activo fuerte',
        'En racha del activo', 'En racha del alternativo',
      ])
      expect([...detail.querySelectorAll('td')].map(c => c.textContent))
        .toEqual(['100', '99', '2', '1', '11', '13', '12', '14', '4', '3', '2', '1'])
      expect(detail.textContent).toContain('por separado')
      expect(detail.querySelector('.channel-timing')).toBeNull()
      expect(detail.querySelector('.timing-absent')?.textContent).toContain('no incluye medición de desfase')
      expect(detail.textContent).not.toMatch(/199|NaN|Infinity|Nexa|USB/)
      expect(detail.querySelector('audio, video, input, form, a, button')).toBeNull()
      detail.querySelector('summary')!.click()
      await vi.waitFor(() => expect(detail.querySelector('table, p')).toBeNull())
      await openPair(levels)
      levels.querySelector('summary')!.click()
      await vi.waitFor(() => expect(levels.querySelector('.paired-windows')).toBeNull())
      expect(request).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
    }
    expect(target.textContent).toBe('')
  })

  it.each([19, 21])('reports the unmeasured tail of a %i ms clip without dividing by zero', async duration_ms => {
    const samples = duration_ms * 16
    const blocks = Math.floor(duration_ms / 20)
    const levels = { ...silent, samples, zeros: samples, zero_run: samples, windows: { ...blank, blocks, quiet: blocks } }
    const page = privatePage([{ ...sample, duration_ms,
      signal_trials: { ...sample.signal_trials, neutral: { ...trial, levels } },
    }], 'fixture', 'revision', 0)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const detail = await openWindows(await openLevels(target))
      expect(detail.textContent).toContain(blocks ? 'tramo final de 1 ms' : 'menos de 20 ms')
      expect(detail.querySelectorAll('dl')).toHaveLength(blocks)
      expect(detail.textContent).not.toMatch(/NaN|Infinity/)
    } finally {
      await unmount(view)
    }
  })

  it.each(['recovered', 'follow_up'])('presents %s times and measurements without a simulated room or effect', async kind => {
    const control = { ...trial, text: '<em>Ensayo sintético</em>', levels: { ...active, samples: 33280 },
      trial_voice: { frames: 26, voiced: 18, strong: 15, longest: 7 } }
    const live = kind === 'recovered' ? 0 : 1
    const page = privatePage([{ ...sample, kind, duration_ms: 2080, admitted: true,
      text: trial.text, channels: { ...wire.channels, live_channel: live, frames: 26 },
      evaluation: { ...sample.evaluation, origin: kind, first: trial.guess },
      signal_trials: { neutral: control, peak: control, hp100: sample.signal_trials.hp100 } }],
      'fixture', 'revision', 0)
    const target = document.createElement('div')
    const load = vi.fn()
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load, close() {} } })
    try {
      const header = target.querySelector('article header')!.textContent
      expect(header).toContain(kind === 'recovered' ? 'Captura recuperada' : 'Seguimiento')
      expect(header).toContain('Sin simulación')
      expect(header).toContain('Registro · ')
      expect(header).toContain('Duración · 2,08 s')
      expect(header).toContain('Admitido')
      const trials = target.querySelector('article .signal-trials')!
      expect(trials.querySelectorAll('dt')).toHaveLength(3)
      expect(trials.textContent).toContain('Canal ' + live + ' activo · Sin ajustes')
      expect(trials.textContent).toContain('desde el inicio del recorte')
      expect(trials.textContent).toContain('ubicación')
      expect(trials.textContent).toContain('no ejecuta pedidos')
      expect(trials.textContent).toContain(control.text)
      expect(trials.querySelectorAll('.detector')).toHaveLength(4)
      const box = await openLevels(target)
      expect(box.querySelector('caption')?.textContent).toContain('2.080 ms')
      expect((await openVoice(box)).textContent).toContain('560 ms · 7 bloques')
      expect(target.querySelector('.outcome, .signal-pairs, .text-pairs, .ambient-signals, article em, audio, video')).toBeNull()
      expect(target.querySelector('article a, article form, article button, .channel-timing')).toBeNull()
      const label = kind === 'recovered' ? 'Capturas recuperadas' : 'Seguimientos'
      const buttons = target.querySelectorAll<HTMLButtonElement>('.signal-guide button')
      expect([...buttons].map(b => b.textContent)).toEqual([label + ' · 1 tramo'])
      buttons[0]!.click()
      expect(target.querySelector('.signal-step')?.textContent).toContain('Tramo 1 · ' + label)
      expect(load).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
    }
    expect(target.textContent).toBe('')
  })

  it('keeps missing measurements separate from silence on a partial block after failed recognition', async () => {
    const n = incomplete.duration_ms * 16
    const failed = { ...missing, levels: { ...near, samples: n, peak_abs: 32768, zero_run: 1 },
      trial_voice: { frames: 63, voiced: 20, strong: 4, longest: 2,
        bounds: { first: 1, last: 63, first_strong: 3, last_strong: 62 } } }
    const page = privatePage([{ ...incomplete, signal_trials: { ...incomplete.signal_trials, peak: failed } }],
      'fixture', 'revision', 0)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const box = await openLevels(target)
      expect(box.querySelector('summary')?.textContent).toContain('1 de 3 variantes')
      expect(box.querySelector('caption')?.textContent).toContain('5.080 ms · 81.280 muestras')
      expect(box.querySelectorAll('td[colspan="2"]')).toHaveLength(2)
      expect(box.querySelector('tbody tr')?.textContent).toContain('Sin medición')
      expect(box.textContent).toContain('0,0625 ms')
      const detail = await openVoice(box)
      expect(detail.textContent).toContain('tramo final de 40 ms')
      expect(detail.textContent).toContain('20 de 63')
      expect(detail.textContent).toContain('Último · 4.960–5.040 ms')
      expect(detail.textContent).toContain('Último · 4.880–4.960 ms')
      expect(detail.textContent).not.toContain('5.080 ms')
      expect(box.textContent).toContain('0,0')
      expect(target.textContent).toContain('No se envió a ejecución')
      expect(target.textContent).toContain('filtro de calidad')
      expect(target.querySelector('.outcome, audio, video')).toBeNull()
    } finally {
      await unmount(view)
    }
  })
})

// The receipt and permission checks are real. Only network and window
// notifications are replaced, so the release barrier is exercised as well.
describe('private measurements are retired with the page', () => {
  type Stage = 'capture' | 'confirmation'
  type PublicView = 'profiles' | 'captures' | 'groups' | 'preview' | 'transcript'
  async function openReader(delay?: { stage: Stage; wait: Promise<void>; held: () => void },
    ordinary: Partial<Record<PublicView, object[]>> = {}) {
    const issued = new Map<PublicView, string>()
    const acknowledged: string[] = []
    const review = { enabled: true, private_mode: true, persistence_failed: false, revision: 'test' }
    const reads: {
      revision: string; rate_replay: boolean; quality_reasons: boolean; channel_timing: boolean
      trial_voice: boolean; turn_signals: boolean; voice_bounds: boolean; signal_bands: boolean; literal_probe: boolean; cap_levels: boolean
    }[] = []
    const target = document.createElement('div')
    const live = new EventTarget()
    const frames: string[] = []
    const visibleOnAck: boolean[] = []
    const pause = { onmessage: null as null | (() => void), close: vi.fn() }
    const subscribed: string[] = []
    vi.stubGlobal('BroadcastChannel', class {
      constructor(name: string) { subscribed.push(name); return pause }
    })
    vi.stubGlobal('WebSocket', class {
      readyState = 1
      addEventListener = live.addEventListener.bind(live)
      close() { this.readyState = 3 }
      send(data: string) {
        const { type, receipts } = JSON.parse(data)
        if (type === 'live_ack') for (const item of receipts) acknowledged.push(item.ticket)
        frames.push(type)
        if (type === 'live_ack') visibleOnAck.push(!!target.querySelector(
          '.signal-levels, .text-pairs, .signal-pairs, .rate-replay, .literal-probe, .cap-levels, .signal-guide, .paired-guide, .signal-step, .quality-note, .trial-voice, .signal-bands, .channel-timing'))
      }
    })
    const receive = (value: object) => live.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(value) }))
    const connection_id = crypto.randomUUID()
    const channels = ['voices:captures', 'voices:profiles', 'voices:review']
    const event_id = crypto.randomUUID()
    const receipt = { ticket: crypto.randomUUID(), nonce: crypto.randomUUID() }
    const retire = () => receive({ type: 'rest_retire', channel: 'voices:captures',
      payload: { event_ids: [event_id], receipts: [{ event_id, ...receipt }] } })
    let delayed = false
    function deliver(stage: Stage, response: Response) {
      if (delayed || reads.length !== 1 || delay?.stage !== stage) return response
      delayed = true
      // Release the original reply even if AbortSignal fired during transit.
      delay.held()
      return delay.wait.then(() => response)
    }
    function publicPage(view: PublicView, channel: string) {
      const rows = ordinary[view]
      if (!rows) return json({ connection_id, channel, snapshot: null })
      const ticket = crypto.randomUUID()
      issued.set(view, ticket)
      const now = Math.floor(Date.now() / 1000)
      return json({ connection_id, channel, next_cursor: null, snapshot: {
        channel, observed_at: now, expires_at: now + 120, event_id: crypto.randomUUID(),
        receipt: { ticket, nonce: crypto.randomUUID() }, rows, next_cursor: null,
      } })
    }
    const who = identity(['home:read', 'voices:read', 'voices:review', 'admin:manage', 'conversations:read'], 'operator')
    const fetcher = transport((path, options) => {
      if (path === '/api/admin/auth/whoami') return who()
      if (path === '/api/home/catalog') return json({ rooms: [{ room_id: 'fixture', name: 'Prueba' }] })
      if (path === '/api/admin/command-review') return deliver('confirmation', json(review))
      if (path === '/api/voices/profiles') return publicPage('profiles', 'voices:profiles')
      if (path.startsWith('/api/voices/captures/' + '2'.repeat(32) + '/transcript')) {
        return publicPage(path.endsWith('?view=analysis&room_id=fixture') ? 'preview' : 'transcript', 'voices:review')
      }
      if (path !== '/api/voices/captures/query') throw new Error('Unexpected path')
      const channel = 'voices:captures'
      const request = JSON.parse(String(options.body))
      if (request.view !== 'private_review') return publicPage(request.view === 'analysis' ? 'groups' : 'captures', channel)
      reads.push(request)
      const now = Date.now()
      const response = json({ connection_id, channel, snapshot: {
        channel, observed_at: now / 1000, expires_at: Math.floor(now / 1000) + 120,
        event_id: reads.length === 1 ? event_id : crypto.randomUUID(),
        receipt: reads.length === 1 ? receipt : { ticket: crypto.randomUUID(), nonce: crypto.randomUUID() },
        rows: request.revision === 'renewed' ? [{
          ...sample, at_ms: now, expires_at: Math.floor(now / 1000) + 60,
          text: 'Nueva lectura sintética.', signal_trials: undefined,
        }] : [{
          ...incomplete, index: 4, at_ms: now, expires_at: Math.floor(now / 1000) + 60,
          evaluation: { ...incomplete.evaluation, cap_levels: { live: 1, ch0_dbfs: null, ch1_dbfs: -91 } },
        }, {
          ...sample, index: 3, at_ms: now, expires_at: Math.floor(now / 1000) + 60,
          kind: 'recovered', channels: wire.channels, evaluation: { ...sample.evaluation, origin: 'recovered' },
          signal_trials: { ...sample.signal_trials, neutral: { ...trial, text: 'Recuperada sintética.' } },
        }, { ...paired, at_ms: now, expires_at: Math.floor(now / 1000) + 60,
          signal_trials: { ...paired.signal_trials, other_neutral: {
            ...paired.signal_trials.other_neutral, quality: 8,
            levels: { ...active, windows, bands: [6, 17, 44, 33] },
            trial_voice: { frames: 25, voiced: 18, strong: 15, longest: 7,
              bounds: { first: 2, last: 25, first_strong: 4, last_strong: 24 } },
            channel_timing: { strong_at_zero: 0, confident_halves: 0, contrast: null },
          } },
          evaluation: { ...paired.evaluation, second_failure: 'quality', second_quality: 1,
            status: 'unavailable', third_failure: 'empty', replay,
            rate_replay: { peak_11: 0.56, frame_11: 11, peak_12: 0.1, frame_12: 12 },
            literal_probe: { label: 4, band: 2 } },
        }, {
          ...sample, index: 1, at_ms: now, expires_at: Math.floor(now / 1000) + 90,
          signal_trials: { ...sample.signal_trials, peak: { ...sample.signal_trials.neutral, text: 'Otra prueba.' } },
        }],
      } })
      return deliver('capture', response)
    })
    const session = new Session(fetcher)
    await session.start()
    const view = mount(VoiceReview, { target, props: { session } })
    const dispose = async () => {
      await unmount(view)
      session.dispose()
      expect(pause.close).toHaveBeenCalledOnce()
    }
    try {
      await tick()
      live.dispatchEvent(new Event('open'))
      receive({ type: 'live_reset', payload: { id: crypto.randomUUID(), nonce: crypto.randomUUID() } })
      await vi.waitFor(() => expect(frames).toContain('live_reset_ack'))
      receive({ type: 'rest_ready', connection_id, channels })
      await vi.waitFor(() => expect(target.querySelector<HTMLButtonElement>('button')?.disabled).toBe(false))
      clickButton(target, 'Analizar conversaciones')
      await vi.waitFor(() => expect(target.querySelector('option[value="fixture"]')).not.toBeNull())
      const room = target.querySelector('select')!
      room.value = 'fixture'
      room.dispatchEvent(new Event('change', { bubbles: true }))
      await vi.waitFor(() => expect(target.textContent).toContain('Limpiar vista'))
      return { target, room, review, reads, pause, retire, visibleOnAck, fetcher, subscribed, dispose, issued, acknowledged }
    } catch (error) {
      await dispose()
      throw error
    }
  }

  it.each([
    ['profiles', 'voice_bounds', 'Perfil de prueba'], ['captures', 'channel_timing', 'Captura 1'],
    ['groups', 'first_strong', 'Grupo 1'], ['preview', 'trial_voice', 'Vista de prueba'],
    ['transcript', 'quality_reasons', 'Texto de prueba'],
    ['profiles', 'bands', 'Perfil de prueba'], ['captures', 'signal_bands', 'Captura 1'],
    ['groups', 'bands', 'Grupo 1'], ['preview', 'signal_bands', 'Vista de prueba'],
    ['transcript', 'bands', 'Texto de prueba'],
    ['profiles', 'signal_bands', 'Perfil de prueba'], ['captures', 'bands', 'Captura 1'],
    ['groups', 'signal_bands', 'Grupo 1'], ['preview', 'bands', 'Vista de prueba'],
    ['transcript', 'signal_bands', 'Texto de prueba'],
    ['profiles', 'literal_probe', 'Perfil de prueba'], ['captures', 'literal_probe', 'Captura 1'],
    ['groups', 'literal_probe', 'Grupo 1'], ['preview', 'literal_probe', 'Vista de prueba'],
    ['transcript', 'literal_probe', 'Texto de prueba'],
    ['profiles', 'cap_levels', 'Perfil de prueba'], ['captures', 'cap_levels', 'Captura 1'],
    ['groups', 'cap_levels', 'Grupo 1'], ['preview', 'cap_levels', 'Vista de prueba'],
    ['transcript', 'cap_levels', 'Texto de prueba'],
  ] as const)('retires %s and rejects the entire receipt on nested %s', async (scope, key, visible) => {
    const id = '2'.repeat(32)
    const data: Record<PublicView, object[]> = {
      profiles: [{ id: '1'.repeat(32), name: 'Perfil de prueba', revision: 1 }],
      captures: [{ id, room_id: 'fixture', duration_s: 2, review_available: false }],
      groups: [{ id, room_id: 'fixture', captured_at_unix_ms: Date.now(), conversation_index: 1, pattern_index: null }],
      preview: [{ id, transcript: 'Vista de prueba', transcript_scope: 'preview' }],
      transcript: [{ id, transcript: 'Texto de prueba', transcript_scope: 'preview' }],
    }
    // Accept identical containers and row counts first. In the second receipt
    // change only a key in the last row, or in the sole review sample.
    const reading = scope === 'preview' || scope === 'transcript'
    const metadata: Record<string, unknown> = { note: 'Dato público' }
    const item = { ...data[scope][0], detail: [metadata] }
    if (reading) data[scope] = [item]
    else data[scope].push({ ...item, id: '3'.repeat(32) })
    const { target, reads, issued, acknowledged, dispose } = await openReader(undefined, data)
    try {
      const analysis = scope === 'groups' || scope === 'preview'
      clickButton(target, analysis ? 'Consultar grupos' : 'Volver a perfiles')
      await vi.waitFor(() => expect(target.textContent).toContain(analysis ? 'Grupo 1' : 'Captura 1'))
      if (reading || scope === 'captures') clickButton(target, 'Leer')
      if (scope === 'captures') await vi.waitFor(() => expect(target.textContent).toContain('Texto de prueba'))
      await vi.waitFor(() => expect(target.textContent).toContain(visible))
      const prior = issued.get(scope)
      expect(prior).toBeDefined()
      if (reading) {
        clickButton(target, analysis ? 'Cerrar texto' : 'Cerrar muestra')
        await tick()
      }
      metadata[key] = key === 'cap_levels' ? { live: 0, ch0_dbfs: -24, ch1_dbfs: null }
        : key === 'bands' ? [6, 17, 44, 33] : key === 'signal_bands' ? true : { note: 'Dato reservado' }
      clickButton(target, reading ? 'Leer' : analysis ? 'Consultar grupos' : 'Actualizar voces')
      await vi.waitFor(() => expect(target.querySelector('[role=alert]')?.textContent)
        .toBe('No se pudo verificar la respuesta del servidor.'))
      const rejected = issued.get(scope)
      expect(rejected).not.toBe(prior)
      await vi.waitFor(() => expect(acknowledged).toEqual(expect.arrayContaining([prior, rejected])))
      expect(target.textContent).not.toContain(visible)
      expect(target.textContent).not.toMatch(/Dato reservado|Texto de prueba|Vista de prueba/)
      expect(target.querySelector('.signal-levels, .voice-bounds, audio')).toBeNull()
      expect(reads).toHaveLength(0)
    } finally { await dispose() }
  })

  it('never negotiates private activity on the capture list or group analysis', async () => {
    const { target, reads, fetcher, dispose } = await openReader()
    try {
      clickButton(target, 'Consultar grupos')
      await vi.waitFor(() => expect(fetcher.mock.calls.flatMap(([path, options]) =>
        path === '/api/voices/captures/query' ? [JSON.parse(String(options?.body))] : []))
        .toEqual([{ limit: 50 }, { view: 'analysis', room_id: 'fixture', limit: 50 }]))
      expect(reads).toHaveLength(0)
      expect(target.querySelector('.voice-bounds, .signal-levels')).toBeNull()
    } finally { await dispose() }
  })

  it.each(['pause', 'expiry', 'close', 'pagehide'])('clears the mounted view before acknowledging %s', async reason => {
    const { target, pause, visibleOnAck, fetcher, subscribed, dispose } = await openReader()
    try {
      clickButton(target, 'Leer transcripciones privadas')
      await vi.waitFor(() => expect(target.querySelector('.signal-levels')).not.toBeNull())
      expect(target.querySelectorAll('.rate-replay .detector')).toHaveLength(2)
      expect(target.querySelectorAll('.cap-levels')).toHaveLength(1)
      const cap = target.querySelector('details.cap-levels')!
      cap.querySelector('summary')!.click()
      await vi.waitFor(() => expect(cap.textContent).toContain('-91 dBFS'))
      expect(target.querySelectorAll('.literal-probe')).toHaveLength(1)
      const phrase = target.querySelector('details.literal-probe')!
      phrase.querySelector('summary')!.click()
      await vi.waitFor(() => expect(phrase.textContent).toContain('Apagado del escritorio'))
      expect(target.querySelectorAll('.quality-note')).toHaveLength(2)
      const requests = fetcher.mock.calls.length
      const flagged = fetcher.mock.calls.flatMap(([path, options]) => {
        const body = JSON.parse(String(options?.body ?? '{}'))
        return ['ambient_signals', 'signal_windows', 'paired_windows', 'rate_replay', 'quality_reasons',
          'channel_timing', 'trial_voice', 'turn_signals', 'voice_bounds', 'signal_bands', 'literal_probe', 'cap_levels']
          .some(key => key in body)
          ? [{ path, method: options?.method, body }] : []
      })
      expect(flagged).toEqual([{ path: '/api/voices/captures/query', method: 'POST', body: {
        view: 'private_review', room_id: 'fixture', revision: 'test', before: 0,
        ambient_signals: true, signal_windows: true, paired_windows: true, rate_replay: true,
        quality_reasons: true, channel_timing: true, trial_voice: true, turn_signals: true, voice_bounds: true,
        signal_bands: true, literal_probe: true, cap_levels: true,
      } }])
      expect(Object.keys(flagged[0]!.body).slice(-5))
        .toEqual(['turn_signals', 'voice_bounds', 'signal_bands', 'literal_probe', 'cap_levels'])
      expect(target.textContent).toContain('Recuperada sintética.')
      const details = await openLevels(target)
      expect(details.textContent).toContain('32.000 muestras')
      const bands = await openBands(details)
      expect(bands.querySelector('dl')?.getAttribute('aria-label')).toBe('Canal 0 alternativo')
      expect(bands.textContent).toContain('44 %')
      const voice = await openVoice(details)
      expect(voice.textContent).toContain('560 ms · 7 bloques')
      expect(voice.textContent).toContain('Primero · 240–320 ms')
      const detail = await openWindows(details)
      expect(detail.textContent).toContain('180 ms · 9 bloques')
      const simultaneous = await openPair(details)
      expect(simultaneous.textContent).toContain('Desde los 10 ms')
      expect(simultaneous.querySelector('.channel-timing')?.textContent).toContain('menos de 2,4 s')
      const text = target.querySelector<HTMLDetailsElement>('details.text-pairs')!
      expect(text).not.toBeNull()
      text.querySelector('summary')!.click()
      await vi.waitFor(() => expect(text.querySelector('.jumps')).not.toBeNull())
      text.querySelector<HTMLElement>('.jumps > summary')!.click()
      expect(text.querySelector('details.jumps[open] button')).not.toBeNull()
      expect(target.textContent).toContain(trial.text)
      target.querySelector<HTMLElement>('.signal-guide > summary')!.click()
      await vi.waitFor(() => expect(target.querySelector('.paired-guide')?.textContent).toContain('sin estimación en 1'))
      target.querySelector<HTMLButtonElement>('.paired-guide button')!.click()
      expect(target.querySelector('.signal-step')?.textContent).toContain('racha tenue')
      expect(subscribed).toContain('nexa-review-pause')
      if (reason === 'pause') pause.onmessage!()
      else if (reason === 'expiry') {
        // The row expires before its enclosing receipt.
        vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 61_000)
        window.dispatchEvent(new Event('focus'))
      } else if (reason === 'close') clickButton(target, 'Ocultar transcripciones')
      else window.dispatchEvent(new Event('pagehide'))
      await vi.waitFor(() => expect(visibleOnAck).toEqual([false]))
      expect(target.querySelector('.review-text, .signal-levels, .text-pairs, .signal-pairs, .rate-replay, .literal-probe, .cap-levels, audio, video')).toBeNull()
      expect(target.querySelector('.signal-guide, .paired-guide, .signal-step, .quality-note, .trial-voice, .signal-bands, .channel-timing')).toBeNull()
      expect(target.textContent).not.toContain('-91 dBFS')
      expect(target.textContent).not.toContain('Rechazo de calidad')
      expect(target.textContent).not.toContain('duración ×1,1')
      expect(target.textContent).not.toContain('Otra prueba.')
      expect(target.textContent).not.toContain('Recuperada sintética.')
      expect(target.textContent).not.toContain('32.000 muestras')
      expect(target.textContent).not.toContain('Energía por banda')
      expect(target.textContent).not.toContain('44 %')
      expect(target.textContent).not.toContain('560 ms · 7 bloques')
      expect(target.textContent).not.toContain('Primero · 240–320 ms')
      expect(target.textContent).not.toContain('180 ms · 9 bloques')
      expect(target.textContent).not.toContain('Desde los 10 ms')
      expect(target.textContent).not.toContain('Desfase entre canales')
      expect(target.textContent).not.toContain('sin estimación en 1')
      expect(target.textContent).not.toContain(trial.text)
      expect(fetcher).toHaveBeenCalledTimes(requests)
    } finally { await dispose() }
  })

  it.each([
    ['capture', 'pagehide'], ['capture', 'clear'], ['capture', 'pause'],
    ['capture', 'remote pause'], ['capture', 'remote renewal'],
    ['confirmation', 'pagehide'], ['confirmation', 'pause'], ['confirmation', 'retire'],
    ['confirmation', 'expiry'], ['confirmation', 'expiry before timer'], ['confirmation', 'offline'],
  ] as const)('never mounts a stale %s after %s, even when reopening the same room',
    async (stage, reason) => {
      const delay = deferred<void>()
      const held = vi.fn()
      const wait = reason === 'offline'
        ? delay.promise.then(() => { throw new TypeError('Network unavailable') })
        : delay.promise
      const { target, room, review, reads, pause, retire, visibleOnAck, fetcher, dispose } =
        await openReader({ stage, wait, held })
      const toggle = target.querySelector<HTMLButtonElement>('.button-row button')!
      const exposed = vi.fn()
      const sensitive = '.review-text, .rate-replay, .literal-probe, .cap-levels, .quality-note, .trial-voice, .signal-bands, .channel-timing, .paired-guide, audio, video'
      const observer = new MutationObserver(records => {
        // Also catch a page that was attached and then synchronously removed.
        for (const change of records) for (const node of change.addedNodes) {
          if (node instanceof Element && (node.matches(sensitive) || node.querySelector(sensitive))) exposed()
        }
      })
      observer.observe(target, { childList: true, subtree: true })
      try {
        clickButton(target, 'Leer transcripciones privadas')
        await vi.waitFor(() => expect(held).toHaveBeenCalledOnce())
        expect(reads[0]).toMatchObject({ revision: 'test', rate_replay: true,
          quality_reasons: true, channel_timing: true, trial_voice: true, turn_signals: true, voice_bounds: true,
          signal_bands: true, literal_probe: true, cap_levels: true })
        expect(toggle.disabled).toBe(true)
        if (reason === 'pagehide') window.dispatchEvent(new Event('pagehide'))
        else if (reason === 'clear') clickButton(target, 'Limpiar vista')
        else if (reason === 'retire') retire()
        else if (reason === 'expiry' || reason === 'expiry before timer') {
          // The wall clock can cross the earliest row deadline before the
          // scheduled timer runs, e.g. while a page resumes.
          vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 61_000)
          if (reason === 'expiry') window.dispatchEvent(new Event('focus'))
        } else if (reason !== 'offline') {
          // A separate device changes the revision without a local broadcast.
          review.enabled = reason === 'remote renewal'
          review.revision = review.enabled ? 'renewed' : 'paused'
          if (reason === 'pause') pause.onmessage!()
        }
        delay.resolve()
        await vi.waitFor(() => expect(toggle.disabled).toBe(false))
        await tick()
        expect(exposed).not.toHaveBeenCalled()
        if (reason === 'retire' || reason === 'offline') expect(visibleOnAck).toEqual([false])
        if (reason === 'offline' || reason === 'remote renewal' || reason === 'remote pause') {
          expect(target.querySelector('[role="alert"]')).not.toBeNull()
        }
        expect(target.textContent).not.toContain('Otra prueba.')
        expect(reads).toHaveLength(1)
        observer.disconnect()

        review.enabled = true
        review.revision = 'renewed'
        room.value = 'fixture'
        room.dispatchEvent(new Event('change', { bubbles: true }))
        await tick()
        clickButton(target, 'Leer transcripciones privadas')
        await vi.waitFor(() => expect(target.textContent).toContain('Nueva lectura sintética.'))
        expect(reads.map(r => r.revision)).toEqual(['test', 'renewed'])
        expect(target.textContent).not.toContain('Recuperada sintética.')
        expect(target.textContent).not.toContain('Otra prueba.')
        expect(target.textContent).not.toContain(trial.text)
        expect(target.querySelector('.rate-replay, .literal-probe, .cap-levels, .quality-note, .trial-voice, .signal-bands, .channel-timing, .paired-guide, audio, video')).toBeNull()
        expect(fetcher.mock.calls.some(([path]) => String(path).startsWith('/api/voices/captures/') &&
          path !== '/api/voices/captures/query')).toBe(false)
      } finally {
        observer.disconnect()
        delay.resolve()
        await dispose()
      }
    })
})
