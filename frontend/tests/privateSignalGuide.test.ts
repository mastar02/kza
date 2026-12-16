import { mount, tick, unmount } from 'svelte'
import { fromStore, writable } from 'svelte/store'
import { describe, expect, it, vi } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import { signalGuide } from '../src/lib/privateSignalGuide'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'
import incomplete from './privateIncomplete.json'

const { signal_trials: trials, ...legacy } = sample
const channels = { ...wire.channels, clipped_samples: [0, 0], zero_frames: [0, 0] }
const replay = { primary_peak: 0.40 - 1e-9, probe_peak: 0, primary_ms: 80, probe_ms: 80 }
const above = { ...trials.neutral, replay }
const below = { ...trials.hp100, failure: 'quality',
  replay: { ...replay, primary_peak: Math.fround(0.40) - 2 ** -25, probe_peak: 1 } }
const pair = (neutral: object, other_neutral: object, live_channel = 1) => ({
  ...sample, channels: { ...channels, live_channel }, signal_trials: { ...trials, neutral, other_neutral },
})
const levels = { samples: 32000, peak_abs: 32440, rms_floor: 168, bias_abs: 0, zeros: 1280, zero_run: 1279,
  near_full: 0, rails: 0, x2_limit: 1, x4_limit: 1, repeat_frames: 0 }
const close = { ...levels, peak_abs: 32441, near_full: 1 }
const windows = { blocks: 100, quiet: 30, strong: 55, near_full: 0, gap_runs: 1, gap_blocks: 2, max_gap: 2 }
const phase = { blocks: 100, both_quiet: 5, live_quiet_other_strong: 3, other_quiet_live_strong: 2, live_gap: 0, other_gap: 0 }
const ambient = { ...sample, kind: 'conversation', admitted: null, session: 1, channels: wire.channels,
  evaluation: { ...sample.evaluation, origin: 'ambient' } }
const page = (...items: object[]) => privatePage(items.map((row, i) => ({ ...row, index: i + 8270 })).reverse(),
  'fixture', 'private-revision', 0)
const guide = (...items: object[]) => signalGuide(page(...items).rows)

// No internal gap or OWW disagreement. Bits 1 and 2 independently mark
// the 0 and 10 ms grids. Multiple matching blocks still count as one clip.
function contrast(live: number, other: number, timing?: number | null, near = false) {
  const blocks = (mask: number) => ({
    ...phase, blocks: mask === 1 ? 120 : 119,
    live_quiet_other_strong: live & mask ? 3 : 0, other_quiet_live_strong: other & mask ? 2 : 0,
  })
  const reading = (high: boolean) => ({ ...above, levels: { ...(high ? close : levels), samples: 38400,
    windows: { ...windows, blocks: 120, near_full: Number(high), gap_runs: 0, gap_blocks: 0, max_gap: 0 } } })
  const votes = timing === undefined ? {} : { channel_timing: {
    confident_halves: timing === null ? 0 : 2, strong_at_zero: timing === 0 ? 2 : 0,
    contrast: timing === null ? null : {
      ticks_10ms: timing, live_zero: 0, live_corrected: timing ? 5 : 0, other_zero: 0, other_corrected: 0,
    },
  } }
  return { ...sample, channels: { ...channels, frames: 30, clipped_samples: [0, Number(near)] }, duration_ms: 2400,
    signal_trials: { ...trials, neutral: reading(near), other_neutral: {
      ...reading(false), paired_windows: { aligned: blocks(1), shifted: blocks(2) }, ...votes,
    } } }
}

describe('private signal itinerary', () => {
  it('requires two measured neutral views for OWW, including failed readings with peaks', () => {
    expect(guide(legacy, sample, pair(above, trials.peak), pair(trials.neutral, below), pair(above, above),
      pair(below, { ...below, replay: { ...below.replay, probe_peak: 0 } }),
      { ...sample, signal_trials: { neutral: above, peak: { ...below, levels: close }, hp100: below } }))
      .toMatchObject({ requests: [], ambient: [], liveQuiet: [], otherQuiet: [], comparison: { measured: 0 } })
    for (const live of [0, 1]) {
      const { requests } = guide(pair(above, below, live), pair(below, above, live))
      expect(requests.map(r => r.notes)).toEqual([
        ['Canal ' + live + ' activo · solo este canal alcanza 0,40 en el ensayo OWW'],
        ['Canal ' + (1 - live) + ' alternativo · solo este canal alcanza 0,40 en el ensayo OWW'],
      ])
    }
  })

  it('keeps the S16 and zero-run boundaries, ignores simulated gain, and deduplicates overlapping raw evidence', () => {
    const neutral = { ...above, levels }
    const marked = { ...above, levels: { ...close, zero_run: 1280, repeat_frames: 1 } }
    const both = { ...pair(marked, neutral), channels: { ...channels, clipped_samples: [0, 1], zero_frames: [0, 1] } }
    const result = guide(pair(neutral, neutral), both, { ...legacy, channels: wire.channels }, ambient)
    expect(result.requests).toEqual([
      { position: 1, notes: ['Canal 1 activo · al menos 99 % de escala · 80 ms o más en cero digital · bloques repetidos de 80 ms'] },
      { position: 2, notes: ['Canal 1 activo · al menos 99 % de escala · 80 ms o más en cero digital',
        'Canal 0 alternativo · al menos 99 % de escala'] },
    ])
    expect(result.ambient).toEqual([{ ...result.requests[1], position: 3 }])
  })

  it('separates a single-channel gap from paired support without adding phases or counting one crop twice', () => {
    const base = { ...above, levels: { ...levels, windows } }
    const shifted = { ...phase, blocks: 99, live_gap: 1, other_gap: 2 }
    const { requests } = guide(pair(base, { ...base, paired_windows: { aligned: { ...phase, other_gap: 1 }, shifted } }),
      pair(base, { ...base, paired_windows: { aligned: phase, shifted: { ...phase, blocks: 99 } } }),
      { ...incomplete, signal_trials: { ...incomplete.signal_trials, neutral: { ...above,
        levels: { ...levels, samples: 81280, windows: { ...windows, blocks: 254 } } } } })
    expect(requests.map(r => r.notes)).toEqual([
      ['Canal 1 activo', 'Canal 0 alternativo'].map(label =>
        label + ' · tenue con el otro canal fuerte en ambas cuadrículas · racha tenue con el otro canal fuerte durante 100 ms'),
      ['Canal 1 activo', 'Canal 0 alternativo'].map(label =>
        label + ' · tenue con el otro canal fuerte en ambas cuadrículas · racha tenue entre bloques fuertes'),
      ['Canal activo · racha tenue entre bloques fuertes'],
    ])
  })

  it('keeps the actual intersection of each pair of grids apart from peaks and central timing', () => {
    // Both directions have 6/12 aligned, 5/12 shifted. They overlap on 3 vs 0 clips.
    const rows = Array.from({ length: 12 }, (_, i) => contrast(
      Number(i < 6) + 2 * Number(i >= 3 && i < 8), Number(i >= 1 && i < 7) + 2 * Number(i >= 7),
      i < 3 ? null : i < 6 ? 0 : i < 9 ? -10 : undefined, i < 3))
    const { requests, ambient: conversations, comparison, liveQuiet, otherQuiet } =
      guide(...rows, legacy, pair(above, above), ambient, incomplete)
    expect(comparison).toEqual({
      measured: 12, liveQuiet: { both: 3, alignedOnly: 3, shiftedOnly: 2, nearFull: 3 },
      otherQuiet: { both: 0, alignedOnly: 6, shiftedOnly: 5, nearFull: 0 },
      atZero: 3, nonzero: 3, abstained: 3, missing: 3,
    })
    expect(liveQuiet.map(entry => entry.position)).toEqual([0, 1, 2, 3, 4, 5, 6, 7])
    expect(otherQuiet.map(entry => entry.position)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    expect(requests).toHaveLength(12)
    expect(conversations).toHaveLength(1)
    expect(requests[4]).toBe(liveQuiet[4])
    expect(requests[4]).toBe(otherQuiet[3])
    expect(JSON.stringify(comparison)).not.toMatch(/fixture|Nexa|827\d|index/)
  })

  it('keeps measured zeros, without turning a corrected difference or a peak into a quiet-channel mark', () => {
    const result = guide(contrast(0, 0, 10), contrast(0, 0, undefined, true), contrast(0, 0, 0))
    expect(result.liveQuiet).toHaveLength(0)
    expect(result.otherQuiet).toHaveLength(0)
    expect(result.requests).toEqual([{ position: 1, notes: ['Canal 1 activo · al menos 99 % de escala'] }])
    expect(result.comparison).toMatchObject({ measured: 3, nonzero: 1, atZero: 1, missing: 1 })
    const flipped = contrast(1, 0, undefined, true)
    flipped.channels.live_channel = 0
    flipped.channels.clipped_samples = [1, 0]
    flipped.evaluation = { ...sample.evaluation, origin: 'ambiguous' }
    const reversed = guide(flipped)
    expect(reversed.liveQuiet[0]?.notes[0]).toContain('Canal 0 activo')
    expect(reversed.comparison).toMatchObject({ measured: 1, liveQuiet: { alignedOnly: 1, nearFull: 1 },
      otherQuiet: { nearFull: 0 } })
  })

  it('navigates edge-compatible differences by direction and clears them on close and page replacement', async () => {
    const input = writable(page(contrast(0, 1), legacy, contrast(2, 3, 0), contrast(3, 0, null)))
    const current = fromStore(input)
    const target = document.createElement('div')
    document.body.append(target)
    const load = vi.fn()
    const view = mount(PrivateTranscripts, {
      target, props: { get page() { return current.current }, busy: false, load, close() {} },
    })
    const step = () => target.querySelector<HTMLElement>('.signal-step')!
    const table = () => target.querySelector<HTMLElement>('.paired-guide')!
    const open = async () => {
      target.querySelector<HTMLElement>('.signal-guide > summary')!.click()
      await vi.waitFor(() => expect(table()).not.toBeNull())
    }
    try {
      await tick()
      expect(table()).toBeNull()
      await open()
      expect(table().querySelector('caption')?.textContent).toContain('medidos · 3')
      expect([...table().querySelectorAll('td')].map(cell => cell.textContent))
        .toEqual(['1', '1', '0', '1', '1', '0', '0', '0'])
      expect(table().textContent).toContain('sin estimación en 1 · sin datos en 1')
      const buttons = () => table().querySelectorAll('button')
      expect([...buttons()].map(button => button.textContent)).toEqual(['Activo tenue · 2 recortes', 'Alternativo tenue · 2 recortes'])
      const cards = target.querySelectorAll('article')
      buttons()[0]!.click()
      expect(document.activeElement).toBe(step().querySelector('p'))
      expect(step().nextElementSibling).toBe(cards[2])
      expect(step().textContent).toContain('solo en la cuadrícula de 10 ms')
      expect(step().textContent).not.toMatch(/racha|falla|borde/)
      step().querySelectorAll('button')[1]!.click()
      expect(step().nextElementSibling).toBe(cards[3])
      expect(step().textContent).toContain('en ambas cuadrículas')
      step().querySelectorAll('button')[2]!.click()
      await vi.waitFor(() => expect(table()).toBeNull())
      expect(step()).toBeNull()
      expect(document.activeElement).toBe(target.querySelector('.signal-guide > summary'))
      await open()
      buttons()[1]!.click()
      expect(step().nextElementSibling).toBe(cards[0])
      expect(step().textContent).toContain('solo en la cuadrícula de 0 ms')
      for (const block of [table(), step()]) {
        expect(block.innerHTML).not.toMatch(/Prueba sintética|Nexa|fixture|revision|827\d|data-index/)
        expect(block.querySelector('audio, video, a, input, form, [id]')).toBeNull()
      }
      const old = table()
      input.set(page(contrast(0, 0)))
      await tick()
      expect(old.isConnected).toBe(false)
      expect(target.querySelector('.signal-guide[open], .signal-step, .paired-guide')).toBeNull()
      expect(target.contains(document.activeElement)).toBe(false)
      await open()
      expect(table().querySelector('caption')?.textContent).toContain('medidos · 1')
      expect([...table().querySelectorAll('td')].every(cell => cell.textContent === '0')).toBe(true)
      expect(buttons()).toHaveLength(0)
      input.set(page(ambient))
      await tick()
      target.querySelector<HTMLElement>('.signal-guide > summary')!.click()
      await tick()
      expect(table()).toBeNull()
      expect(load).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
      target.remove()
    }
    expect(target.textContent).toBe('')
  })

  it('visits only flagged positions in order, separately from conversations, without copying or requesting anything', async () => {
    const initial = page(...Array.from({ length: 24 }, (_, i) =>
      i === 1 || i === 23 ? pair(above, below) : i === 6 ? ambient : legacy))
    const original = JSON.stringify(initial)
    const input = writable(initial)
    const current = fromStore(input)
    const target = document.createElement('div')
    document.body.append(target)
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const load = vi.fn()
    const address = location.href
    const view = mount(PrivateTranscripts, {
      target, props: { get page() { return current.current }, busy: false, load, close() {} },
    })
    try {
      await tick()
      const cards = [...target.querySelectorAll('article')]
      expect(cards).toHaveLength(24)
      const summary = target.querySelector<HTMLElement>('.signal-guide > summary')!
      const step = () => target.querySelector<HTMLElement>('.signal-step')!
      expect(step()).toBeNull()
      summary.click()
      const paths = target.querySelectorAll<HTMLButtonElement>('.signal-guide button')
      expect([...paths].map(b => b.textContent)).toEqual(['Pedidos y audios incompletos · 2 tramos', 'Conversaciones · 1 tramo'])
      paths[0]!.click()
      const check = (index: number) => {
        expect(step().nextElementSibling).toBe(cards[index])
        expect(document.activeElement).toBe(step().querySelector('p'))
        expect(step().textContent).toContain('Tramo ' + (index + 1) + ' ·')
        for (const block of [summary.parentElement!, step()]) {
          expect(block.innerHTML).not.toMatch(/Prueba sintética|Nexa|fixture|revision|827\d|data-index/)
          expect(block.querySelector('audio, video, a, input, form, [id]')).toBeNull()
        }
      }
      check(1)
      expect(step().querySelectorAll('button')[0]!.disabled).toBe(true)
      step().querySelectorAll('button')[1]!.click()
      check(23)
      expect(step().querySelectorAll('button')[1]!.disabled).toBe(true)
      step().querySelectorAll('button')[0]!.click()
      check(1)
      step().querySelectorAll('button')[2]!.click()
      await tick()
      expect(step()).toBeNull()
      expect(document.activeElement).toBe(summary)
      summary.click()
      paths[1]!.click()
      check(6)
      expect(step().querySelectorAll('button')).toHaveLength(1)
      expect([...target.querySelectorAll('article')].every((a, i) => a === cards[i])).toBe(true)
      expect(JSON.stringify(initial)).toBe(original)
      const old = step()
      input.set({ ...initial, room: 'other', revision: 'later' })
      await tick()
      expect(old.isConnected).toBe(false)
      expect(step()).toBeNull()
      expect(target.querySelector('.signal-guide[open], article details[open]')).toBeNull()
      expect(target.contains(document.activeElement)).toBe(false)
      input.set(page(sample))
      await tick()
      expect(target.querySelector('.signal-guide')).toBeNull()
      expect(load).not.toHaveBeenCalled()
      expect(request).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
      expect(location.href).toBe(address)
    } finally {
      await unmount(view)
      vi.restoreAllMocks()
      target.remove()
    }
    expect(target.textContent).toBe('')
  })
})
