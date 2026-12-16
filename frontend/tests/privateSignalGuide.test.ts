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

describe('private signal itinerary', () => {
  it('requires two measured neutral views for OWW, including failed readings with peaks', () => {
    expect(guide(legacy, sample, pair(above, trials.peak), pair(trials.neutral, below), pair(above, above),
      pair(below, { ...below, replay: { ...below.replay, probe_peak: 0 } }),
      { ...sample, signal_trials: { neutral: above, peak: { ...below, levels: close }, hp100: below } }))
      .toEqual({ requests: [], ambient: [] })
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
      ['Canal 1 activo · racha tenue con el otro canal fuerte durante 100 ms',
        'Canal 0 alternativo · racha tenue con el otro canal fuerte durante 100 ms'],
      ['Canal 1 activo · racha tenue entre bloques fuertes', 'Canal 0 alternativo · racha tenue entre bloques fuertes'],
      ['Canal activo · racha tenue entre bloques fuertes'],
    ])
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
