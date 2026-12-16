import { describe, expect, it } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import { signalPairs, textPairsWithoutReplay } from '../src/lib/privateSignalPairs'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'
import incomplete from './privateIncomplete.json'

const { signal_trials: trials, ...plain } = sample
const { neutral: done, peak: pending, hp100: unavailable } = trials
const threshold = Math.fround(0.40)
const below = threshold - 2 ** -25
const replay = (primary_peak: number, probe_peak = 0) => ({ primary_peak, probe_peak, primary_ms: 80, probe_ms: 80 })
const base = { ...done, replay: replay(threshold) }
const failed = { ...unavailable, failure: 'empty', replay: replay(below) }
const levels = { samples: 32000, peak_abs: 32767, rms_floor: 183, bias_abs: 1, zeros: 1279,
  zero_run: 1279, repeat_frames: 0, near_full: 1, rails: 1, x2_limit: 1, x4_limit: 1 }
const otherLevels = { ...levels, zeros: 1280, zero_run: 1280, rails: 0 }
const channel = (signals: object) => ({ ...sample, channels: wire.channels, signal_trials: { ...trials, ...signals } })
const page = (...items: object[]) => privatePage(items.map((item, i) => ({ ...item, index: i + 501 })).reverse(),
  'fixture', 'never-copy-this-revision', 0)
const summary = (...items: object[]) => signalPairs(page(...items).rows)

describe('paired primary replay on the visible private page', () => {
  it('partitions complete text pairs across all replay combinations without retaining their content', () => {
    const variants = ['other_neutral', 'peak', 'hp100'] as const
    for (let mask = 0; mask < 16; mask++) {
      const readings = Object.fromEntries(['neutral', ...variants].map((key, i) => [
        key, { ...(mask & (1 << i) ? base : done), text: i ? done.text.normalize('NFD') : done.text },
      ]))
      const { rows } = page(channel(readings))
      const acoustic = signalPairs(rows)
      const texts = textPairsWithoutReplay(rows)
      for (const key of variants) {
        const pair = acoustic.comparisons.find(c => c.key === key)!
        const textPair = texts.comparisons.find(c => c.key === key)
        expect(pair.bothTexts + (textPair?.pairs ?? 0)).toBe(1)
        expect(pair.changed + (textPair?.positions.length ?? 0)).toBe(1)
      }
      expect(texts.paired).toBe(mask === 15 ? 0 : 1)
      expect(texts.different).toBe(texts.paired)
      expect(JSON.stringify(texts)).not.toMatch(/Nexa|fixture|revision|501|50000|session|probe_peak|primary_peak/)
    }
  })
  it('counts each alternative on its own subset and each displayed row once, independently of live readings', () => {
    const ambient = { ...plain, kind: 'conversation', session: 500, voice: 1, admitted: null,
      evaluation: { ...plain.evaluation, origin: 'ambient', status: 'unavailable', replay: replay(1) } }
    const input = page(ambient, channel({
      neutral: { ...base, levels }, other_neutral: { ...failed, levels: otherLevels },
      peak: { ...base, text: done.text + '.' }, hp100: { ...base, replay: replay(0.40, 1) },
    }), channel({
      neutral: { ...failed, failure: 'quality' }, other_neutral: base, peak: done,
      hp100: { ...failed, failure: 'storage' },
    }), channel({ peak: base, hp100: base }), {
      ...incomplete, signal_trials: { neutral: base, peak: pending, hp100: { ...base, text: done.text.normalize('NFD') } },
    })
    const prior = JSON.stringify(input)
    const result = signalPairs(input.rows)
    expect(result).toMatchObject({ paired: 3, different: 3 })
    expect(result.comparisons).toEqual([
      { key: 'other_neutral', available: 2, pairs: 2, bothTexts: 0, changed: 0,
        active: { texts: 1, exclusive: 1, measured: 1, rails: 1, zeros: 0 },
        variant: { texts: 1, exclusive: 1, measured: 1, rails: 0, zeros: 1 },
        differences: [{ position: 1, text: 'active', crossing: 'active' },
          { position: 2, text: 'variant', crossing: 'variant' }] },
      { key: 'peak', available: 4, pairs: 1, bothTexts: 1, changed: 1,
        active: { texts: 1, exclusive: 0, measured: 1, rails: 1, zeros: 0 },
        variant: { texts: 1, exclusive: 0, measured: 0, rails: 0, zeros: 0 },
        differences: [{ position: 1, text: 'different', crossing: null }] },
      { key: 'hp100', available: 4, pairs: 3, bothTexts: 2, changed: 1,
        active: { texts: 2, exclusive: 0, measured: 1, rails: 1, zeros: 0 },
        variant: { texts: 2, exclusive: 0, measured: 0, rails: 0, zeros: 0 },
        differences: [{ position: 4, text: 'different', crossing: null }] },
    ])
    expect(JSON.stringify(result)).not.toMatch(/Nexa|fixture|revision|501|50000|session|probe_peak|primary_peak/)
    expect(JSON.stringify(input)).toBe(prior)
  })

  it('uses the raw main detector at f32 precision on both failed readings, including exactly 0.40', () => {
    const roundUp = 0.40 - 1e-9
    expect(Math.fround(roundUp)).toBe(threshold)
    const { comparisons } = summary(...[below, roundUp, 0.40, threshold, 1].map(score =>
      channel({ neutral: failed, peak: { ...failed, replay: replay(score, 1) } })))
    expect(comparisons[0]).toMatchObject({
      available: 5, pairs: 5, bothTexts: 0, changed: 0, active: { texts: 0, exclusive: 0 },
      variant: { texts: 0, exclusive: 4 },
      differences: [1, 2, 3, 4].map(position => ({ position, text: null, crossing: 'variant' })),
    })
  })

  it('never substitutes the initial reading, a replay for another row or one-sided text for a pair', () => {
    expect(summary(plain)).toEqual({ paired: 0, different: 0, comparisons: [] })
    const result = summary(sample, channel({ neutral: base }), channel({ peak: base, hp100: failed }))
    expect(result).toMatchObject({ paired: 0, different: 0 })
    expect(result.comparisons.map(c => [c.available, c.pairs, c.active.texts, c.variant.texts, c.differences]))
      .toEqual([[3, 0, 0, 0, []], [3, 0, 0, 0, []]])
  })

  it('limits a full page to 24 distinct positions even when every variant differs', () => {
    const item = channel({ neutral: base, other_neutral: failed, hp100: failed, peak: failed })
    const result = summary(...Array.from({ length: 24 }, () => item))
    expect(result).toMatchObject({ paired: 24, different: 24 })
    for (const variant of result.comparisons) {
      expect(variant.differences.map(({ position }) => position)).toEqual(Array.from({ length: 24 }, (_, i) => i))
    }
  })
})
