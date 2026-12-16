import { mount, unmount } from 'svelte'
import { describe, expect, it, vi } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'
import incomplete from './privateIncomplete.json'

const replay = { primary_peak: 0.4, primary_ms: 80, probe_peak: 0.9, probe_ms: 160 }
const rates = { peak_11: 0.1, frame_11: 1, peak_12: 0.9, frame_12: 30 }
const base = { ...sample, channels: wire.channels }
const evaluation = { ...sample.evaluation, status: 'unavailable', second_failure: 'quality', third_failure: 'quality' }
const failed = { ...sample.signal_trials.hp100, failure: 'quality' }
const names = ['neutral', 'other_neutral', 'peak', 'hp100'] as const
const rejected = (quality: unknown) => ({ ...failed, quality })
const read = (item: object) => privatePage([item], 'fixture', 'revision', 0).rows[0]!
const trial = (name: typeof names[number], result: object) =>
  read({ ...base, signal_trials: { ...sample.signal_trials, [name]: result } })

describe('private rejection filters per reading', () => {
  it('retains exactly the optional field on each reader, independently of the acoustic replay', () => {
    expect(read({ ...base, evaluation }).evaluation).toEqual(evaluation)
    for (const name of names) expect(trial(name, failed).signal_trials?.[name]).toEqual(failed)
    for (let quality = 1; quality <= 8; quality++) {
      for (const diagnostic of [{}, { replay }]) {
        const reasons = { ...evaluation, second_quality: quality, third_quality: 9 - quality, ...diagnostic }
        expect(read({ ...base, evaluation: reasons }).evaluation).toEqual(reasons)
        for (const name of names) {
          const reading = { ...rejected(quality), ...diagnostic }
          expect(trial(name, reading).signal_trials?.[name]).toEqual(reading)
        }
      }
    }
    const archived = { ...incomplete, signal_trials: { ...incomplete.signal_trials, peak: rejected(8) } }
    expect(read(archived).signal_trials).toEqual(archived.signal_trials)
    const partial = { ...evaluation, third_quality: 2, replay, rate_replay: rates }
    expect(read({ ...base, evaluation: partial }).evaluation).toEqual(partial)
  })

  it('rejects empty, malformed and reserved combinations everywhere, including with a valid replay', () => {
    for (const value of [undefined, null, '', '1', true, false, {}, [2], { code: 2 }, NaN, Infinity, -Infinity,
      -1, -0, 0, 1.1, 7.5, 9, 10, 11, 12, 13, 14, 15, 16, 255, 2 ** 32 + 1]) {
      for (const key of ['second_quality', 'third_quality']) {
        expect(() => read({ ...base, evaluation: { ...evaluation, [key]: value } })).toThrow()
      }
      for (const name of names) {
        expect(() => trial(name, { ...rejected(value), replay })).toThrow()
      }
    }
  })

  it('requires the matching unavailable quality rejection, with no raw explanation or misplaced detail', () => {
    for (const failure of wire.failures.filter(f => f !== 'quality')) {
      for (const slot of ['second', 'third']) {
        expect(() => read({ ...base, evaluation: { ...evaluation,
          [slot + '_failure']: failure, [slot + '_quality']: 1 } })).toThrow()
      }
      for (const name of names) expect(() => trial(name, { ...rejected(8), failure })).toThrow()
    }
    const second = { ...evaluation, second_quality: 1 }
    const third = { ...evaluation, third_quality: 1 }
    expect(() => read({ ...base, check: 'pending', evaluation: second })).toThrow()
    expect(() => read({ ...base, check: 'done', alternative: 'Prueba', evaluation: { ...second, second: evaluation.first } })).toThrow()
    for (const invalid of [
      { ...third, status: 'pending' }, { ...third, status: 'done', text: 'Prueba', third: evaluation.first },
      { ...sample.evaluation, second_quality: 1, third_failure: 'quality', status: 'unavailable' },
      { ...sample.evaluation, third_quality: 1, second_failure: 'quality', status: 'unavailable' },
      { ...third, quality: 1 }, { ...second, first_quality: 8 }, { ...third, replay: { ...replay, quality: 2 } },
      { ...third, no_speech_prob: 0.9 }, { ...second, message: 'Prueba' },
    ]) expect(() => read({ ...base, evaluation: invalid })).toThrow()
    for (const field of ['quality', 'quality_reasons', 'second_quality', 'third_quality']) {
      expect(() => read({ ...base, [field]: 2 })).toThrow()
      expect(() => read({ ...base, signal_trials: { ...sample.signal_trials, [field]: 2 } })).toThrow()
    }
    for (const name of names) {
      for (const invalid of [
        ...Object.values(sample.signal_trials).map(r => ({ ...r, quality: 2 })),
        { ...failed, third_quality: 4 }, { ...failed, second_quality: 4 }, { ...rejected(8), error: 'Prueba' },
        { ...rejected(1), text: 'Prueba' }, { ...rejected(7), replay: { ...replay, quality: 1 } },
      ]) expect(() => trial(name, invalid)).toThrow()
    }
  })

  it('explains only the failed intervals per reader and variant without claiming silence or performing I/O', async () => {
    const page = privatePage([{ ...base,
      evaluation: { ...evaluation, second_quality: 3, third_quality: 7, replay, rate_replay: rates },
      signal_trials: { neutral: rejected(1), other_neutral: { ...rejected(2), replay }, peak: rejected(4), hp100: rejected(8) },
    }], 'fixture', 'revision', 0)
    const target = document.createElement('div')
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const labels = ['Probabilidad de ausencia de voz · 0 a 0,7', 'Confianza media en escala logarítmica · −1,1 a 0',
        'Compresión del texto · 0,1 a 2,4', 'formato o la preparación']
      const slots = target.querySelectorAll('.reading, dl.comparison dd')
      expect(slots).toHaveLength(7)
      for (const [i, code] of [0, 3, 7, 1, 2, 4, 8].entries()) {
        const hint = slots[i]!.querySelector('.quality-note')
        expect(!!hint).toBe(code !== 0)
        const note = hint?.textContent ?? ''
        labels.forEach((text, bit) => expect(note.includes(text)).toBe(!!(code & (1 << bit))))
        expect(note.includes('no confirma que faltara voz')).toBe(!!(code & 1))
        expect(note).not.toMatch(/Nexa|sintética|Prueba|no_speech_prob|avg_logprob|compression_ratio|silencio/)
      }
      expect(target.querySelectorAll('.rate-replay .detector, dl.comparison .detector')).toHaveLength(4)
      expect(target.querySelector('.quality-note [id], .quality-note [title], a, input, audio, video')).toBeNull()
      expect(request).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
      vi.restoreAllMocks()
    }
    expect(target.textContent).toBe('')
  })
})
