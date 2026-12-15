import { mount, unmount } from 'svelte'
import { describe, expect, it, vi } from 'vitest'
import { privatePage, simulatedOutcome, voiceLabel } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateIncomplete.json'
import command from './privateSignalTrials.json'
import wire from './privateReviewWire.json'

const { evaluation, signal_trials: trials } = sample
const read = (row: unknown) => privatePage([row], 'fixture', 'rev', 0)
const project = (patch: object) => read({ ...sample, evaluation: { ...evaluation, ...patch } })

describe('private audio discarded at the duration limit', () => {
  it('accepts precisely the cap durations, measured voice and private readings', () => {
    for (let duration_ms = 5080; duration_ms <= 7000; duration_ms += 80) {
      expect(read({ ...sample, duration_ms }).rows[0]?.duration).toBe(duration_ms)
    }
    for (let vad_voice_ms = 240; vad_voice_ms <= 5000; vad_voice_ms += 40) {
      expect(project({ vad_voice_ms }).rows[0]?.evaluation).toEqual({ ...evaluation, vad_voice_ms })
    }
    const pending = { ...sample, check: 'unavailable', alternative: null,
      evaluation: { ...evaluation, status: 'pending', text: null, second: null, third: null, second_failure: 'busy' } }
    expect(read(pending).rows[0]?.evaluation).toEqual(pending.evaluation)
    const failed = { ...pending.evaluation, status: 'unavailable', third_failure: 'operation' }
    expect(read({ ...pending, evaluation: failed }).rows[0]?.evaluation).toEqual(failed)
    for (const bad of [null, true, 0, '240', undefined, 200, 241, 240.5, 5040, NaN, Infinity]) {
      expect(() => project({ vad_voice_ms: bad })).toThrow()
    }
    for (const duration_ms of [5000, 5080.5, 5120, 7001, 7080, '5080']) {
      expect(() => read({ ...sample, duration_ms })).toThrow()
    }
  })

  it('requires explicit evidence, rejects incomplete pages and never infers a command', () => {
    for (const [key, nested] of [
      ['row', ['session', 'voice', 'text', 'admitted', 'signal_trials', 'alternative']],
      ['evaluation', ['origin', 'first', 'vad_voice_ms']],
      ['signal_trials', ['neutral', 'peak', 'hp100']],
    ] as const) {
      for (const field of nested) {
        const row = { ...structuredClone(sample), index: 1 }
        Reflect.deleteProperty(key === 'row' ? row : row[key], field)
        expect(() => privatePage([sample, row], 'fixture', 'rev', 0)).toThrow()
      }
    }
    for (const patch of [
      { kind: 'command' }, { session: 1 }, { voice: 1 }, { changed: true }, { continues: true },
      { interrupted: true }, { admitted: null }, { admitted: true }, { admitted: 0 },
      { channels: wire.channels }, { channels: null }, { signal_trials: null }, { vad_voice_ms: 240 },
      { primary_status: 'skipped' }, { text: sample.alternative, evaluation: { ...evaluation, first: evaluation.second } },
      { signal_trials: { ...trials, other_neutral: trials.neutral } },
      { signal_trials: { ...trials, other_neutral: null } },
      { signal_trials: { ...trials, neutral: { ...trials.neutral, pcm: 'unexpected' } } },
      { audio: 'unexpected' },
    ]) expect(() => read({ ...sample, ...patch })).toThrow()
    for (const patch of [
      { changed: true }, { possible_miss: true }, { origin: 'cut' }, { origin: 'direct' },
      { origin: null }, { primary_status: null }, { primary_status: 'skipped' }, { first: evaluation.second },
      { second: Object.values(evaluation.second) }, { replay: [0.2, 0.1, 80, 80] }, { third_failure: 'empty' },
    ]) expect(() => project(patch)).toThrow()
    const inherited = Object.assign(Object.create({ origin: 'incomplete' }), evaluation)
    Reflect.deleteProperty(inherited, 'origin')
    expect(() => read({ ...sample, evaluation: inherited })).toThrow()
    expect(read(command).rows[0]?.evaluation).toEqual(command.evaluation)
    for (const patch of [{ vad_voice_ms: 240 }, { vad_voice_ms: null }, { origin: 'incomplete' }]) {
      expect(() => read({ ...command, evaluation: { ...command.evaluation, ...patch } })).toThrow()
    }
    expect(() => read({ ...command, vad_voice_ms: 240 })).toThrow()
  })

  it('keeps the replay within the partial last frame and the private page bounds', () => {
    const replay = { primary_peak: 1, probe_peak: 0, primary_ms: 80, probe_ms: 7840 }
    const row = { ...sample, duration_ms: 7000, evaluation: { ...evaluation, replay } }
    const rows = Array.from({ length: 24 }, (_, i) => ({ ...row, index: 24 - i }))
    expect(privatePage(rows, 'fixture', 'rev', 0).rows).toHaveLength(24)
    expect(() => privatePage([{ ...row, index: 25 }, ...rows], 'fixture', 'rev', 0)).toThrow()
    expect(() => project({ replay })).toThrow()
    expect(() => read({ ...row, evaluation: { ...evaluation, replay: { ...replay, probe_ms: 7920 } } })).toThrow()
  })

  it('never borrows the microphone room or a direct neighbour’s destination', () => {
    const next = { ...command, room_id: 'escritorio', index: 3, text: sample.alternative,
      evaluation: { ...command.evaluation, first: evaluation.second } }
    const partial = { ...sample, room_id: 'escritorio', alternative: 'Nexa, apagá la luz',
      evaluation: { ...evaluation, second: { ...evaluation.second, intent: 'clarify', target: null } } }
    const rows = privatePage([next, partial], 'escritorio', 'rev', 0).rows
    expect(rows.map(row => row.kind)).toEqual(['incomplete', 'command'])
    expect(rows[0]?.evaluation.second).toEqual(partial.evaluation.second)
    expect(simulatedOutcome(rows[0]!, 'second')).toBeNull()
    expect(simulatedOutcome(rows[0]!, 'third')).toBeNull()
    expect(simulatedOutcome(rows[1]!, 'first')).toContain('la luz del hall')
  })

  it('shows the exact VAD duration without any live attribution, effect or additional request', async () => {
    const page = read(sample)
    const row = page.rows[0]!
    expect(voiceLabel(row)).toBe('Audio incompleto')
    for (const slot of ['first', 'second', 'third'] as const) expect(simulatedOutcome(row, slot)).toBeNull()
    const target = document.createElement('div')
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const load = vi.fn()
    try {
      const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load, close() {} } })
      try {
        const article = target.querySelector('article')!
        for (const label of ['Audio incompleto', 'Límite de duración', '240 ms de voz', 'VAD',
          'No se envió a ejecución', 'Sin transcripción en vivo', sample.alternative, evaluation.text]) {
          expect(article.textContent).toContain(label)
        }
        expect(article.textContent).not.toMatch(/Admitido|Pedido|Casa ficticia|Posible activación perdida|Difiere/)
        expect(article.querySelector('button, a, form, audio, video, .outcome')).toBeNull()
        expect(target.querySelector('h5')).toBeNull()
        article.querySelector('summary')!.click()
        expect(article.querySelectorAll('dt')).toHaveLength(3)
        expect(article.textContent).toContain(trials.neutral.text)
        expect(load).not.toHaveBeenCalled()
        expect(request).not.toHaveBeenCalled()
        expect(storage).not.toHaveBeenCalled()
      } finally {
        await unmount(view)
      }
      expect(target.textContent).toBe('')
    } finally {
      request.mockRestore()
      storage.mockRestore()
    }
  })
})
