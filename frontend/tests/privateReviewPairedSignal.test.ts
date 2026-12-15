import { mount, unmount } from 'svelte'
import { describe, expect, it, vi } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'

const active = sample.signal_trials.neutral
const other = {
  status: 'done', text: '<em>Apagá la luz del living</em>',
  guess: { named: false, intent: 'light_off', target: 'living', percent: null },
}
const paired = {
  ...sample,
  channels: { ...wire.channels, levels_dbfs: wire.levels_dbfs },
  signal_trials: { ...sample.signal_trials, other_neutral: other },
}
const read = (row: unknown) => privatePage([row], 'fixture', 'rev', 0)
const patch = (other_neutral: unknown) => read({
  ...paired, signal_trials: { ...sample.signal_trials, other_neutral },
})

describe('private neutral reading of the paired channel', () => {
  it('keeps the old three readings and the two independent channel states', () => {
    expect(read(sample).rows[0]?.signal_trials).toEqual(sample.signal_trials)
    expect(read({ ...sample, channels: wire.channels, evaluation: { ...sample.evaluation, origin: 'secondary' } })
      .rows[0]?.signal_trials).toEqual(sample.signal_trials)
    for (const reading of [active, other, sample.signal_trials.peak, sample.signal_trials.hp100]) {
      expect(patch(reading).rows[0]?.signal_trials).toEqual({ ...sample.signal_trials, other_neutral: reading })
    }
    for (const frames of [1, 87]) {
      const channels = { live_channel: 0, frames, voice_frames: 1, background_frames: 0,
        power_ratio_db: [null, null], zero_frames: [0, 0], clipped_samples: [0, 0] }
      const row = { ...paired, channels, duration_ms: frames * 80 }
      expect(read(row).rows[0]?.channels).toEqual(channels)
      expect(() => read({ ...row, duration_ms: frames * 80 + 1 })).toThrow()
    }
  })

  it('requires a current direct command with the matching validated channel pair', () => {
    const { origin: _, ...noOrigin } = sample.evaluation
    const { channels: __, ...noPair } = paired
    const { signal_trials: ___, ...noTrials } = paired
    expect(() => read(noPair)).toThrow()
    expect(() => read({ ...paired, evaluation: noOrigin })).toThrow()
    expect(() => read({ ...noTrials, other_neutral: other })).toThrow()
    for (const origin of ['ambiguous', 'secondary', 'cut', { direct: null }, null]) {
      expect(() => read({ ...paired, evaluation: { ...sample.evaluation, origin } })).toThrow()
    }
    for (const [kind, origin] of [['follow_up', 'follow_up'], ['conversation', 'ambient'], ['recovered', 'recovered']]) {
      expect(() => read({ ...paired, kind, evaluation: { ...sample.evaluation, origin },
        ...(kind === 'conversation' ? { admitted: null, session: 1 } : {}) })).toThrow()
    }
    for (const p of [{ frames: 24 }, { live_channel: 2 }, { sample_rate: 16000 }, { zero_frames: [25, 0] },
      { levels_dbfs: null }, { levels_dbfs: { ...wire.levels_dbfs, voice: [0, 0] } }]) {
      expect(() => read({ ...paired, channels: { ...paired.channels, ...p } })).toThrow()
    }
    for (const p of [{ duration_ms: 7000 }, { channels: null }, { continues: true }, { interrupted: true },
      { room_id: 'other' }, { expires_at: 86451 }]) {
      expect(() => read({ ...paired, ...p })).toThrow()
    }
  })

  it('never accepts null, extra fields, arrays, inconsistent states or oversized text', () => {
    for (const invalid of [null, undefined, false, [], [other], Object.values(other), {},
      { ...other, extra: 'x' }, { ...other, guess: Object.values(other.guess) },
      { ...other, guess: { ...other.guess, raw: 'x' } }, { ...other, guess: active.guess, status: 'pending' },
      { ...other, guess: null }, { ...other, status: 'unavailable' }, { ...other, status: 'unknown' },
      { status: 'unavailable', text: null }, { status: 'pending', text: null, guess: active.guess }]) {
      expect(() => patch(invalid)).toThrow()
    }
    for (const text of [null, '', ' ', 'a\0b', 'x\n', '\ufeff', 'x\ud800', 'ñ'.repeat(257), 'x'.repeat(513)]) {
      expect(() => patch({ ...other, text })).toThrow()
    }
    expect(() => patch({ ...other, text: 'ñ'.repeat(256) })).not.toThrow()
    const rows = Array.from({ length: 24 }, (_, i) => ({ ...paired, index: 24 - i }))
    expect(privatePage(rows, 'fixture', 'rev', 0).rows).toHaveLength(24)
    expect(() => privatePage([{ ...paired, index: 25 }, ...rows], 'fixture', 'rev', 0)).toThrow()
  })

  it.each([0, 1])('pairs active channel %i with its opposite without storing or dispatching', async live => {
    const page = read({ ...paired, channels: { ...paired.channels, live_channel: live } })
    const target = document.createElement('div')
    const load = vi.fn()
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    try {
      const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load, close() {} } })
      try {
        const detail = target.querySelectorAll('details')[1]!
        expect(detail.open).toBe(false)
        detail.querySelector('summary')?.click()
        expect(detail.open).toBe(true)
        const labels = [...detail.querySelectorAll('dt')].map(n => n.textContent)
        expect(labels).toHaveLength(4)
        expect(labels[0]).toContain('Canal ' + live + ' activo')
        expect(labels[1]).toContain('Canal ' + (1 - live) + ' alternativo')
        expect(labels.slice(0, 2).every(s => s?.includes('Sin ajustes'))).toBe(true)
        expect(labels[2]).toContain('75 %')
        expect(labels[3]).toContain('100 Hz')
        const readings = [...detail.querySelectorAll('dd')].map(n => n.textContent)
        expect(readings[0]).toContain(active.text)
        expect(readings[1]).toContain(other.text)
        expect(readings[1]).toContain('Apagar luz · Living')
        expect(readings.slice(2)).toEqual(['Pendiente', 'Sin resultado'])
        for (const text of ['mismo intervalo', 'sin pistas', 'canal activo', 'simulación', 'no ejecuta pedidos']) {
          expect(detail.textContent).toContain(text)
        }
        expect(target.querySelectorAll('.reading')).toHaveLength(3)
        expect(detail.querySelector('em, .outcome, a, button, audio, video, form')).toBeNull()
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

  it.each([[sample.signal_trials.peak, 'Pendiente'], [sample.signal_trials.hp100, 'Sin resultado']] as const)(
    'keeps incomplete paired readings independent (%s)', async (reading, expected) => {
      const target = document.createElement('div')
      const view = mount(PrivateTranscripts, { target, props: { page: patch(reading), busy: false, load() {}, close() {} } })
      try {
        const [neutral, opposite] = target.querySelectorAll('article dl dd')
        expect(neutral?.textContent).toContain(active.text)
        expect(opposite?.textContent).toBe(expected)
        expect(opposite?.querySelector('p')).toBeNull()
      } finally {
        await unmount(view)
      }
    },
  )

  it('does not repeat identical private text or infer a fourth result from another row', async () => {
    const page = privatePage([
      { ...paired, signal_trials: { ...sample.signal_trials, other_neutral: active } },
      { ...sample, channels: wire.channels, index: 1 },
    ], 'fixture', 'rev', 0)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const [legacy, current] = target.querySelectorAll('article dl')
      expect(legacy?.querySelectorAll('dt')).toHaveLength(3)
      expect(current?.querySelectorAll('dt')).toHaveLength(4)
      expect(current?.textContent?.split(active.text)).toHaveLength(2)
      expect(current?.querySelectorAll('dd')[1]?.textContent).toContain('Mismo texto que el canal activo')
    } finally {
      await unmount(view)
    }
  })
})
