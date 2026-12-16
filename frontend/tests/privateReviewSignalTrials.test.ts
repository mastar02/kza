import { mount, unmount } from 'svelte'
import { describe, expect, it, vi } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateSignalTrials.json'

const { signal_trials: trials, ...legacy } = sample
const done = trials.neutral
const read = (row: unknown) => privatePage([row], 'fixture', 'rev', 0)
const project = (signal_trials: unknown) => read({ ...legacy, signal_trials })
const change = (key: keyof typeof trials, patch: object) =>
  project({ ...trials, [key]: { ...trials[key], ...patch } })

describe('private signal trials', () => {
  it('preserves optional measurements within command, room and duration bounds', () => {
    expect(read(legacy).rows[0]).not.toHaveProperty('signal_trials')
    for (const duration_ms of [1, 7000]) {
      expect(read({ ...sample, duration_ms }).rows[0]?.signal_trials).toEqual(trials)
    }
    for (const duration_ms of [0, 1.5, 7001, 12000]) {
      expect(() => read({ ...sample, duration_ms })).toThrow()
    }
    for (const [kind, origin] of [['recovered', 'recovered'], ['follow_up', 'follow_up'], ['conversation', 'ambient']]) {
      const row = { ...legacy, kind, evaluation: { ...legacy.evaluation, origin },
        ...(kind === 'conversation' ? { session: 1, admitted: null } : {}) }
      expect(() => read(row)).not.toThrow()
      expect(() => read({ ...row, signal_trials: trials })).toThrow()
    }
    for (const bad of [{ room_id: 'other' }, { expires_at: 90000 }, { expires_at: 0 }]) {
      expect(() => read({ ...sample, ...bad })).toThrow()
    }
  })

  it('rejects incomplete, positional and extended shapes, including each guess', () => {
    for (const bad of [null, false, undefined, {}, Object.values(trials), { ...trials, audio: 'raw' }]) {
      expect(() => project(bad)).toThrow()
    }
    for (const key of ['neutral', 'peak', 'hp100'] as const) {
      const partial: Partial<typeof trials> = { ...trials }
      delete partial[key]
      expect(() => project(partial)).toThrow()
      for (const field of ['text', 'guess', 'status'] as const) {
        const trial: Partial<typeof done> = { ...done }
        delete trial[field]
        expect(() => project({ ...trials, [key]: trial })).toThrow()
      }
      for (const bad of [null, [], Object.values(done), { ...done, profile: 'forbidden' }]) {
        expect(() => project({ ...trials, [key]: bad })).toThrow()
      }
      expect(() => project({ ...trials, [key]: done })).not.toThrow()
      for (const guess of [null, Object.values(done.guess), { ...done.guess, raw: 'forbidden' },
        { ...done.guess, intent: 'time' }, { ...done.guess, target: 'unknown' },
        { ...done.guess, percent: 101 }, { ...done.guess, named: 1 }, { named: true }]) {
        expect(() => change(key, { ...done, guess })).toThrow()
      }
    }
  })

  it('requires exactly one legible UTF-8 reading only when complete', () => {
    for (const text of ['x', 'ñ'.repeat(256), '🌙'.repeat(128)]) {
      expect(change('neutral', { text }).rows[0]?.signal_trials?.neutral.text).toBe(text)
    }
    for (const text of [null, 1, '', ' ', '\u00a0\u3000', '\ufeff', 'a\ufeffb', 'x\n', 'a\0b', 'a\u007f',
      'a\u0085', 'a\u009f', 'x\ud800', 'x\udc00', 'a'.repeat(513), 'ñ'.repeat(257)]) {
      expect(() => change('neutral', { text })).toThrow()
    }
    for (const status of [null, 1, 'ok', 'running', { done: null }, 'pending', 'unavailable']) {
      expect(() => change('neutral', { status })).toThrow()
    }
    for (const key of ['peak', 'hp100'] as const) {
      for (const patch of [{ status: 'done' }, { status: 'unknown' }, { text: 'texto' }, { guess: done.guess }]) {
        expect(() => change(key, patch)).toThrow()
      }
    }
  })

  it('discards malformed text without retaining it in legacy RegExp state', () => {
    for (const code of ['\0', '\n', '\u007f', '\u009f', '\ud800', '\udfff', '\ufeff']) {
      const text = 'Centinela sintética' + code + 'descartada'
      const before = Reflect.get(RegExp, 'input')
      let message: string | undefined
      try {
        change('neutral', { text })
      } catch (error) {
        if (error instanceof Error) message = error.message
      }
      const after = Reflect.get(RegExp, 'input')
      expect(message).toBe('Invalid private signal reading')
      expect(after === before).toBe(true)
    }
  })

  it('keeps the original Unicode filter for every code point, including unpaired surrogates', () => {
    // Only the reference sees this regex, one synthetic code point at a time.
    // Exercise each rejection separately and batch allowed points below both
    // byte and UTF-16 limits. A prefix keeps whitespace-only runs nonempty.
    const original = /[\p{Cc}\p{Cs}\uFEFF]/u
    let batch = 'x', denied = 0
    function flush() {
      expect(change('neutral', { text: batch }).rows[0]?.signal_trials?.neutral.text).toBe(batch)
      batch = 'x'
    }
    for (let code = 0; code <= 0x10ffff; code++) {
      const symbol = String.fromCodePoint(code)
      if (original.test(symbol)) {
        expect(() => change('neutral', { text: 'a' + symbol + 'b' })).toThrow('Invalid private signal reading')
        denied++
      } else {
        batch += symbol
        if (batch.length >= 120) flush()
      }
    }
    flush()
    expect(denied).toBe(2114)
  })

  it('shows a closed comparison on its own row without an output, storage or action', async () => {
    const page = privatePage([sample, { ...legacy, index: 1 }], 'fixture', 'rev', 0)
    const target = document.createElement('div')
    const load = vi.fn()
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    try {
      const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load, close() {} } })
      try {
        const cards = target.querySelectorAll('article')
        // One reading permits only the closed local reference selector.
        expect(cards[0]?.querySelectorAll('details.private-reference')).toHaveLength(1)
        expect(cards[0]?.querySelector('details:not(.private-reference), details[open], select, table')).toBeNull()
        const details = cards[1]?.querySelector<HTMLDetailsElement>('details.signal-trials')
        expect(details?.open).toBe(false)
        expect(details?.querySelector('summary')?.textContent).toContain('Comparar ajustes de señal')
        details?.querySelector('summary')?.click()
        expect(details?.open).toBe(true)
        expect(details?.querySelectorAll('dt')).toHaveLength(3)
        const values = [...details!.querySelectorAll('dd')].map(item => item.textContent)
        expect(values[0]).toContain(done.text)
        expect(values.slice(1)).toEqual(['Pendiente', 'Sin resultado'])
        for (const text of ['Turbo local', 'español', 'sin pistas', 'canal activo', 'mismas muestras',
          'Original', 'control', '75 %', '×4', '100 Hz', 'Pendiente', 'Sin resultado', done.text,
          'Ajustar brillo al 40 % · Hall', 'no ejecuta pedidos']) {
          expect(details?.textContent).toContain(text)
        }
        expect(details?.textContent).not.toContain('Casa ficticia')
        expect(target.querySelector('article button, article a, article form, audio, video')).toBeNull()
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

  it('keeps the three independent guesses separate from the live readings and simulated results', async () => {
    const page = project({
      neutral: { ...done, text: '<em>Texto sintético</em>' },
      peak: { status: 'done', text: 'Nexa, qué hora es',
        guess: { named: true, intent: 'time', target: null, percent: null } },
      hp100: { status: 'done', text: 'Apagá la luz del living',
        guess: { named: false, intent: 'light_off', target: 'living', percent: null } },
    })
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      expect(target.querySelectorAll('.reading')).toHaveLength(3)
      expect(target.querySelector('.reading p')?.textContent).toBe(legacy.text)
      const [control, peak, filtered] = target.querySelectorAll('details dd')
      expect(control?.querySelector('em')).toBeNull()
      expect(control?.querySelector('p')?.textContent).toBe('<em>Texto sintético</em>')
      expect(peak?.textContent).toContain('Consultar hora · «Nexa» al inicio')
      expect(filtered?.textContent).toContain('Apagar luz · Living · Sin «Nexa» al inicio')
      expect(target.querySelector('details .outcome')).toBeNull()
    } finally {
      await unmount(view)
    }
  })
})
