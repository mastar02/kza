import { mount, unmount } from 'svelte'
import { describe, expect, it } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'

const first = { named: false, intent: 'unknown', target: null, percent: null }
const result = {
  origin: 'ambient', status: 'unavailable', text: null, changed: false, possible_miss: false,
  first, second: null, third: null,
}
const row = {
  room_id: 'test-room', index: 1, session: 1, kind: 'conversation', voice: null, admitted: null,
  at_ms: 50000, duration_ms: 1900, expires_at: 4000, continues: false, interrupted: false,
  text: 'Tramo de prueba', alternative: null, check: 'unavailable', changed: false, older: false, evaluation: result,
}
const read = (changes: object, top: object = {}) =>
  privatePage([{ ...row, ...top, evaluation: { ...result, ...changes } }], 'test-room', 'rev', 0)

describe('temporary private reading failures', () => {
  it.each([
    ['empty', 'El motor no devolvió texto.'],
    ['quality', 'El resultado no pasó el filtro de calidad.'],
    ['timeout', 'Se agotó el tiempo de lectura.'],
    ['interrupted', 'Se interrumpió la lectura.'],
    ['busy', 'El motor no tuvo capacidad disponible.'],
    ['operation', 'El motor no pudo completar la operación.'],
    ['storage', 'No se pudo abrir o guardar el contenido cifrado.'],
  ])('shows %s only on the affected reading', async (cause, label) => {
    const target = document.createElement('div')
    const other = cause === 'empty' ? 'busy' : 'empty'
    const page = read({ second_failure: cause, third_failure: other })
    expect(page.rows[0]?.evaluation).toMatchObject({ second_failure: cause, third_failure: other })
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const readings = target.querySelectorAll('.reading')
      expect(readings[0]?.textContent).toContain(row.text)
      expect(readings[1]?.textContent).toContain(label)
      expect(readings[2]?.textContent).toContain(other === 'busy' ? 'capacidad' : 'no devolvió texto')
      expect(target.querySelector('article button, article a, article form, audio')).toBeNull()
    } finally {
      await unmount(view)
    }
    expect(target.textContent).toBe('')
  })

  it('keeps old rows and independent successful readings, without adding a reason', () => {
    expect(read({}).rows[0]?.evaluation).toEqual(result)
    const second = read({ second_failure: 'busy', status: 'done', text: 'Otra lectura', third: first })
    expect(second.rows[0]?.evaluation).not.toHaveProperty('third_failure')
    const third = read({ third_failure: 'quality', second: first }, { check: 'done', alternative: 'Otra lectura' })
    expect(third.rows[0]?.evaluation).not.toHaveProperty('second_failure')
  })

  it('keeps valid acoustic evidence when the text alone was unusable', () => {
    const replay = { primary_peak: 0.4, probe_peak: 0.9, primary_ms: 80, probe_ms: 240 }
    for (const reason of ['empty', 'quality', 'storage']) {
      const page = read({ second_failure: 'busy', third_failure: reason, replay })
      expect(page.rows[0]?.evaluation.replay).toEqual(replay)
    }
    for (const reason of ['busy', 'timeout', 'interrupted', 'operation']) {
      expect(() => read({ third_failure: reason, replay })).toThrow()
    }
  })

  it('rejects explicit null, inherited names, raw messages and reasons on pending or completed readings', () => {
    for (const key of ['second_failure', 'third_failure']) {
      for (const value of [null, undefined, 'constructor', '__proto__', 'missing', 'failed', 'RPC text',
        true, 0, ['empty'], { busy: null }, { reason: 'quality' }]) {
        expect(() => read({ [key]: value })).toThrow()
      }
    }
    expect(() => read({ third_failure: 'busy', error: 'raw' })).toThrow()
    expect(() => read({ third_failure: 'busy', status: 'pending' })).toThrow()
    expect(() => read({ second_failure: 'empty' }, { check: 'pending' })).toThrow()
    expect(() => read({ third_failure: 'quality', status: 'done', text: 'Prueba', third: first })).toThrow()
    expect(() => read({ second_failure: 'quality', second: first }, { check: 'done', alternative: 'Prueba' })).toThrow()
  })
})
