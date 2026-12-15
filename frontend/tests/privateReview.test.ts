import { mount, unmount } from 'svelte'
import { describe, expect, it, vi } from 'vitest'
import {
  channelTotals, comparisonTotals, describeGuess, describeOrigin, privatePage, simulatedOutcome, voiceLabel,
} from '../src/lib/privateReview'
import { Session } from '../src/lib/session'
import CommandReview from '../src/nexo/CommandReview.svelte'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import { clickButton, identity, json, transport } from './helpers'

const first = { named: false, intent: 'unknown', target: null, percent: null }
const second = { named: true, intent: 'light_on', target: 'hall', percent: null }
const third = { named: true, intent: 'brightness', target: 'escritorio', percent: 40 }
const evaluation = { status: 'pending', text: null, changed: false, possible_miss: false, first, second: null, third: null }
const item = {
  room_id: 'test-office', index: 4, session: 2, kind: 'conversation', voice: 1, admitted: null,
  at_ms: 50000, duration_ms: 1900, expires_at: 4000, continues: false, interrupted: false,
  text: 'Tramo de prueba', alternative: null, check: 'pending', changed: false, older: false, evaluation,
}
const compared = {
  ...item, alternative: 'Nexa, prendé la luz del hall', check: 'done', changed: true,
  evaluation: { status: 'done', text: 'Nexa, poné la luz del escritorio al 40 por ciento',
    changed: true, possible_miss: true, first, second, third },
}
const direct = {
  ...compared, kind: 'command', session: null, voice: null, admitted: false, text: 'Nexa, prendé el escritorio',
  evaluation: { ...compared.evaluation, origin: 'direct', possible_miss: false,
    first: { named: true, intent: 'room_on', target: 'escritorio', percent: null } },
}

describe('hypothetical private house', () => {
  const parse = (row: unknown) => privatePage([row], 'test-office', 'rev', 0).rows[0]!
  const consequence = (patch: object) => simulatedOutcome(parse({
    ...direct, evaluation: { ...direct.evaluation, first: { ...direct.evaluation.first, ...patch } },
  }), 'first')

  it('checks each origin against the kind and keeps older replies inert', () => {
    const kinds = ['command', 'conversation', 'recovered', 'follow_up']
    const valid = {
      direct: 'command', ambiguous: 'command', cut: 'command', secondary: 'command',
      ambient: 'conversation', recovered: 'recovered', follow_up: 'follow_up',
    }
    const old = { ...compared.evaluation, first: direct.evaluation.first, possible_miss: false }
    for (const kind of kinds) {
      const row = { ...direct, kind, admitted: null, session: kind === 'conversation' ? 2 : null, evaluation: old }
      const legacy = parse(row)
      expect(Object.hasOwn(legacy.evaluation, 'origin')).toBe(false)
      expect(describeOrigin(legacy)).toContain('Sin simulación')
      expect(simulatedOutcome(legacy, 'first')).toBeNull()
      const withOrigin = (origin: unknown) => parse({ ...row, evaluation: { ...old, origin } })
      for (const [origin, expected] of Object.entries(valid)) {
        if (kind !== expected) {
          expect(() => withOrigin(origin)).toThrow()
          continue
        }
        const checked = withOrigin(origin)
        expect(checked.evaluation.origin).toBe(origin)
        if (origin !== 'direct') {
          expect(describeOrigin(checked)).toContain('Sin simulación')
          for (const slot of ['first', 'second', 'third'] as const) expect(simulatedOutcome(checked, slot)).toBeNull()
        }
      }
      for (const bad of [null, undefined, true, 0, ['direct'], {}, 'Direct', 'other', ' direct', '__proto__', 'constructor']) {
        expect(() => withOrigin(bad)).toThrow()
      }
    }
    expect(() => parse({ ...direct, evaluation: { ...direct.evaluation, possible_miss: true } })).toThrow()
    expect(() => parse({ ...direct, evaluation: { ...direct.evaluation, source: 'direct' } })).toThrow()
  })

  it('uses each named reading independently without using historical admission', () => {
    for (const admitted of [null, false, true]) {
      const row = parse({ ...direct, admitted })
      expect(simulatedOutcome(row, 'first')).toBe('Se encendería el grupo de luces del escritorio y después se activaría Cosmos.')
      expect(simulatedOutcome(row, 'second')).toBe('Se encendería la luz del hall.')
      expect(simulatedOutcome(row, 'third')).toBe('Se ajustaría el grupo de luces del escritorio al 40 % de brillo. Cosmos seguiría igual.')
    }
    const missing = parse({ ...direct, alternative: null, check: 'pending', changed: false,
      evaluation: { ...direct.evaluation, second: null } })
    expect(simulatedOutcome(missing, 'second')).toBeNull()
    expect(consequence({ intent: 'room_off' })).toBe('Se detendría Cosmos y después se apagaría el grupo de luces del escritorio.')
    expect(consequence({ intent: 'light_off' })).toBe('Se apagaría el grupo de luces del escritorio. Cosmos seguiría igual.')
  })

  it('uses only the four fictional light targets and the one explicit room group', () => {
    for (const target of ['cocina', 'escritorio', 'living', 'hall']) {
      for (const intent of ['light_on', 'light_off', 'yellow']) {
        const result = consequence({ intent, target })
        expect(result).toContain(target)
        expect(result?.includes('Cosmos seguiría igual')).toBe(target === 'escritorio')
        if (intent === 'yellow') expect(result).toContain('amarillo RGB #FFFF00')
      }
      for (const percent of [0, 40, 100]) {
        const result = consequence({ intent: 'brightness', percent, target })
        expect(result).toContain(target)
        expect(result).toContain(percent + ' % de brillo')
      }
      if (target !== 'escritorio') {
        expect(consequence({ intent: 'room_on', target })).toBeNull()
        expect(consequence({ intent: 'room_off', target })).toBeNull()
      }
    }
    for (const intent of ['light_on', 'light_off', 'yellow', 'brightness', 'room_on', 'room_off']) {
      const percent = intent === 'brightness' ? 40 : null
      for (const target of [null, 'other']) expect(consequence({ intent, percent, target })).toBeNull()
      expect(consequence({ intent, percent, named: false })).toBeNull()
    }
    for (const intent of ['time', 'temperature', 'light_state', 'climate_state']) {
      expect(consequence({ intent, target: null })).toBe('Consulta sin cambios en los dispositivos.')
    }
    expect(consequence({ intent: 'clarify' })).toContain('sin cambiar los dispositivos')
    expect(consequence({ intent: 'blocked' })).toContain('Sin cambios')
    for (const intent of ['unknown', 'compound', 'scene', 'climate', 'light_setting']) {
      expect(consequence({ intent })).toBeNull()
    }
  })
})

describe('private review diagnostics', () => {
  it.each([false, true])('distinguishes boot-time isolation from consent (compact %s)', async compact => {
    const who = identity(['admin:manage'], 'operator')
    let enabled = true
    const session = new Session(transport((path, options) => {
      if (path === '/api/admin/auth/whoami') return who()
      expect(path).toBe('/api/admin/command-review')
      if (options.method === 'POST') {
        expect(JSON.parse(String(options.body))).toEqual({ enabled: false })
        enabled = false
      }
      return json({ enabled, voice_evaluation_only: true, private_mode: true, persistence_failed: false,
        retained: 0, saved_requests: 0, saved_segments: 0 })
    }))
    await session.start()
    const target = document.createElement('div')
    const mounted = mount(CommandReview, { target, props: { session, compact } })
    try {
      await vi.waitFor(() => expect(target.textContent).toContain('Ensayo de voz activo'))
      expect(target.textContent).not.toContain('seguirá atendiendo pedidos')
      clickButton(target, 'Pausar y borrar audios')
      await vi.waitFor(() => expect(target.textContent).toContain('Modo visitas'))
      expect(target.textContent).toContain('Ensayo de voz activo')
      expect(target.textContent).toContain('no ejecuta pedidos de voz')
    } finally {
      await unmount(mounted)
      session.dispose()
    }
  })

  it('warns about incomplete indications and lets operators pause after malformed counters', async () => {
    const who = identity(['admin:manage'], 'operator')
    const requests: string[] = []
    let enabled = true
    let changed = 0
    const session = new Session(transport((path, options) => {
      if (path === '/api/admin/auth/whoami') return who()
      expect(path).toBe('/api/admin/command-review')
      requests.push(options.method ?? 'GET')
      if (options.method === 'POST') {
        expect(JSON.parse(String(options.body))).toEqual({ enabled: false })
        enabled = false
      }
      return json({ enabled, private_mode: true, persistence_failed: false,
        retained: 0, saved_requests: 0, saved_segments: 0, archive_skipped: 1, comparison_completed: 2,
        comparison_failed: 0, comparison_changed: changed, possible_wake_misses: 1 })
    }))
    await session.start()
    const target = document.createElement('div')
    const mounted = mount(CommandReview, { target, props: { session } })
    try {
      await vi.waitFor(() => expect(target.textContent).toContain('Los indicios son incompletos'))
      expect(target.textContent).not.toContain('Ensayo de voz activo')
      expect(target.textContent).toContain('sobreestimar las activaciones perdidas')
      changed = 99
      clickButton(target, 'Actualizar revisión')
      await vi.waitFor(() => expect(target.querySelector('[role=alert]')?.textContent)
        .toContain('No se pudieron verificar los contadores'))
      expect(target.textContent).not.toContain('99')
      expect(target.textContent).not.toContain('Posibles activaciones perdidas')
      clickButton(target, 'Pausar y borrar audios')
      await vi.waitFor(() => expect(target.textContent).toContain('Revisión pausada. Se borraron los audios'))
      expect(target.textContent).toContain('Modo visitas')
      expect(requests).toEqual(['GET', 'GET', 'POST', 'GET'])
    } finally {
      await unmount(mounted)
      session.dispose()
    }
  })
})

describe('single-room private transcript', () => {
  it('keeps the original and alternative separate and leaves unknown speakers unnamed', () => {
    const page = privatePage([
      { ...item, kind: 'command', session: null, voice: null, admitted: false, changed: true, check: 'done',
        text: 'Una lectura', alternative: 'Otra lectura', evaluation: { ...evaluation, second: first } },
      { ...item, index: 3, voice: null, at_ms: 48000 },
      { ...item, index: 2, at_ms: 47000 },
      { ...item, index: 1, session: 1, at_ms: 1000 },
    ], 'test-office', 'rev', 0)
    expect(page.rows.map(voiceLabel)).toEqual(['Voz 1', 'Voz 1', 'Voz sin asignar', 'Pedido'])
    expect(page.rows.map(row => row.session)).toEqual([1, 2, 2, null])
    expect(page.rows[3]).toMatchObject({ admitted: false, changed: true, text: 'Una lectura', alternative: 'Otra lectura' })
  })
  it('keeps a bounded chronological page with a strictly decreasing cursor', () => {
    const samples = Array.from({ length: 24 }, (_, i) => ({
      ...item, index: 48 - i, at_ms: item.at_ms - i, older: i === 23,
    }))
    const page = privatePage(samples, 'test-office', 'rev', 49)
    expect(page.older).toEqual(25)
    expect(page.rows.map(row => row.index)).toEqual(samples.map(row => row.index).reverse())
    const older = samples.map(row => ({ ...row, index: row.index - 24, session: 1, older: false }))
    expect(privatePage(older, 'test-office', 'rev', page.older).older).toBe(0)
    expect(() => privatePage(samples, 'test-office', 'rev', 48)).toThrow()
    expect(() => privatePage([...samples, item], 'test-office', 'rev', 49)).toThrow()
    expect(() => privatePage(samples, 'test-office', 'rev', Number.MAX_SAFE_INTEGER + 1)).toThrow()
  })
  it('rejects impossible indexes, wrong rooms, mismatched status and unknown fields used as a speaker', () => {
    for (const patch of [
      { room_id: 'other' }, { session: 5 }, { voice: 9 }, { voice: 'Ana' }, { admitted: true }, { kind: 'command' },
      { expires_at: 96000 }, { changed: true }, { text: ' ' }, { alternative: 'other' }, { check: 'done' },
      { kind: '__proto__' }, { duration_ms: 12001 }, { older: true },
    ]) expect(() => privatePage([{ ...item, ...patch }], 'test-office', 'rev', 0)).toThrow()
    expect(() => privatePage([item, item], 'test-office', 'rev', 0)).toThrow()
    expect(() => privatePage([item], 'test-office', 'rev', 4)).toThrow()
    const page = privatePage([{ ...item, profile_id: 'forbidden', raw_audio: 'forbidden' }], 'test-office', 'rev', 0)
    expect(JSON.stringify(page)).not.toContain('forbidden')
  })
})

describe('private comparison', () => {
  const read = (row: unknown) => privatePage([row], 'test-office', 'rev', 0)
  const compare = (e: unknown) => read({ ...compared, evaluation: e })

  const rehearsal = (primary_status: unknown) => ({
    ...direct, text: null, changed: false,
    evaluation: { ...direct.evaluation, first: null, changed: false, primary_status },
  })

  it('rejects malformed or contradictory primary statuses while leaving older rows alone', () => {
    expect(read(direct).rows[0]?.evaluation).not.toHaveProperty('primary_status')
    for (const value of ['ok', 'bad', 'constructor', '__proto__', 0, undefined, null, {}, ['failed']]) {
      expect(() => read(rehearsal(value))).toThrow()
    }
    for (const admitted of [null, true]) expect(() => read({ ...rehearsal('failed'), admitted })).toThrow()
    expect(() => read({ ...direct, evaluation: { ...direct.evaluation, primary_status: 'empty' } })).toThrow()
    expect(() => read({ ...item, evaluation: { ...evaluation, primary_status: 'ok' } })).toThrow()
    expect(() => read({ ...direct, evaluation: { ...direct.evaluation, primary_status: 'ok', error: 'raw' } })).toThrow()
  })

  it.each([
    ['pending', 'Lectura inicial pendiente.'],
    ['empty', 'La lectura inicial terminó sin texto.'],
    ['failed', 'Falló la lectura inicial.'],
    ['timeout', 'Se agotó el tiempo de la lectura inicial.'],
    ['cancelled', 'Se canceló la lectura inicial.'],
    ['skipped', 'Se omitió la lectura inicial por falta de capacidad.'],
    ['ok', direct.text],
  ])('renders the private rehearsal status %s without disturbing the other readings', async (status, label) => {
    const row = status === 'ok' ? { ...direct, evaluation: { ...direct.evaluation, primary_status: status } } : rehearsal(status)
    const page = read(row)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      expect(target.querySelector('article header')?.textContent).toContain('Ensayo')
      expect(target.querySelector('.reading')?.textContent).toContain(label)
      expect(target.textContent).toContain(direct.alternative)
      expect(target.textContent).toContain(direct.evaluation.text)
      expect(target.querySelector('article button, article a, article form, audio')).toBeNull()
    } finally {
      await unmount(view)
    }
  })

  it('renders three isolated hypothetical outcomes without actions, requests or storage', async () => {
    const page = read({ ...direct, alternative: 'Nexa, poné la luz amarilla en la cocina',
      evaluation: { ...direct.evaluation, second: { ...second, intent: 'yellow', target: 'cocina' } } })
    const target = document.createElement('div')
    const load = vi.fn()
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    try {
      const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load, close() {} } })
      try {
        const readings = Array.from(target.querySelectorAll('.reading'), el => el.querySelector('.outcome')?.textContent)
        expect(readings).toHaveLength(3)
        expect(readings[0]).toContain('grupo de luces del escritorio y después se activaría Cosmos')
        expect(readings[1]).toContain('la luz de la cocina en amarillo RGB #FFFF00')
        expect(readings[2]).toContain('40 % de brillo. Cosmos seguiría igual')
        for (const wording of ['Captura directa', 'Descartado', 'Casa ficticia', 'no predice la admisión',
          'no verifica permisos', 'no ejecuta pedidos ni confirma cambios reales']) {
          expect(target.textContent).toContain(wording)
        }
        expect(target.querySelector('article button, article a, article form, audio, video')).toBeNull()
      } finally {
        await unmount(view)
      }
      expect(target.textContent).toBe('')
      expect(load).not.toHaveBeenCalled()
      expect(request).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
    } finally {
      request.mockRestore()
      storage.mockRestore()
    }
  })

  it('keeps legacy rows, ambiguous captures, recovered attempts and possible misses inert even with high peaks', async () => {
    const replay = { primary_peak: 1, probe_peak: 1, primary_ms: 80, probe_ms: 160 }
    const page = privatePage([
      { ...compared, index: 7, evaluation: { ...compared.evaluation, origin: 'ambient', replay } },
      { ...direct, index: 6, evaluation: { ...direct.evaluation, origin: 'ambiguous', replay } },
      { ...direct, index: 5, evaluation: { ...direct.evaluation, origin: 'secondary', replay } },
      { ...direct, index: 4, evaluation: { ...direct.evaluation, origin: 'cut', replay } },
      { ...direct, index: 3, kind: 'follow_up', evaluation: { ...direct.evaluation, origin: 'follow_up', replay } },
      { ...direct, index: 2, kind: 'recovered', evaluation: { ...direct.evaluation, origin: 'recovered', replay } },
      { ...direct, index: 1, evaluation: { ...compared.evaluation, first: direct.evaluation.first, possible_miss: false, replay } },
    ], 'test-office', 'rev', 0)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      expect(target.querySelector('.outcome')).toBeNull()
      for (const wording of ['Posible activación perdida', 'Captura ambigua', 'Captura secundaria', 'Inicio recortado',
        'Seguimiento', 'Pedido recuperado', 'Origen sin informar']) expect(target.textContent).toContain(wording)
      expect(target.querySelectorAll('article')).toHaveLength(7)
      for (const header of target.querySelectorAll('article header')) expect(header.textContent).toContain('Sin simulación')
    } finally {
      await unmount(view)
    }
  })

  it.each([
    { primary: 0.40, probe: 0.90, first: 'Alcanza', second: 'Alcanza' },
    { primary: 0.39999, probe: 0.89999, first: 'No alcanza', second: 'No alcanza' },
    { primary: 0, probe: 1, first: 'No alcanza', second: 'Alcanza' },
    { primary: 1, probe: 0, first: 'Alcanza', second: 'No alcanza' },
  ])('compares unrounded laboratory peaks $primary and $probe separately', async sample => {
    const replay = { primary_peak: sample.primary, probe_peak: sample.probe, primary_ms: 80, probe_ms: 160 }
    const page = compare({ ...compared.evaluation, origin: 'ambient', replay })
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const [oww, p12] = target.querySelectorAll('details .detector')
      expect(oww?.textContent).toContain('OWW')
      expect(oww?.textContent).toContain(sample.first + ' la referencia de 0,40')
      expect(p12?.textContent).toContain('P12')
      expect(p12?.textContent).toContain(sample.second + ' la referencia de 0,90')
      if (sample.primary === 0.39999) expect(oww?.textContent).toContain('Menos de 0,400')
      if (sample.probe === 0.89999) expect(p12?.textContent).toContain('Menos de 0,900')
      expect(target.textContent).toContain('referencias fijas de laboratorio')
      expect(target.textContent).toContain('no demuestra que Nexa se activó en vivo')
      expect(target.querySelector('.outcome')).toBeNull()
    } finally {
      await unmount(view)
    }
  })

  it('accepts only the public vocabulary and shows all room targets and brightness bounds', () => {
    for (const intent of [
      'unknown', 'blocked', 'clarify', 'time', 'temperature', 'light_state', 'climate_state',
      'light_on', 'light_off', 'room_on', 'room_off', 'yellow', 'light_setting', 'climate', 'scene', 'compound',
    ]) {
      const page = compare({ ...compared.evaluation, second: { ...second, intent } })
      expect(page.rows[0]?.evaluation.second?.intent).toBe(intent)
    }
    for (const target of [null, 'escritorio', 'living', 'cocina', 'hall', 'other']) {
      for (const percent of [0, 40, 100]) {
        const page = compare({ ...compared.evaluation, third: { ...third, target, percent } })
        const result = page.rows[0]?.evaluation.third
        expect(result?.target).toBe(target)
        expect(result && describeGuess(result)).toContain(percent + ' %')
      }
    }
    const pending = { ...evaluation, first: { ...first, named: true }, possible_miss: true }
    expect(read({ ...item, text: 'Nexa, una prueba', evaluation: pending }).rows[0]?.evaluation.possible_miss).toBe(true)
    expect(read({ ...item, evaluation: { ...evaluation, status: 'unavailable' } }).rows[0]?.evaluation.text).toBeNull()
  })

  it('keeps optional replay scores inside reviewed clips and rejects inconsistent frame positions', () => {
    const replay = { primary_peak: 0.4, probe_peak: 0.9, primary_ms: 80, probe_ms: 2720 }
    const reading = { ...compared.evaluation, replay }
    expect(compare(reading).rows[0]?.evaluation.replay).toEqual(replay)
    for (const extra of [{ primary_peak: NaN }, { probe_peak: 1.01 }, { primary_ms: 0 },
      { probe_ms: 2800 }, { probe_ms: 81 }, { audio: 'x' }]) {
      expect(() => compare({ ...reading, replay: { ...replay, ...extra } })).toThrow()
    }
    expect(() => read({ ...item, evaluation: { ...evaluation, replay } })).toThrow()
    expect(() => compare({ ...reading, replay: null })).toThrow()
  })

  it('rejects mismatched reads, implicit nulls, unknown keys and invalid percentages', () => {
    const done = compared.evaluation
    for (const bad of [undefined, null, 'done', { ...done, audio: 'forbidden' }, ...Object.keys(done).map(key =>
      Object.fromEntries(Object.entries(done).filter(([name]) => name !== key)))]) {
      expect(() => compare(bad)).toThrow()
    }
    for (const patch of [
      { first: null }, { second: null }, { third: null }, { status: 'wrong' }, { status: 'pending' }, { status: 'unavailable' },
      { changed: 1 }, { text: item.text }, { text: null }, { text: ' ' }, { text: 'á'.repeat(2049) },
      { possible_miss: 1 }, { third: { ...third, named: false } }, { first: { named: false, intent: 'unknown' } },
    ]) expect(() => compare({ ...done, ...patch })).toThrow()
    for (const patch of [
      { named: 1 }, { intent: '__proto__' }, { intent: 'toggle' }, { target: 'light.fixture' }, { target: 'constructor' },
      { intent: 'room_on' }, { percent: null }, { percent: -1 }, { percent: 101 }, { percent: 4.5 },
      { percent: NaN }, { profile_id: 'forbidden' }, { text: 'forbidden' }, { target: undefined },
    ]) expect(() => compare({ ...done, third: { ...third, ...patch } })).toThrow()
    expect(() => read({ ...item, evaluation: { ...evaluation, second } })).toThrow()
    const command = { ...compared, kind: 'command', session: null, voice: null, admitted: false }
    expect(() => read(command)).toThrow()
    const noOriginal = { ...command, text: null, changed: false, evaluation: { ...done, possible_miss: false, first: null } }
    expect(() => read(noOriginal)).toThrow()
    expect(read({ ...noOriginal, evaluation: { ...noOriginal.evaluation, changed: false } }).rows[0]?.text).toBeNull()
  })

  it('renders inert comparisons, distinguishes possible misses and clears the text on unmount', async () => {
    const replay = { primary_peak: 0, probe_peak: 0.912, primary_ms: 80, probe_ms: 560 }
    const page = read({ ...compared, text: '<b>Prueba</b>', evaluation: { ...compared.evaluation, replay } })
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      for (const label of ['Posible activación perdida', '<b>Prueba</b>', 'Segunda lectura', compared.alternative,
        'Tercera lectura', 'Whisper large-v3 en CPU', compared.evaluation.text, 'Prender luz · Hall',
        'Ajustar brillo al 40 % · Escritorio', 'no verifica permisos', 'no ejecuta pedidos']) {
        expect(target.textContent).toContain(label)
      }
      expect(target.querySelector('b, article button, article a, audio, video')).toBeNull()
      expect(target.textContent).toContain('Sin pico')
      expect(target.textContent).not.toContain('a los 80 ms')
      expect(target.textContent).toContain('0,912 a los 560 ms')
    } finally {
      await unmount(view)
    }
    expect(target.textContent).toBe('')
  })

  it('shows only consistent aggregate counts in an active private window', () => {
    const info = { private_mode: true, enabled: true, persistence_failed: false,
      comparison_completed: 7, comparison_changed: 3, comparison_failed: 2, possible_wake_misses: 1 }
    expect(comparisonTotals({ ...info, text: 'forbidden' })).toEqual({ completed: 7, changed: 3, failed: 2, possible: 1 })
    for (const patch of [
      { private_mode: false }, { enabled: false }, { persistence_failed: true }, { comparison_completed: 2 },
      { comparison_failed: -1 }, { comparison_changed: 0.5 }, { possible_wake_misses: 2 ** 32 },
      { comparison_completed: '8' }, { comparison_changed: undefined },
    ]) expect(comparisonTotals({ ...info, ...patch })).toBeNull()
  })

  it('only shows an optional aggregate pair in an active private window', () => {
    const info = { private_mode: true, enabled: true, persistence_failed: false }
    const t = { segments: 2, frames: 24, voice_frames: 8, background_frames: 12,
      power_ratio_db: [-0.25, 13.8], clipped_samples: [4, 0], zero_frames: [0, 1] }
    const totals = (changes: object) => channelTotals({ ...info, channel_totals: { ...t, ...changes } })
    expect(totals({})).toEqual({ segments: 2, frames: 24, voice: 8, background: 12,
      ratios: [-0.25, 13.8], clipped: [4, 0], zeros: [0, 1] })
    expect(totals({ power_ratio_db: [null, 0] })?.ratios).toEqual([null, 0])
    expect(totals({ voice_frames: 0, power_ratio_db: [null, null] })?.ratios).toEqual([null, null])
    expect(channelTotals(info)).toBeNull()
    for (const patch of [{ private_mode: false }, { enabled: false }, { persistence_failed: true }]) {
      expect(channelTotals({ ...info, ...patch, channel_totals: t })).toBeNull()
    }
    for (const patch of [
      { segments: 0 }, { frames: 1 }, { background_frames: 0 }, { voice_frames: 13 },
      { clipped_samples: [0] }, { clipped_samples: [-1, 1] }, { zero_frames: [2, 25] },
      { zero_frames: [0, 1, 2] }, { power_ratio_db: [null] }, { power_ratio_db: [0, Infinity] },
      { power_ratio_db: ['0', 1] }, { voice_energy: [1, 2] }, { room_id: 'private' },
    ]) expect(totals(patch)).toBeNull()
  })
})
