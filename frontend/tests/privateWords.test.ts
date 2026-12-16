import { describe, expect, it, vi } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import { lacksSegmenter, wordMarkers, wordSlots } from '../src/lib/privateWords'
import sample from './privateSignalTrials.json'
import incomplete from './privateIncomplete.json'

const row = privatePage([sample], 'fixture', 'test', 0).rows[0]!
const read = (text: string) => wordMarkers({ ...row, text }, 'first')
const empty = { names: 0, first: false, verbs: [], both: false, negations: [], references: [] }

describe('bounded word markers for one private reading', () => {
  it('does not leave the reading in legacy global RegExp state', () => {
    const text = 'Nexa, apagá la luz. CentinelaSintética.'
    const previous = Reflect.get(RegExp, 'input')
    try {
      Reflect.set(RegExp, 'input', 'synthetic-baseline')
      const result = read(text)
      const after = Reflect.get(RegExp, 'input')
      expect(after).toBe('synthetic-baseline')
      expect(result?.verbs).toEqual(['Apagar'])
    } finally {
      Reflect.set(RegExp, 'input', previous)
    }
  })

  it('leaves older clients with the ordinary private view', () => {
    const original = Intl
    const onlyTrial = { ...row, text: null }
    const { signal_trials: _, ...absent } = onlyTrial
    expect(lacksSegmenter(onlyTrial)).toBe(false)
    try {
      vi.stubGlobal('Intl', Object.defineProperty(Object.create(original), 'Segmenter', { value: undefined }))
      expect(wordSlots(row)).toEqual([])
      expect(wordMarkers(row, 'first')).toBeNull()
      expect(lacksSegmenter(onlyTrial)).toBe(true)
      expect(lacksSegmenter(absent)).toBe(false)
      expect(lacksSegmenter({ ...absent, text: '   ' })).toBe(false)
      expect(lacksSegmenter({ ...absent, text: '¿…?' })).toBe(true)
      expect(lacksSegmenter({ ...absent, text: 'Ignorado', evaluation: { ...absent.evaluation,
        primary_status: 'failed' } })).toBe(false)
    } finally {
      vi.unstubAllGlobals()
    }
    expect(Intl).toBe(original)
    expect(wordSlots(onlyTrial)).toEqual(['neutral'])
  })

  it('requires a whole literal name and distinguishes a later mention from the first word', () => {
    expect(read(' ¿NEXA, apaga\u0301 la luz?')).toEqual({
      ...empty, first: true, names: 1, verbs: ['Apagar'], references: ['Luz'],
    })
    expect(read('«Nexa», nexa... ¡Nexa!')).toEqual({ ...empty, first: true, names: 3 })
    expect(read('Dijo «Nexa, prendé el escritorio» y luego Nexa')).toEqual({
      ...empty, first: false, names: 2, verbs: ['Prender'], references: ['Escritorio'],
    })
    expect(read('Nexa.apagá la luz')).toEqual({
      ...empty, first: true, names: 1, verbs: ['Apagar'], references: ['Luz'],
    })
    expect(read('2 Nexa')).toEqual({ ...empty, names: 1 })
  })

  it.each([
    'Néxa Nexá Ne\u0301xa NEXA\u0301 Alexa neksa',
    'Conexa Nexa2 Nexa_oculta 3Nexa Nexaapagá',
    'aprendé aprendiz apagón encendido prendida apagada',
    'lucecita trasluz escritorio2 cocinando salida niñez noche',
    'apág alla lu z eñciende prend-ela',
    '… … …',
  ])('does not repair fragments, accents in the name or partial tokens (%#)', text => {
    expect(read(text)).toEqual(empty)
  })

  it.each([
    ['apagad', 'Apagar'], ['ENCENDED', 'Encender'], ['prended', 'Prender'],
    ['apagá', 'Apagar'], ['apagame', 'Apagar'], ['apagues', 'Apagar'], ['APÁGALA', 'Apagar'],
    ['prendeme', 'Prender'], ['prendé', 'Prender'], ['prendas', 'Prender'], ['prender', 'Prender'],
    ['encendé', 'Encender'], ['encendeme', 'Encender'], ['enciendas', 'Encender'], ['enciende', 'Encender'],
  ])('maps %s to its family without inferring a room', (form, label) => {
    expect(read(form)).toEqual({ ...empty, verbs: [label] })
  })

  it('recognizes entire plural imperatives without matching payment, prefixes or suffixes', () => {
    expect(read('Pagá, pagad, pagar, pagado, apagado, aprendED, encendedla, apagadlo, prendedor')).toEqual(empty)
    expect(read('Nexa, no encended ni apagad las luces.')).toEqual({
      ...empty, first: true, names: 1, verbs: ['Encender', 'Apagar'], both: true,
      negations: ['«no»', '«ni»'], references: ['Luz'],
    })
  })

  it.each([
    ['apagálas', 'Apagar'], ['apagámela', 'Apagar'], ['apagamelo', 'Apagar'],
    ['APAGÁMELAS', 'Apagar'], ['apagármelos', 'Apagar'], ['apagarlos', 'Apagar'],
    ['prendelas', 'Prender'], ['prendémelas', 'Prender'], ['prendemelos', 'Prender'],
    ['prenderlas', 'Prender'], ['prendérmelo', 'Prender'],
    ['encendelos', 'Encender'], ['encendémelos', 'Encender'], ['encenderlas', 'Encender'],
    ['enciéndemela', 'Encender'], ['encendérmelas', 'Encender'],
  ])('accepts the complete object form %s without inventing a light or destination', (form, label) => {
    expect(read('Nexa, ' + form)).toEqual({ ...empty, names: 1, first: true, verbs: [label] })
  })

  it('does not match embedded, split, reversed or repeated pronouns', () => {
    for (const form of ['aprendelas', 'preapagámela', 'apagámelasX', 'encendelos2', 'prendemelalas',
      'apagalamé', 'encendeme_me', 'apagámel os', 'prendémeLoMas', 'reencendelos']) {
      expect(read(form)).toEqual(empty)
    }
  })

  it('keeps negations and both directions without attaching scope or retaining free text', () => {
    const markers = read('SecretoSintético «Nexa, no prendas ni apagues la luz». Nunca jamás. Tampoco sin encender las luces.')
    expect(markers).toEqual({
      first: false, names: 1, both: true, verbs: ['Prender', 'Encender', 'Apagar'],
      negations: ['«no»', '«ni»', '«nunca»', '«jamás»', '«tampoco»', '«sin»'], references: ['Luz'],
    })
    expect(JSON.stringify(markers)).not.toMatch(/SecretoSintético|prendas|apagues/)
    expect(read('NO, no, no. Jamas.')).toEqual({ ...empty, negations: ['«no»', '«jamás»'] })
  })

  it('never treats synonyms as opposite directions or aliases as room names', () => {
    expect(read('Prendé, encendé, prendela, encender en la oficina')).toEqual({
      ...empty, verbs: ['Prender', 'Encender'],
    })
    expect(read('La sala, el living, la cocina, el hall, el escritorio y la luz')).toEqual({
      ...empty, references: ['Luz', 'Sala', 'Escritorio', 'Living', 'Cocina', 'Hall'],
    })
  })

  it('omits missing or pending readings even with a replay and ignores the simulated guess', () => {
    expect(wordSlots(row)).toEqual(['first', 'neutral'])
    expect(wordMarkers(row, 'first')).toEqual(empty)
    expect(wordMarkers(row, 'neutral')?.references).toEqual(['Luz', 'Hall'])
    expect(wordMarkers(row, 'peak')).toBeNull()
    expect(wordMarkers(row, 'other_neutral')).toBeNull()
    const missing = {
      ...sample.signal_trials.hp100, failure: 'quality',
      replay: { primary_peak: 0.40, probe_peak: 1, primary_ms: 80, probe_ms: 80 },
    }
    const checked = privatePage([{ ...sample, signal_trials: { ...sample.signal_trials, hp100: missing } }],
      'fixture', 'test', 0).rows[0]!
    expect(wordSlots(checked)).toEqual(['first', 'neutral'])
    expect(wordMarkers(checked, 'hp100')).toBeNull()
    const capped = privatePage([incomplete], 'fixture', 'test', 0).rows[0]!
    expect(wordSlots(capped)).toEqual(['second', 'third', 'neutral'])
    expect(wordMarkers(capped, 'first')).toBeNull()
    expect(read('  ')).toBeNull()
    expect(read('Nexa, apagá la luz')).toEqual({
      ...empty, names: 1, first: true, verbs: ['Apagar'], references: ['Luz'],
    })
  })
})
