import type { PrivateRow } from './privateReview'

const slots = ['first', 'second', 'third', 'neutral', 'other_neutral', 'peak', 'hp100'] as const
export type WordSlot = typeof slots[number]

function reading(row: PrivateRow, slot: WordSlot) {
  if (slot === 'first') {
    const status = row.evaluation.primary_status
    return !status || status === 'ok' ? row.text : null
  }
  if (slot === 'second') return row.check === 'done' ? row.alternative : null
  if (slot === 'third') return row.evaluation.status === 'done' ? row.evaluation.text : null
  const trial = row.signal_trials?.[slot]
  return trial?.status === 'done' ? trial.text : null
}

// Only slot names survive while the disclosure is closed. Equal texts can
// be separate readings. The acoustic replay is independent of text status.
export function wordSlots(row: PrivateRow) {
  if (typeof Intl.Segmenter !== 'function') return []
  return slots.filter(slot => reading(row, slot)?.trim())
}

export function lacksSegmenter(row: PrivateRow) {
  return typeof Intl.Segmenter !== 'function' && slots.some(slot => reading(row, slot)?.trim())
}

// Expand the finite vocabulary, never stem or partially match the input.
// In «apagámelas» the indirect pronoun precedes the direct object.
function withPronouns(base: string) {
  return ['', 'me'].flatMap(person => ['', 'la', 'lo', 'las', 'los'].map(object => base + person + object))
}

const verbs = [
  ['Prender', ...withPronouns('prende'), ...withPronouns('prender'), 'prendes', 'prenda', 'prendas', 'prendan', 'prended'],
  ['Encender', ...withPronouns('encende'), ...withPronouns('enciende'), ...withPronouns('encender'),
    'encendes', 'enciendes', 'encienda', 'enciendas', 'enciendan', 'encended'],
  ['Apagar', ...withPronouns('apaga'), ...withPronouns('apagar'), 'apagas', 'apague', 'apagues', 'apaguen', 'apagad'],
] as const

const references = [
  ['Luz', 'luz', 'luces'], ['Sala', 'sala'], ['Escritorio', 'escritorio'],
  ['Living', 'living'], ['Cocina', 'cocina'], ['Hall', 'hall'],
] as const

const negations = [
  ['«no»', 'no'], ['«ni»', 'ni'], ['«nunca»', 'nunca'], ['«jamás»', 'jamas'], ['«tampoco»', 'tampoco'], ['«sin»', 'sin'],
] as const

// Emit only labels from the fixed vocabulary, never free text or token positions.
function matches<T extends string>(groups: readonly (readonly [T, ...string[]])[], words: Set<string>) {
  return groups.flatMap(([label, ...forms]) => forms.some(form => words.has(form)) ? [label] : [])
}

// A successful regex match can leave the entire transcript in RegExp.input.
// Treat period-separated speech as distinct words even without a space.
function parts(text: string, segmenter: Intl.Segmenter) {
  return segmenter.segment(text.toLowerCase().normalize('NFC').replaceAll('.', ' '))
}

export function wordMarkers(row: PrivateRow, slot: WordSlot) {
  const text = reading(row, slot)
  if (!text?.trim() || typeof Intl.Segmenter !== 'function') return null
  const segments = parts(text, new Intl.Segmenter('es-UY', { granularity: 'word' }))
  const words = new Set<string>()
  let names = 0, first = false
  for (const { segment, isWordLike } of segments) {
    if (!isWordLike) continue
    if (segment === 'nexa') {
      if (!words.size) first = true
      names++
    }
    // Only the other categories accept a missing acute accent. Keep ñ distinct.
    words.add(segment.normalize('NFD').replaceAll('\u0301', '').normalize('NFC'))
  }
  const found = matches(verbs, words)
  return {
    names,
    first,
    verbs: found,
    both: found.includes('Apagar') && found.length > 1,
    negations: matches(negations, words),
    references: matches(references, words),
  }
}

// Synthetic phrases only. Neither a transcript nor a predicted intent can
// supply the selection. Keep the reference separate from lexical markers.
export const spokenPhrases = Object.freeze({
  'light-off': 'Nexa, apagá la luz',
  'light-on': 'Nexa, prendé la luz',
  'desk-on': 'Nexa, prendé el escritorio',
  'desk-off': 'Nexa, apagá el escritorio',
  time: 'Nexa, ¿qué hora es?',
  'desk-state': 'Nexa, ¿cómo está la luz del escritorio?',
})

type Edits = { substitutions: number; missing: number; added: number }
type WordScore =
  | { errors: Edits & { rate: number }; reason?: never }
  | { errors: null; reason?: 'length' | 'wordless' }
const total = (e: Edits) => e.substitutions + e.missing + e.added

// Stream one reading, retaining two rows of numeric counts for at most
// seven reference words. Equal costs prefer substitution, then deletion.
function distance(reference: string[], text: string | null, segmenter: Intl.Segmenter): WordScore {
  // Missing, rejected and blank readings have no observed text. A reading
  // consisting only of punctuation was observed but has no words to score.
  if (!text?.trim()) return { errors: null }
  if (text.length > 4096) return { errors: null, reason: 'length' }
  let previous = Array.from({ length: reference.length + 1 }, (_, missing) =>
    ({ substitutions: 0, missing, added: 0 }))
  let count = 0
  for (const { segment, isWordLike } of parts(text, segmenter)) {
    if (!isWordLike) continue
    const next = [{ substitutions: 0, missing: 0, added: ++count }]
    for (let i = 0; i < reference.length; i++) {
      const diagonal = previous[i]!
      const omit = next[i]!
      const insert = previous[i + 1]!
      if (reference[i] === segment) next.push(diagonal)
      else if (total(diagonal) <= Math.min(total(omit), total(insert))) {
        next.push({ ...diagonal, substitutions: diagonal.substitutions + 1 })
      } else if (total(omit) <= total(insert)) {
        next.push({ ...omit, missing: omit.missing + 1 })
      } else next.push({ ...insert, added: insert.added + 1 })
    }
    previous = next
  }
  if (!count) return { errors: null, reason: 'wordless' }
  const edits = previous[reference.length]!
  return { errors: { ...edits, rate: total(edits) / reference.length } }
}

export function compareReference(row: PrivateRow, id: string) {
  if (typeof id !== 'string' || !Object.hasOwn(spokenPhrases, id) || typeof Intl.Segmenter !== 'function') return null
  const segmenter = new Intl.Segmenter('es-UY', { granularity: 'word' })
  const phrase = spokenPhrases[id as keyof typeof spokenPhrases]
  const reference = [...parts(phrase, segmenter)].filter(p => p.isWordLike).map(p => p.segment)
  if (!reference.length) return null
  const rows = slots.flatMap(slot => {
    if (slot !== 'first' && slot !== 'second' && slot !== 'third' && !row.signal_trials?.[slot]) return []
    return [{ slot, ...distance(reference, reading(row, slot), segmenter) }]
  })
  return { words: reference.length, rows }
}
