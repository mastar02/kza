import type { PrivateRow } from './privateReview'

const slots = ['first', 'second', 'third', 'neutral', 'other_neutral', 'peak', 'hp100'] as const
type Slot = typeof slots[number]

function reading(row: PrivateRow, slot: Slot) {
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

// Expand the finite vocabulary, never stem or partially match the input.
// In «apagámelas» the indirect pronoun precedes the direct object.
function withPronouns(base: string) {
  return ['', 'me'].flatMap(person => ['', 'la', 'lo', 'las', 'los'].map(object => base + person + object))
}

const verbs = [
  ['Prender', ...withPronouns('prende'), ...withPronouns('prender'), 'prendes', 'prenda', 'prendas', 'prendan'],
  ['Encender', ...withPronouns('encende'), ...withPronouns('enciende'), ...withPronouns('encender'),
    'encendes', 'enciendes', 'encienda', 'enciendas', 'enciendan'],
  ['Apagar', ...withPronouns('apaga'), ...withPronouns('apagar'), 'apagas', 'apague', 'apagues', 'apaguen'],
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

export function wordMarkers(row: PrivateRow, slot: Slot) {
  const text = reading(row, slot)
  if (!text?.trim() || typeof Intl.Segmenter !== 'function') return null
  // A successful regex match can leave the entire transcript in RegExp.input.
  // Treat period-separated speech as distinct words even without a space.
  const parts = new Intl.Segmenter('es-UY', { granularity: 'word' })
    .segment(text.toLowerCase().normalize('NFC').replaceAll('.', ' '))
  const words = new Set<string>()
  let names = 0, first = false
  for (const { segment, isWordLike } of parts) {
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
