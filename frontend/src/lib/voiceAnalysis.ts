import { fingerprint } from './media'
import { record } from './session'

type Fragment = { id: string; at: number; pattern: number | null; repeats: boolean }
type Conversation = { index: number; fragments: Fragment[]; patterns: number; repeated: number }
export type VoiceAnalysis = {
  room: string; groups: Conversation[]; total: number; patterns: number; repeated: number; unmarked: number
}

/** Ordinals last for one receipt. Pattern numbers restart in each conversation. */
export function analysisFrom(items: readonly unknown[], room: string): VoiceAnalysis {
  if (!room || items.length > 50) throw new Error('Invalid room or page size')
  const seen = new Set<string>()
  const groups = new Map<number, Fragment[]>()
  const result: VoiceAnalysis = { room, groups: [], total: items.length, patterns: 0, repeated: 0, unmarked: 0 }
  const ordinal = (n: unknown): n is number =>
    typeof n === 'number' && Number.isSafeInteger(n) && n >= 1 && n <= items.length

  for (const item of items) {
    const row = record(item)
    const id = row?.id
    const at = row?.captured_at_unix_ms
    const group = row?.conversation_index
    const pattern = row?.pattern_index
    if (row?.room_id !== room || typeof id !== 'string' || !fingerprint.test(id) || seen.has(id) ||
        typeof at !== 'number' || !Number.isSafeInteger(at) || at < 1 || at > 8_640_000_000_000_000 ||
        !ordinal(group) || !(pattern === null || ordinal(pattern))) throw new Error('Invalid analysis row')
    seen.add(id)
    const block = groups.get(group) ?? []
    block.push({ id, at, pattern, repeats: false })
    groups.set(group, block)
    if (pattern === null) result.unmarked++
  }
  for (const [index, fragments] of groups) {
    const counts = new Map<number, number>()
    for (const { pattern } of fragments) {
      if (pattern !== null) counts.set(pattern, (counts.get(pattern) ?? 0) + 1)
    }
    const repeated = [...counts.values()].filter(n => n > 1).length
    for (const fragment of fragments) {
      fragment.repeats = fragment.pattern !== null && (counts.get(fragment.pattern) ?? 0) > 1
    }
    fragments.sort((a, b) => a.at - b.at)
    result.groups.push({ index, fragments, patterns: counts.size, repeated })
    result.patterns += counts.size
    result.repeated += repeated
  }
  return result
}

// These are text-only review prompts. Never feed them into recognition or home controls.
export function qualitySignals(text: string): string[] {
  const words = text.normalize('NFD').toLowerCase().replace(/\p{M}/gu, '').match(/[\p{L}\p{N}]+/gu) ?? []
  if (!words.length) return ['Sin palabras']
  const flags: string[] = []
  if (words.length <= 2) flags.push('Fragmento muy breve')
  if (/\b(?:subtitulos? (?:realizados?|por|en espanol)|gracias por (?:ver|mirar|acompanarnos)|suscribete|dale (?:a )?like|amara org|hasta el proximo video|darle like|gracias por tu visita)\b/u.test(words.join(' '))) {
    flags.push('Posible frase de un medio')
  }
  if (repeatsThreeTimes(words)) flags.push('Repetición interna')
  if (/(?:…|\.{3}|,|–|-)\s*$/u.test(text) ||
      /^(?:el|la|lo|los|las|una|unos|un|del|al|en|pero|de|y|que|por|para|porque|cuando|con|como|o)$/u.test(words.at(-1)!)) {
    flags.push('Posible final incompleto')
  } else if (words.length >= 5 && !/[.!?…,"”]\s*$/u.test(text)) flags.push('Sin puntuación de cierre')
  if (new TextEncoder().encode(text).length >= 4093) flags.push('Cerca del límite de la vista previa')
  return flags
}

function repeatsThreeTimes(words: readonly string[]): boolean {
  for (let size = 1; size <= 8 && size * 3 <= words.length; size++) {
    let same = 0
    for (let i = size; i < words.length; i++) {
      same = words[i] === words[i - size] ? same + 1 : 0
      if (same >= 2 * size) return true
    }
  }
  return false
}
