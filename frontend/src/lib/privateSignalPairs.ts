import type { PrivateRow, SignalReading } from './privateReview'

const alternatives = ['other_neutral', 'peak', 'hp100'] as const
export const primaryReference = Math.fround(0.40)

export type SignalSection = 'signal' | 'text' | 'ambient'
type Side = 'active' | 'variant'
export type Difference = {
  position: number
  text: Side | 'different' | null
  crossing: Side | null
}

// Compare the same head in two measured views, before display rounding.
export function exclusiveCrossing(base?: SignalReading, other?: SignalReading): Side | null {
  if (!base?.replay || !other?.replay) return null
  const first = Math.fround(base.replay.primary_peak) >= primaryReference
  const second = Math.fround(other.replay.primary_peak) >= primaryReference
  return first === second ? null : first ? 'active' : 'variant'
}

function side() {
  return { texts: 0, exclusive: 0, measured: 0, rails: 0, zeros: 0 }
}

function observe(counts: ReturnType<typeof side>, reading: SignalReading) {
  if (reading.status === 'done') counts.texts++
  if (reading.levels) {
    counts.measured++
    if (reading.levels.rails > 0) counts.rails++
    if (reading.levels.zero_run >= 1280) counts.zeros++
  }
}

// Keep the original command and incomplete-clip population in both summaries.
// Skip other origins in place to preserve positions on mixed pages.
// Count each alternative on its own paired subset and each card once in the
// page totals. Keep only positions and categories, never IDs, scores or text.
export function signalPairs(rows: readonly PrivateRow[]) {
  const paired = new Set<number>()
  const different = new Set<number>()
  const comparisons = alternatives.map(key => {
    const active = side()
    const variant = side()
    const differences: Difference[] = []
    let available = 0, pairs = 0, bothTexts = 0, changed = 0
    rows.forEach((row, position) => {
      if (row.kind !== 'command' && row.kind !== 'incomplete') return
      const base = row.signal_trials?.neutral
      const other = row.signal_trials?.[key]
      if (!base || !other) return
      available++
      if (!base.replay || !other.replay) return
      paired.add(position)
      pairs++
      observe(active, base)
      observe(variant, other)
      let text: Difference['text'] = null
      if (base.status === 'done' && other.status === 'done') {
        bothTexts++
        if (base.text !== other.text) {
          changed++
          text = 'different'
        }
      } else if (base.status === 'done') text = 'active'
      else if (other.status === 'done') text = 'variant'

      const crossing = exclusiveCrossing(base, other)
      if (crossing === 'active') active.exclusive++
      if (crossing === 'variant') variant.exclusive++
      if (text || crossing) {
        differences.push({ position, text, crossing })
        different.add(position)
      }
    })
    return { key, available, pairs, active, variant, bothTexts, changed, differences }
  }).filter(comparison => comparison.available > 0)
  return { paired: paired.size, different: different.size, comparisons }
}

// Turbo can return a valid text even when the optional CPU replay has
// no budget left. Compare those texts separately from the acoustic sample.
// Disjoint by (row, variant), with per-page counts deduplicated by position.
export function textPairsWithoutReplay(rows: readonly PrivateRow[]) {
  const paired = new Set<number>()
  const different = new Set<number>()
  const comparisons = alternatives.map(key => {
    const positions: number[] = []
    let pairs = 0
    rows.forEach((row, position) => {
      if (row.kind !== 'command' && row.kind !== 'incomplete') return
      const base = row.signal_trials?.neutral
      const other = row.signal_trials?.[key]
      if (base?.status !== 'done' || other?.status !== 'done' || (base.replay && other.replay)) return
      paired.add(position)
      pairs++
      if (base.text !== other.text) {
        positions.push(position)
        different.add(position)
      }
    })
    return { key, pairs, positions }
  }).filter(c => c.pairs > 0)
  return { paired: paired.size, different: different.size, comparisons }
}
