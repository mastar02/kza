import type { PrivateRow } from './privateReview'
import { exclusiveCrossing } from './privateSignalPairs'

type Entry = { position: number; notes: string[] }
export type SignalRoute = 'requests' | 'ambient'

// Index the displayed order only. Keep no private identifiers or readings.
// Compare the two original signals, never a digital adjustment or another room.
export function signalGuide(rows: readonly PrivateRow[]) {
  const routes: Record<SignalRoute, Entry[]> = { requests: [], ambient: [] }
  rows.forEach(({ channels, signal_trials: trials, kind }, position) => {
    const notes: string[] = []
    const live = channels?.live_channel
    const other = live === undefined ? undefined : live === 0 ? 1 : 0
    const pair = trials?.other_neutral?.paired_windows
    const crossed = channels && exclusiveCrossing(trials?.neutral, trials?.other_neutral)
    for (const side of ['active', 'variant'] as const) {
      const active = side === 'active'
      const channel = active ? live : other
      if (!active && channel === undefined) continue
      const levels = (active ? trials?.neutral : trials?.other_neutral)?.levels
      const flags: string[] = []
      if (side === crossed) flags.push('solo este canal alcanza 0,40 en el ensayo OWW')
      if (levels?.near_full || (channel !== undefined && channels?.clipped_samples[channel])) {
        flags.push('al menos 99 % de escala')
      }
      if ((levels && levels.zero_run >= 1280) || (channel !== undefined && channels?.zero_frames[channel])) {
        flags.push('80 ms o más en cero digital')
      }
      if (levels?.repeat_frames) flags.push('bloques repetidos de 80 ms')
      // The two phases overlap. Even a single shifted center is evidence,
      // but it need not coincide with a gap in the aligned partition.
      const gap = active ? 'live_gap' : 'other_gap'
      if (pair && (pair.aligned[gap] || pair.shifted[gap])) {
        flags.push('racha tenue con el otro canal fuerte durante 100 ms')
      } else if (levels?.windows?.gap_runs) flags.push('racha tenue entre bloques fuertes')
      if (flags.length) {
        const label = channel === undefined ? 'Canal activo' : 'Canal ' + channel + (active ? ' activo' : ' alternativo')
        notes.push(label + ' · ' + flags.join(' · '))
      }
    }
    if (notes.length) routes[kind === 'conversation' ? 'ambient' : 'requests'].push({ position, notes })
  })
  return routes
}
