import type { PrivateRow } from './privateReview'
import { exclusiveCrossing } from './privateSignalPairs'

type Entry = { position: number; notes: string[] }
export type SignalRoute = 'requests' | 'ambient' | 'recovered' | 'follow_up' | 'liveQuiet' | 'otherQuiet'

const counts = () => ({ both: 0, alignedOnly: 0, shiftedOnly: 0, nearFull: 0 })
const phases = {
  both: 'en ambas cuadrículas',
  alignedOnly: 'solo en la cuadrícula de 0 ms',
  shiftedOnly: 'solo en la cuadrícula de 10 ms',
}

// Index the displayed order only. Keep no private identifiers or readings.
// Compare the two original signals, never a digital adjustment or another room.
export function signalGuide(rows: readonly PrivateRow[]) {
  const routes: Record<SignalRoute, Entry[]> = {
    requests: [], ambient: [], recovered: [], follow_up: [], liveQuiet: [], otherQuiet: [],
  }
  const comparison = {
    measured: 0, liveQuiet: counts(), otherQuiet: counts(),
    missing: 0, abstained: 0, atZero: 0, nonzero: 0,
  }
  rows.forEach(({ channels, signal_trials: trials, kind }, position) => {
    const notes: string[] = []
    const live = channels?.live_channel
    const other = live === undefined ? undefined : live === 0 ? 1 : 0
    const entry = { position, notes }
    const peer = kind === 'command' && channels ? trials?.other_neutral : undefined
    const pair = peer?.paired_windows
    if (pair) {
      comparison.measured++
      // Timing covers a shorter central interval. It never supplies a full-clip mark.
      const timing = peer.channel_timing
      if (!timing) comparison.missing++
      else if (!timing.contrast) comparison.abstained++
      else if (timing.contrast.ticks_10ms === 0) comparison.atZero++
      else comparison.nonzero++
    }
    const crossed = channels && exclusiveCrossing(trials?.neutral, trials?.other_neutral)
    for (const side of ['active', 'variant'] as const) {
      const active = side === 'active'
      const channel = active ? live : other
      if (!active && channel === undefined) continue
      const levels = (active ? trials?.neutral : trials?.other_neutral)?.levels
      const flags: string[] = []
      if (side === crossed) flags.push('solo este canal alcanza 0,40 en el ensayo OWW')
      const near = levels?.near_full || (channel !== undefined && channels?.clipped_samples[channel])
      if (near) flags.push('al menos 99 % de escala')
      if ((levels && levels.zero_run >= 1280) || (channel !== undefined && channels?.zero_frames[channel])) {
        flags.push('80 ms o más en cero digital')
      }
      if (levels?.repeat_frames) flags.push('bloques repetidos de 80 ms')
      if (pair) {
        const route = active ? 'liveQuiet' : 'otherQuiet'
        const key = active ? 'live_quiet_other_strong' : 'other_quiet_live_strong'
        const aligned = pair.aligned[key] > 0
        const shifted = pair.shifted[key] > 0
        // One clip per direction. The matching blocks need not overlap in time.
        if (aligned || shifted) {
          const phase = aligned && shifted ? 'both' : aligned ? 'alignedOnly' : 'shiftedOnly'
          comparison[route][phase]++
          routes[route].push(entry)
          flags.push('tenue con el otro canal fuerte ' + phases[phase])
        }
        if (near) comparison[route].nearFull++
      }
      // A supported gap can appear in the shifted partition alone.
      const gap = active ? 'live_gap' : 'other_gap'
      if (pair && (pair.aligned[gap] || pair.shifted[gap])) {
        flags.push('racha tenue con el otro canal fuerte durante 100 ms')
      } else if (levels?.windows?.gap_runs) flags.push('racha tenue entre bloques fuertes')
      if (flags.length) {
        const label = channel === undefined ? 'Canal activo' : 'Canal ' + channel + (active ? ' activo' : ' alternativo')
        notes.push(label + ' · ' + flags.join(' · '))
      }
    }
    const route = kind === 'conversation' ? 'ambient'
      : kind === 'recovered' || kind === 'follow_up' ? kind : 'requests'
    if (notes.length) routes[route].push(entry)
  })
  return { ...routes, comparison }
}
