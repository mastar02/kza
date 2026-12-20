import { record } from './session'

const fields = [
  'rows', 'completed', 'any_pending', 'any_failed', 'recheck_failed', 'comparison_failed',
  'recheck_pending', 'comparison_pending', 'trials_eligible', 'trials_pending', 'trials_failed',
  'trials_completed', 'completed_with_trials',
] as const

type Rows = Record<typeof fields[number], number>
const count = (n: unknown): n is number =>
  typeof n === 'number' && Number.isInteger(n) && n >= 0 && n < 0xffff_ffff

// A row can have both a failed and a still pending read. Never add those
// numbers to derive total coverage. Discard stale or inconsistent extensions.
function union(total: number, ...values: number[]) {
  return values.every(n => n <= total) && total <= values.reduce((sum, n) => sum + n, 0)
}

function rows(value: unknown): Rows | null {
  const source = record(value)
  if (!source || !fields.every(k => count(source[k]))) return null
  const r = source as Rows
  const gap = r.rows - r.completed
  if (r.trials_eligible > r.rows || r.completed_with_trials > Math.min(r.completed, r.trials_completed)
    || r.completed - r.completed_with_trials > r.rows - r.trials_eligible
    || r.recheck_pending + r.recheck_failed > gap || r.comparison_pending + r.comparison_failed > gap
    || !union(r.trials_eligible - r.trials_completed, r.trials_pending, r.trials_failed)
    || !union(gap, r.any_pending, r.any_failed)
    || !union(r.any_pending, r.recheck_pending, r.comparison_pending, r.trials_pending)
    || !union(r.any_failed, r.recheck_failed, r.comparison_failed, r.trials_failed)) return null
  return r
}

export function archiveWork(value: unknown) {
  const info = record(value)
  if (info?.enabled !== true || info.private_mode !== true || info.persistence_failed !== false) return null
  const work = record(info.archive_work)
  const held = rows(work?.retained), evicted = rows(work?.evicted), expired = rows(work?.expired)
  if (!held || !evicted || !expired || evicted.rows !== info.archive_evicted
    || !count(info.saved_requests) || !count(info.saved_segments)
    || info.saved_requests + info.saved_segments !== held.rows
    || info.comparison_failed !== held.comparison_failed || info.recheck_failed !== held.recheck_failed
    || !count(info.rechecked) || !count(info.recheck_changed) || info.recheck_changed > info.rechecked
    || !count(info.comparison_completed) || !count(info.comparison_changed)
    || info.comparison_changed > info.comparison_completed
    || info.rechecked + held.recheck_failed + held.recheck_pending !== held.rows
    || info.comparison_completed + held.comparison_failed + held.comparison_pending !== held.rows) return null
  const groups = [held, evicted, expired]
  const line = (title: string, field: keyof Rows) => ({ title, counts: groups.map(g => g[field]) })
  return [
    line('Tramos', 'rows'),
    line('Con toda la revisión completa', 'completed'),
    line('Con trabajo pendiente', 'any_pending'),
    line('Con algún fallo', 'any_failed'),
    line('Con ajustes de audio asignados', 'trials_eligible'),
    line('Con todos los ajustes evaluados', 'trials_completed'),
    line('Con ajustes pendientes', 'trials_pending'),
  ]
}
