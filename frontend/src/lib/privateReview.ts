import { record } from './session'

const labels = {
  conversation: 'Charla', command: 'Pedido', follow_up: 'Seguimiento', recovered: 'Pedido recuperado',
}

const intents = {
  unknown: 'Sin intención clara', blocked: 'Pedido bloqueado', clarify: 'Pedir aclaración',
  time: 'Consultar hora', temperature: 'Consultar temperatura', light_state: 'Consultar luz',
  climate_state: 'Consultar aire', light_on: 'Prender luz', light_off: 'Apagar luz',
  room_on: 'Encender sala', room_off: 'Apagar sala', yellow: 'Poner la luz amarilla',
  brightness: 'Ajustar brillo', light_setting: 'Ajustar luz', climate: 'Controlar aire',
  scene: 'Activar escena', compound: 'Pedido compuesto',
}
const targets = {
  escritorio: 'Escritorio', hall: 'Hall', living: 'Living', cocina: 'Cocina', other: 'Otra sala',
}

type Check = 'pending' | 'done' | 'unavailable'
export type Guess = {
  named: boolean; intent: keyof typeof intents; target: keyof typeof targets | null; percent: number | null
}
type Replay = { primary_peak: number; probe_peak: number; primary_ms: number; probe_ms: number }
type Evaluation = {
  replay?: Replay
  status: Check; text: string | null; changed: boolean; possible_miss: boolean
  first: Guess | null; second: Guess | null; third: Guess | null
}

export type PrivateRow = {
  index: number; at: number; kind: keyof typeof labels; session: number | null; voice: number | null
  text: string | null; alternative: string | null; changed: boolean; check: Check; evaluation: Evaluation
  admitted: boolean | null; continues: boolean; interrupted: boolean; duration: number
}

export type PrivatePage = {
  private: true; room: string; revision: string; rows: PrivateRow[]; older: number
}

const positive = (n: unknown): n is number => typeof n === 'number' && Number.isSafeInteger(n) && n > 0
const encoder = new TextEncoder()
const content = (s: unknown): s is string | null =>
  s === null || (typeof s === 'string' && s.trim().length > 0 && s.length <= 4096 && encoder.encode(s).length <= 4096)
const exact = (value: Record<string, unknown>, keys: string[]) =>
  Object.keys(value).length === keys.length && keys.every(k => Object.hasOwn(value, k))

function guess(value: unknown, text: string | null): Guess | null {
  if (text === null && value === null) return null
  const g = record(value)
  if (text === null || !g || !exact(g, ['named', 'intent', 'target', 'percent']) ||
      typeof g.named !== 'boolean' || typeof g.intent !== 'string' || !Object.hasOwn(intents, g.intent) ||
      (g.target !== null && (typeof g.target !== 'string' || !Object.hasOwn(targets, g.target))) ||
      (g.intent === 'brightness'
        ? typeof g.percent !== 'number' || !Number.isInteger(g.percent) || g.percent < 0 || g.percent > 100
        : g.percent !== null)) throw new Error('Invalid private interpretation')
  return { named: g.named, intent: g.intent as Guess['intent'], target: g.target as Guess['target'],
    percent: g.percent as number | null }
}

function replay(value: unknown, duration: number): Replay {
  const r = record(value)
  const score = (p: unknown): p is number => typeof p === 'number' && p >= 0 && p <= 1
  const frame = (n: unknown): n is number => positive(n) && n % 80 === 0 && n / 80 <= Math.ceil(duration / 80) + 10
  if (!r || !exact(r, ['primary_peak', 'probe_peak', 'primary_ms', 'probe_ms']) ||
      !score(r.primary_peak) || !score(r.probe_peak) || !frame(r.primary_ms) || !frame(r.probe_ms)) {
    throw new Error('Invalid private wake replay')
  }
  return { primary_peak: r.primary_peak, probe_peak: r.probe_peak, primary_ms: r.primary_ms, probe_ms: r.probe_ms }
}

function evaluation(value: unknown, original: string | null, alternative: string | null, ambient: boolean, duration: number): Evaluation {
  const e = record(value)
  const keys = ['status', 'text', 'changed', 'possible_miss', 'first', 'second', 'third']
  if (e && Object.hasOwn(e, 'replay') && e.status !== 'pending') keys.push('replay')
  if (!e || !exact(e, keys) ||
      !content(e.text) || (e.status !== 'done' && e.status !== 'pending' && e.status !== 'unavailable') ||
      (e.status === 'done') !== (e.text !== null) || typeof e.changed !== 'boolean' ||
      (e.changed && (!original || !e.text || original === e.text)) ||
      typeof e.possible_miss !== 'boolean') throw new Error('Invalid private comparison')
  const first = guess(e.first, original)
  const second = guess(e.second, alternative)
  const third = guess(e.third, e.text)
  if (e.possible_miss && (!ambient || !(first?.named || third?.named))) {
    throw new Error('Invalid wake indicator')
  }
  const diagnostic = keys.includes('replay') ? { replay: replay(e.replay, duration) } : {}
  return { status: e.status, text: e.text, changed: e.changed, possible_miss: e.possible_miss, first, second, third, ...diagnostic }
}

export function describeGuess(g: Guess): string {
  const action = g.percent === null ? intents[g.intent] : `Ajustar brillo al ${g.percent} %`
  const place = g.target === null ? '' : ' · ' + targets[g.target]
  return action + place + (g.named ? ' · «Nexa» al inicio' : ' · Sin «Nexa» al inicio')
}

const count = (n: unknown): n is number =>
  typeof n === 'number' && Number.isInteger(n) && n >= 0 && n <= 0xffff_ffff

function activeReview(value: unknown) {
  const info = record(value)
  if (info?.private_mode !== true || info.enabled !== true || info.persistence_failed !== false) return null
  return info
}

export function comparisonTotals(value: unknown) {
  const info = activeReview(value)
  if (!info) return null
  const { comparison_completed: completed, comparison_changed: changed, comparison_failed: failed,
    possible_wake_misses: possible } = info
  if (!count(completed) || !count(changed) || !count(failed) || !count(possible) || changed > completed) return null
  return { completed, changed, failed, possible }
}

function pair<T>(value: unknown, check: (n: unknown) => n is T): value is [T, T] {
  return Array.isArray(value) && value.length === 2 && check(value[0]) && check(value[1])
}

export function channelTotals(value: unknown) {
  const t = record(activeReview(value)?.channel_totals)
  if (!t || !exact(t, ['segments', 'frames', 'voice_frames', 'background_frames',
    'power_ratio_db', 'clipped_samples', 'zero_frames'])) return null
  const { segments, frames, voice_frames: voice, background_frames: background,
    power_ratio_db: ratios, clipped_samples: clipped, zero_frames: zeros } = t
  if (!count(segments) || segments === 0 || !count(frames) || segments > frames ||
      !count(voice) || !count(background) || voice + background > frames ||
      !pair(clipped, count) || !pair(zeros, count) || zeros.some(n => n > frames)) return null
  const ratio = (n: unknown): n is number | null =>
    n === null || (voice > 0 && background > 0 && typeof n === 'number' && Number.isFinite(n))
  if (!pair(ratios, ratio)) return null
  return { segments, frames, voice, background, ratios, clipped, zeros }
}

export function privatePage(items: readonly unknown[], room: string, revision: string, before: number): PrivatePage {
  if (!room || !revision || items.length > 24 || !Number.isSafeInteger(before) || before < 0) throw new Error('Invalid page')
  let cursor = before || Number.MAX_SAFE_INTEGER
  let older = 0
  const rows = items.map((item, i): PrivateRow => {
    const row = record(item)
    if (!row || row.room_id !== room || !positive(row.index) || row.index >= cursor ||
        !positive(row.at_ms) || !positive(row.duration_ms) || row.duration_ms > 12000 ||
        !positive(row.expires_at) || row.expires_at > Math.floor(row.at_ms / 1000) + 86400 ||
        typeof row.kind !== 'string' || !Object.hasOwn(labels, row.kind) ||
        (row.session !== null && (!positive(row.session) || row.session > row.index)) ||
        (row.voice !== null && (!positive(row.voice) || row.voice > 8)) ||
        typeof row.older !== 'boolean' || (row.older && i !== 23) ||
        !content(row.text) || !content(row.alternative) ||
        (row.check !== 'done' && row.check !== 'pending' && row.check !== 'unavailable') ||
        (row.check === 'done') !== (row.alternative !== null) ||
        typeof row.changed !== 'boolean' || (row.changed && (!row.text || !row.alternative)) ||
        typeof row.continues !== 'boolean' || typeof row.interrupted !== 'boolean' ||
        (row.admitted !== null && typeof row.admitted !== 'boolean') ||
        (row.kind === 'conversation'
          ? !row.session || !row.text || row.admitted !== null
          : row.session !== null || row.voice !== null || row.continues || row.interrupted)) {
      throw new Error('Invalid private transcript')
    }
    cursor = row.index
    if (row.older) older = cursor
    return {
      index: cursor, at: row.at_ms, duration: row.duration_ms, kind: row.kind as keyof typeof labels,
      session: row.session, voice: row.voice, text: row.text, alternative: row.alternative,
      check: row.check, changed: row.changed, admitted: row.admitted,
      evaluation: evaluation(row.evaluation, row.text, row.alternative, row.kind === 'conversation', row.duration_ms),
      continues: row.continues, interrupted: row.interrupted,
    }
  })
  rows.sort((a, b) => a.at - b.at || a.index - b.index)
  return { private: true, room, revision, rows, older }
}

export function voiceLabel(row: PrivateRow): string {
  if (row.kind !== 'conversation') return labels[row.kind]
  return row.voice === null ? 'Voz sin asignar' : 'Voz ' + row.voice
}
