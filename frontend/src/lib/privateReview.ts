import { record } from './session'
import { wordMarkers, type WordSlot } from './privateWords'

const labels = {
  incomplete: 'Audio incompleto',
  conversation: 'Charla', command: 'Pedido', follow_up: 'Seguimiento', recovered: 'Pedido recuperado',
}

const origins = {
  incomplete: { kind: 'incomplete', label: 'Límite de duración' },
  direct: { kind: 'command', label: 'Captura directa' },
  ambiguous: { kind: 'command', label: 'Captura ambigua · Sala incierta' },
  cut: { kind: 'command', label: 'Inicio recortado' },
  secondary: { kind: 'command', label: 'Captura secundaria' },
  ambient: { kind: 'conversation', label: 'Audio ambiental' },
  recovered: { kind: 'recovered', label: 'Captura recuperada' },
  follow_up: { kind: 'follow_up', label: 'Seguimiento' },
} as const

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

const primaryReadings = {
  pending: 'Lectura inicial pendiente.',
  ok: 'Lectura inicial disponible.',
  empty: 'La lectura inicial terminó sin texto.',
  failed: 'Falló la lectura inicial.',
  timeout: 'Se agotó el tiempo de la lectura inicial.',
  cancelled: 'Se canceló la lectura inicial.',
  skipped: 'Se omitió la lectura inicial por falta de capacidad.',
}

const failures = {
  empty: 'El motor no devolvió texto.',
  quality: 'El resultado no pasó el filtro de calidad.',
  timeout: 'Se agotó el tiempo de lectura.',
  interrupted: 'Se interrumpió la lectura.',
  busy: 'El motor no tuvo capacidad disponible.',
  operation: 'El motor no pudo completar la operación.',
  storage: 'No se pudo abrir o guardar el contenido cifrado.',
}

type Check = 'pending' | 'done' | 'unavailable'
type Origin = keyof typeof origins
export type Guess = {
  named: boolean; intent: keyof typeof intents; target: keyof typeof targets | null; percent: number | null
}
export type Replay = { primary_peak: number; probe_peak: number; primary_ms: number; probe_ms: number }
const rateKeys = ['peak_11', 'frame_11', 'peak_12', 'frame_12'] as const
type RateReplay = Record<typeof rateKeys[number], number>
type LiteralProbe = { label: 0; band: 0 } | { label: 1 | 2 | 3 | 4; band: 1 | 2 | 3 }
const levelKeys = ['samples', 'peak_abs', 'rms_floor', 'bias_abs', 'zeros', 'zero_run', 'repeat_frames',
  'near_full', 'rails', 'x2_limit', 'x4_limit'] as const
const windowKeys = ['blocks', 'quiet', 'strong', 'near_full', 'gap_runs', 'gap_blocks', 'max_gap'] as const
const pairedFields = ['both_quiet', 'live_quiet_other_strong', 'other_quiet_live_strong', 'live_gap', 'other_gap'] as const
const phaseKeys = ['blocks', ...pairedFields] as const
const trialVoiceKeys = ['frames', 'voiced', 'strong', 'longest'] as const
const boundKeys = ['first', 'last', 'first_strong', 'last_strong'] as const
const bandFields = new Set(['signal_bands', 'bands'])
const literalFields = new Set(['literal_probe', 'label', 'band'])
const capFields = new Set(['cap_levels', 'ch0_dbfs', 'ch1_dbfs'])
const privateTrialFields = new Set(['signal_trials', 'turn_signals', 'trial_voice', ...trialVoiceKeys,
  'voice_bounds', 'bounds', ...boundKeys, ...bandFields, ...literalFields, ...capFields])
type TrialVoice = Record<typeof trialVoiceKeys[number], number> & {
  bounds?: Record<typeof boundKeys[number], number>
}
type PairPhase = Record<typeof phaseKeys[number], number>
type PairWindows = { aligned: PairPhase; shifted: PairPhase }
const voteKeys = ['strong_at_zero', 'confident_halves'] as const
const contrastKeys = ['live_zero', 'live_corrected', 'other_zero', 'other_corrected'] as const
const timingFields = ['channel_timing', 'contrast', 'ticks_10ms', ...voteKeys, ...contrastKeys]
type ChannelTiming = Record<typeof voteKeys[number], number> & {
  contrast: (Record<typeof contrastKeys[number], number> & { ticks_10ms: number }) | null
}
export type ClipWindows = Record<typeof windowKeys[number], number>
export type ClipLevels = Record<typeof levelKeys[number], number> & {
  windows?: ClipWindows
  bands?: [number, number, number, number]
}
// RC1. Bits 1, 2 and 4 may occur together. Code 8 is exclusive.
export type QualityCode = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8
type ReplayFailure = 'empty' | 'quality' | 'storage'
type Unavailable = {
  status: 'unavailable'; text: null; guess: null; failure?: keyof typeof failures; quality?: QualityCode
}
type SignalResult =
  | { status: 'done'; text: string; guess: Guess }
  | { status: 'pending'; text: null; guess: null }
  | Unavailable
type SignalReplay = { replay: Replay } & (
  | { levels?: never; trial_voice?: never }
  | { levels: ClipLevels; trial_voice?: TrialVoice }
)
export type SignalReading =
  | (SignalResult & { replay?: never; levels?: never; trial_voice?: never })
  | (Extract<SignalResult, { status: 'done' }> & SignalReplay)
  | (Unavailable & { failure: ReplayFailure } & SignalReplay)
type OtherReading = SignalReading & { paired_windows?: PairWindows; channel_timing?: ChannelTiming }
type SignalTrials = Record<'neutral' | 'peak' | 'hp100', SignalReading> & { other_neutral?: OtherReading }
export type SignalSlot = keyof SignalTrials
type CapLevels = { live: 0 | 1; ch0_dbfs: number | null; ch1_dbfs: number | null }
type DbPair = [number | null, number | null]
type ChannelLevels = { voice: DbPair; background: DbPair }
type ChannelCard = {
  live_channel: 0 | 1; frames: number; voice_frames: number; background_frames: number
  power_ratio_db: DbPair; clipped_samples: [number, number]; zero_frames: [number, number]
  levels_dbfs?: ChannelLevels
}
type Evaluation = {
  primary_status?: keyof typeof primaryReadings
  second_failure?: keyof typeof failures
  third_failure?: keyof typeof failures
  second_quality?: QualityCode
  third_quality?: QualityCode
  origin?: Origin
  vad_voice_ms?: number
  cap_levels?: CapLevels
  replay?: Replay
  rate_replay?: RateReplay
  literal_probe?: LiteralProbe
  status: Check; text: string | null; changed: boolean; possible_miss: boolean
  first: Guess | null; second: Guess | null; third: Guess | null
}

export type PrivateRow = {
  channels?: ChannelCard
  signal_trials?: SignalTrials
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
const exact = (value: Record<string, unknown>, keys: readonly string[]) =>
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

function checkedFailure(status: unknown, cause: unknown): keyof typeof failures {
  if (status !== 'unavailable' || typeof cause !== 'string' || !Object.hasOwn(failures, cause)) {
    throw new Error('Invalid private reading failure')
  }
  return cause as keyof typeof failures
}

function checkedQuality(cause: keyof typeof failures, value: unknown): QualityCode {
  if (cause !== 'quality' || !positive(value) || value > 8) throw new Error('Invalid private quality code')
  return value as QualityCode
}

function permitsReplay(failure: keyof typeof failures): failure is ReplayFailure {
  return failure === 'empty' || failure === 'quality' || failure === 'storage'
}

function hasCounts<K extends string>(value: Record<string, unknown>, keys: readonly K[]): value is Record<K, number> {
  return exact(value, keys) && keys.every(key => count(value[key]) && !Object.is(value[key], -0))
}

function clipWindows(value: unknown, levels: ClipLevels): ClipWindows {
  const bad = () => new Error('Invalid private clip windows')
  const r = record(value)
  if (!r || !hasCounts(r, windowKeys)) throw bad()
  const { blocks, quiet, strong, near_full: near, gap_runs: runs, gap_blocks: gaps, max_gap: longest } = r
  const { samples, near_full: nearSamples, peak_abs: peak, zeros } = levels
  // near_full counts samples in the parent and complete 20 ms windows here.
  // Bound the counts before multiplying. Even the longest clip has at most 350 windows.
  if (blocks !== Math.floor(samples / 320) || quiet + strong > blocks || near > strong ||
      near > nearSamples || nearSamples > 320 * near + samples % 320 ||
      strong > samples - zeros || (peak <= 32 && quiet !== blocks) || (peak < 512 && strong !== 0) ||
      runs > gaps || gaps > quiet || (runs === 0
        ? gaps !== 0 || longest !== 0
        : runs + 1 > strong || longest < 1 || longest > gaps ||
          longest + runs - 1 > gaps || gaps > longest * runs)) throw bad()
  return { ...r }
}

function clipLevels(value: unknown, duration: number): ClipLevels {
  const bad = () => new Error('Invalid private clip levels')
  const input = record(value)
  if (!input) throw bad()
  const { windows, bands, ...r } = input
  if (!hasCounts(r, levelKeys)) throw bad()
  const { samples, peak_abs: peak, rms_floor: rms, bias_abs: bias, zeros, zero_run: run,
    repeat_frames: repeats, near_full: near, rails, x2_limit: x2, x4_limit: x4 } = r
  // S16 mono at 16 kHz. Only complete 80 ms blocks participate in repeats.
  const nonzero = samples - zeros
  if (samples !== duration * 16 || samples < 1 || samples > 112000 ||
      peak > 32768 || bias > rms || rms > peak ||
      run > zeros || zeros > samples || (run === 0) !== (zeros === 0) ||
      (zeros === samples && run !== samples) || (zeros === samples) !== (peak === 0) ||
      rails > near || near > x2 || x2 > x4 || x4 > nonzero ||
      (near > 0) !== (peak >= 32441) || (x2 > 0) !== (peak >= 16384) || (x4 > 0) !== (peak >= 8192) ||
      (rails > 0 && peak < 32767) || (peak === 32768 && rails === 0) ||
      repeats > Math.max(0, Math.floor(samples / 1280) - 1) ||
      (repeats > 0 && nonzero < repeats + 1)) throw bad()
  const result: ClipLevels = r
  if (Object.hasOwn(input, 'windows')) result.windows = clipWindows(windows, r)
  if (Object.hasOwn(input, 'bands')) {
    // Rounding the RMS down to zero does not imply digital silence.
    if (!peak || !nonzero || !Array.isArray(bands) || bands.length !== 4 || Object.keys(bands).length !== 4 ||
        ![0, 1, 2, 3].every(i => Object.hasOwn(bands, i) && count(bands[i]) && !Object.is(bands[i], -0) &&
          bands[i] <= 100) || bands[0] + bands[1] + bands[2] + bands[3] !== 100) throw bad()
    result.bands = [bands[0], bands[1], bands[2], bands[3]]
  }
  return result
}

function trialVoice(value: unknown, levels: ClipLevels): TrialVoice {
  const bad = () => new Error('Invalid private trial activity')
  const input = record(value)
  if (!input) throw bad()
  const { bounds: raw, ...r } = input
  if (!hasCounts(r, trialVoiceKeys)) throw bad()
  const { frames, voiced, strong, longest } = r
  // Each frame outside a strong run can separate at most two runs.
  // An RMS of 0.006 needs at least one S16 magnitude of ceil(32768 × 0.006).
  if (frames < 1 || frames > 87 || frames !== Math.floor(levels.samples / 1280) ||
      voiced > frames || strong > voiced || longest > strong || (longest === 0) !== (strong === 0) ||
      strong > longest * (frames - strong + 1) ||
      (strong > 0 && (levels.peak_abs < 197 || levels.samples - levels.zeros < strong))) throw bad()
  if (!Object.hasOwn(input, 'bounds')) return r
  const bounds = record(raw)
  if (!bounds || !hasCounts(bounds, boundKeys)) throw bad()
  const { first, last, first_strong: start, last_strong: end } = bounds
  const possible = (a: number, b: number, n: number) => n === 0
    ? a === 0 && b === 0
    : a >= 1 && b <= frames && b - a + 1 >= n && (a === b) === (n === 1)
  if (!possible(first, last, voiced) || !possible(start, end, strong)) throw bad()
  if (strong) {
    // Outer voiced endpoints use distinct non-strong frames. Only gaps
    // between the strong endpoints can separate the required runs.
    const outside = Number(first < start) + Number(last > end)
    const width = end - start + 1
    if (start < first || end > last || voiced - strong < outside ||
        strong > longest * (width - strong + 1) || (longest === strong) !== (width === strong)) throw bad()
  }
  return { ...r, bounds: { ...bounds } }
}

function signalReading(value: unknown, duration: number): SignalReading {
  const r = record(value)
  if (!r || !Object.hasOwn(r, 'replay')) return signalResult(value)
  const { replay: raw, levels, trial_voice, ...result } = r
  const trial = signalResult(result)
  const wake = replay(raw, duration)
  const diagnostic: SignalReplay = Object.hasOwn(r, 'levels')
    ? { replay: wake, levels: clipLevels(levels, duration) }
    : { replay: wake }
  if (Object.hasOwn(r, 'trial_voice')) {
    if (!diagnostic.levels) throw new Error('Missing private trial levels')
    diagnostic.trial_voice = trialVoice(trial_voice, diagnostic.levels)
  }
  if (trial.status === 'done') return { ...trial, ...diagnostic }
  if (trial.status === 'unavailable' && trial.failure && permitsReplay(trial.failure)) {
    return { ...trial, failure: trial.failure, ...diagnostic }
  }
  throw new Error('Invalid private signal replay')
}

// RegExp.input can retain a rejected private reading after a successful
// match. Iterate Unicode code points so valid surrogate pairs stay intact.
function hasInvalidSignalCharacter(text: string) {
  for (const symbol of text) {
    const point = symbol.codePointAt(0)!
    const control = point <= 0x1f || (point >= 0x7f && point <= 0x9f)
    const unpaired = point >= 0xd800 && point <= 0xdfff
    if (control || unpaired || point === 0xfeff) return true
  }
  return false
}

function signalResult(value: unknown): SignalResult {
  const r = record(value)
  if (r?.status === 'unavailable' && r.text === null && r.guess === null && Object.hasOwn(r, 'failure')) {
    const failure = checkedFailure(r.status, r.failure)
    const keys = ['status', 'text', 'guess', 'failure']
    const result: Unavailable = { status: r.status, text: null, guess: null, failure }
    if (Object.hasOwn(r, 'quality')) {
      keys.push('quality')
      result.quality = checkedQuality(failure, r.quality)
    }
    if (!exact(r, keys)) throw new Error('Invalid private signal reading')
    return result
  }
  if (!r || !exact(r, ['status', 'text', 'guess'])) throw new Error('Invalid private signal reading')
  const { status, text } = r
  if ((status === 'pending' || status === 'unavailable') && text === null && r.guess === null) {
    return { status, text: null, guess: null }
  }
  // TextEncoder would silently replace unpaired UTF-16 surrogates.
  if (status === 'done' && typeof text === 'string' && text.length <= 512 && text.trim() &&
      !hasInvalidSignalCharacter(text) && encoder.encode(text).length <= 512) {
    const interpretation = guess(r.guess, text)
    if (interpretation) return { status, text, guess: interpretation }
  }
  throw new Error('Invalid private signal reading')
}

function pairPhase(value: unknown, blocks: number): PairPhase {
  const r = record(value)
  const bad = () => new Error('Invalid private paired phase')
  if (!r || !hasCounts(r, phaseKeys)) throw bad()
  const { both_quiet: qq, live_quiet_other_strong: qs, other_quiet_live_strong: sq,
    live_gap: ga, other_gap: gb } = r
  // Disjoint categories and their subsets are all bounded by 87 × 4 blocks.
  if (r.blocks !== blocks || qq + qs + sq > blocks || ga > qs || gb > sq ||
      ga + gb > Math.max(0, blocks - 4)) throw bad()
  return { ...r }
}

// Each 10 ms start with a full 20 ms window counts once. Both timing
// comparisons remove the same 12 starts per side, including at zero offset.
const omittedStarts = 24
export const timingWindows = (pair: PairWindows) => pair.aligned.blocks + pair.shifted.blocks - omittedStarts

function channelTiming(value: unknown, pair: PairWindows, frames: number, nearFull: boolean): ChannelTiming {
  const bad = () => new Error('Invalid private channel timing')
  const source = record(value)
  if (!source || !Object.hasOwn(source, 'contrast')) throw bad()
  const { contrast, ...votes } = source
  if (!hasCounts(votes, voteKeys) || votes.strong_at_zero > 2 || votes.confident_halves > 2 ||
      ((frames < 30 || nearFull) && (votes.strong_at_zero || votes.confident_halves))) throw bad()
  // Even two firm estimates may disagree about the offset.
  if (contrast === null) return { ...votes, contrast: null }
  const data = record(contrast)
  if (!data || votes.confident_halves !== 2 || !Object.hasOwn(data, 'ticks_10ms')) throw bad()
  const { ticks_10ms, ...counts } = data
  if (typeof ticks_10ms !== 'number' || !Number.isInteger(ticks_10ms) || Object.is(ticks_10ms, -0) ||
      Math.abs(ticks_10ms) > 12 || !hasCounts(counts, contrastKeys)) throw bad()
  const { live_zero, live_corrected, other_zero, other_corrected } = counts
  const { aligned, shifted } = pair
  const missingLive = aligned.live_quiet_other_strong + shifted.live_quiet_other_strong - live_zero
  const missingOther = aligned.other_quiet_live_strong + shifted.other_quiet_live_strong - other_zero
  const support = timingWindows(pair)
  // Quiet/strong categories are disjoint, including in the omitted margins.
  if (missingLive < 0 || missingOther < 0 || missingLive + missingOther > omittedStarts ||
      live_zero + other_zero > support || live_corrected + other_corrected > support ||
      (ticks_10ms === 0 && (votes.strong_at_zero !== 2 ||
        live_zero !== live_corrected || other_zero !== other_corrected))) throw bad()
  return { ...votes, contrast: { ticks_10ms, ...counts } }
}

function otherReading(value: unknown, duration: number, neutral: SignalReading): OtherReading {
  const raw = record(value)
  if (!raw || !Object.hasOwn(raw, 'paired_windows')) return signalReading(value, duration)
  const { paired_windows, channel_timing, ...reading } = raw
  const other = signalReading(reading, duration)
  const pair = record(paired_windows)
  const a = neutral.levels?.windows, b = other.levels?.windows
  const bad = () => new Error('Invalid private paired windows')
  if (!neutral.replay || !other.replay || !a || !b || !pair || !exact(pair, ['aligned', 'shifted'])) throw bad()
  // Each neutral W20 measurement already covers this exact whole-frame crop.
  // Only aligned partitions the same samples. A supported gap center needs
  // the opposite channel strong for that block and two blocks on either side.
  const aligned = pairPhase(pair.aligned, a.blocks)
  const shifted = pairPhase(pair.shifted, a.blocks - 1)
  const { blocks: n, both_quiet: qq, live_quiet_other_strong: qs, other_quiet_live_strong: sq,
    live_gap: ga, other_gap: gb } = aligned
  if (qq + qs > a.quiet || qq + sq > b.quiet || qs > b.strong || sq > a.strong ||
      qq < a.quiet + b.quiet - n || qs < a.quiet + b.strong - n || sq < b.quiet + a.strong - n ||
      ga > a.gap_blocks || gb > b.gap_blocks ||
      (ga > 0 && b.strong < ga + 4) || (gb > 0 && a.strong < gb + 4)) throw bad()
  const windows = { aligned, shifted }
  const result: OtherReading = { ...other, paired_windows: windows }
  if (Object.hasOwn(raw, 'channel_timing')) {
    result.channel_timing = channelTiming(channel_timing, windows, duration / 80, a.near_full > 0 || b.near_full > 0)
  }
  return result
}

function signalTrials(value: unknown, row: PrivateRow): SignalTrials {
  const { kind, duration, channels, evaluation: { origin } } = row
  const trials = record(value)
  const keys = ['neutral', 'peak', 'hp100']
  const paired = trials && Object.hasOwn(trials, 'other_neutral')
  // The decoded conversation already has text, a valid session and no
  // admission. channelCard matched each complete 80 ms frame to duration.
  const ambient = kind === 'conversation' && origin === 'ambient' && !row.continues && !row.interrupted &&
    channels && channels.frames >= 10 && channels.frames <= 87
  // A recovered or subsequent turn must carry its own complete channel
  // evidence. It cannot borrow the original command's other channel.
  const turn = (kind === 'recovered' || kind === 'follow_up') && origin === kind &&
    channels && channels.frames <= 87
  if (paired) {
    if (kind !== 'command' || (origin !== 'direct' && origin !== 'ambiguous') || !channels || channels.frames > 87) {
      throw new Error('Invalid paired signal trial')
    }
    keys.push('other_neutral')
  }
  if ((kind !== 'command' && kind !== 'incomplete' && !ambient && !turn) ||
      duration > 7000 || !trials || !exact(trials, keys)) {
    throw new Error('Invalid private signal comparison')
  }
  const neutral = signalReading(trials.neutral, duration)
  return {
    neutral,
    peak: signalReading(trials.peak, duration),
    hp100: signalReading(trials.hp100, duration),
    ...(paired ? { other_neutral: otherReading(trials.other_neutral, duration, neutral) } : {}),
  }
}

const score = (p: unknown): p is number => typeof p === 'number' && Number.isFinite(p) && p >= 0 && p <= 1

function rateReplay(value: unknown, duration: number): RateReplay {
  const r = record(value)
  const source = Math.ceil(duration / 80) + 10
  const frame = (n: unknown, rate: 11 | 12): n is number => positive(n) && n <= Math.floor(source * rate / 10)
  if (!r || !exact(r, rateKeys) || !score(r.peak_11) || !frame(r.frame_11, 11) ||
      !score(r.peak_12) || !frame(r.frame_12, 12)) throw new Error('Invalid private rate replay')
  return { peak_11: r.peak_11, frame_11: r.frame_11, peak_12: r.peak_12, frame_12: r.frame_12 }
}

function literalProbe(value: unknown, duration: number): LiteralProbe {
  const r = record(value)
  if (duration >= 320 && duration <= 7000 && r && hasCounts(r, ['label', 'band'])) {
    const { label, band } = r
    if (label === 0 && band === 0) return { label, band }
    if ((label === 1 || label === 2 || label === 3 || label === 4) &&
        (band === 1 || band === 2 || band === 3)) return { label, band }
  }
  throw new Error('Invalid private phrase measurement')
}

// Both keys are required even in digital silence. The levels cover the
// whole capped interval, independently of any later comparison or replay.
function capLevels(value: unknown): CapLevels {
  const r = record(value)
  const db = (v: unknown): v is number | null => v === null ||
    (typeof v === 'number' && Number.isInteger(v) && !Object.is(v, -0) && v >= -141 && v <= 0)
  if (!r || !exact(r, ['live', 'ch0_dbfs', 'ch1_dbfs']) ||
      (r.live !== 0 && r.live !== 1) || Object.is(r.live, -0) || !db(r.ch0_dbfs) || !db(r.ch1_dbfs)) {
    throw new Error('Invalid private capture levels')
  }
  return { live: r.live, ch0_dbfs: r.ch0_dbfs, ch1_dbfs: r.ch1_dbfs }
}

function replay(value: unknown, duration: number): Replay {
  const r = record(value)
  const frame = (n: unknown): n is number => positive(n) && n % 80 === 0 && n / 80 <= Math.ceil(duration / 80) + 10
  if (!r || !exact(r, ['primary_peak', 'probe_peak', 'primary_ms', 'probe_ms']) ||
      !score(r.primary_peak) || !score(r.probe_peak) || !frame(r.primary_ms) || !frame(r.probe_ms)) {
    throw new Error('Invalid private wake replay')
  }
  return { primary_peak: r.primary_peak, probe_peak: r.probe_peak, primary_ms: r.primary_ms, probe_ms: r.probe_ms }
}

function checkedOrigin(value: unknown, kind: PrivateRow['kind']): Origin {
  if (typeof value !== 'string' || !Object.hasOwn(origins, value) || origins[value as Origin].kind !== kind) {
    throw new Error('Invalid private origin')
  }
  return value as Origin
}

function evaluation(value: unknown, original: string | null, alternative: string | null, kind: PrivateRow['kind'],
  duration: number, admitted: boolean | null, check: Check): Evaluation {
  const e = record(value)
  const keys = ['status', 'text', 'changed', 'possible_miss', 'first', 'second', 'third']
  const reasons: Pick<Evaluation, 'second_failure' | 'third_failure' | 'second_quality' | 'third_quality'> = {}
  for (const [key, detail] of [['second_failure', 'second_quality'], ['third_failure', 'third_quality']] as const) {
    if (!e || !Object.hasOwn(e, key)) continue
    const status = key === 'second_failure' ? check : e.status
    const failure = checkedFailure(status, e[key])
    keys.push(key)
    reasons[key] = failure
    if (Object.hasOwn(e, detail)) {
      keys.push(detail)
      reasons[detail] = checkedQuality(failure, e[detail])
    }
  }
  if (e && Object.hasOwn(e, 'origin')) keys.push('origin')
  const cap: Pick<Evaluation, 'vad_voice_ms' | 'cap_levels'> = {}
  if (kind === 'incomplete') {
    if (!keys.includes('origin') || e?.origin !== 'incomplete' || !positive(e.vad_voice_ms) ||
        e.vad_voice_ms < 240 || e.vad_voice_ms > 5000 || e.vad_voice_ms % 40 !== 0) {
      throw new Error('Invalid private voice duration')
    }
    keys.push('vad_voice_ms')
    cap.vad_voice_ms = e.vad_voice_ms
    if (Object.hasOwn(e, 'cap_levels')) {
      keys.push('cap_levels')
      cap.cap_levels = capLevels(e.cap_levels)
    }
  }
  if (e && Object.hasOwn(e, 'primary_status')) {
    if (!keys.includes('origin') || kind === 'conversation' || kind === 'incomplete' || admitted !== false ||
        typeof e.primary_status !== 'string' || !Object.hasOwn(primaryReadings, e.primary_status) ||
        (e.primary_status === 'ok') !== (original !== null)) throw new Error('Invalid private rehearsal status')
    keys.push('primary_status')
  }
  if (e && Object.hasOwn(e, 'replay') && e.status !== 'pending' &&
      (!reasons.third_failure || permitsReplay(reasons.third_failure))) {
    keys.push('replay')
    if (Object.hasOwn(e, 'rate_replay')) {
      keys.push('rate_replay')
      if (Object.hasOwn(e, 'literal_probe')) keys.push('literal_probe')
    }
  }
  if (!e || !exact(e, keys) ||
      !content(e.text) || (e.status !== 'done' && e.status !== 'pending' && e.status !== 'unavailable') ||
      (e.status === 'done') !== (e.text !== null) || typeof e.changed !== 'boolean' ||
      (e.changed && (!original || !e.text || original === e.text)) ||
      typeof e.possible_miss !== 'boolean') throw new Error('Invalid private comparison')
  const first = guess(e.first, original)
  const second = guess(e.second, alternative)
  const third = guess(e.third, e.text)
  if (e.possible_miss && (kind !== 'conversation' || !(first?.named || third?.named))) {
    throw new Error('Invalid wake indicator')
  }
  const diagnostic = keys.includes('replay') ? { replay: replay(e.replay, duration) } : {}
  const rates = keys.includes('rate_replay') ? { rate_replay: rateReplay(e.rate_replay, duration) } : {}
  const phrase = keys.includes('literal_probe') ? { literal_probe: literalProbe(e.literal_probe, duration) } : {}
  const source = keys.includes('origin') ? { origin: checkedOrigin(e.origin, kind) } : {}
  const primary = keys.includes('primary_status') ? { primary_status: e.primary_status as keyof typeof primaryReadings } : {}
  return { status: e.status, text: e.text, changed: e.changed, possible_miss: e.possible_miss,
    first, second, third, ...diagnostic, ...rates, ...phrase, ...source, ...primary, ...reasons, ...cap }
}

export function describePrimary(row: PrivateRow): string {
  if (row.kind === 'incomplete') return 'Sin transcripción en vivo. Se descartó al alcanzar el límite de duración.'
  const status = row.evaluation.primary_status
  return status ? primaryReadings[status] : 'Sin transcripción inicial.'
}

export function describeMissing(row: PrivateRow, slot: 'second' | 'third'): string {
  const second = slot === 'second'
  const status = second ? row.check : row.evaluation.status
  if (status === 'pending') return second ? 'Segunda lectura pendiente.' : 'Tercera lectura pendiente.'
  const reason = second ? row.evaluation.second_failure : row.evaluation.third_failure
  if (reason) return failures[reason]
  return second ? 'Sin segunda lectura fiable.' : 'Sin tercera lectura fiable.'
}

export function describeMissingSignal(reading: Exclude<SignalReading, { status: 'done' }>): string {
  if (reading.status === 'pending') return 'Pendiente'
  return reading.failure ? failures[reading.failure] : 'Sin resultado'
}

export function describeGuess(g: Guess): string {
  const action = g.percent === null ? intents[g.intent] : `Ajustar brillo al ${g.percent} %`
  const place = g.target === null ? '' : ' · ' + targets[g.target]
  return action + place + (g.named ? ' · «Nexa» al inicio' : ' · Sin «Nexa» al inicio')
}

export function describeOrigin(row: PrivateRow): string {
  const origin = row.evaluation.origin
  if (!origin) return 'Origen sin informar · Sin simulación'
  return origins[origin].label + (origin === 'direct' ? '' : ' · Sin simulación')
}

// A fixed, fictional house. In a direct clip the grammar can resolve a
// local request using the known room. The client never fills a missing
// slot with the room, admission, replay scores or a different reading.
const lights = {
  escritorio: 'el grupo de luces del escritorio', hall: 'la luz del hall',
  living: 'la luz del living', cocina: 'la luz de la cocina',
}

// Surface vetoes only, after checking the literal initial name. Avoid
// RegExp's retained input and never supply a verb or target from this text.
const polite = new Set(['podes', 'puedes', 'podrias'])
const interrogatives = new Set(['que', 'quien', 'quienes', 'como', 'cuando', 'donde', 'adonde',
  'cual', 'cuales', 'cuanto', 'cuanta', 'cuantos', 'cuantas', 'si'])

function unsupportedEffectText(text: string) {
  if ([...'"\'«»“”‘’'].some(mark => text.includes(mark))) return true
  const folded = text.toLowerCase().normalize('NFD').replaceAll('\u0301', '').normalize('NFC')
  const afterName = folded.slice(folded.indexOf('nexa') + 4).trimStart()
  // Only an immediate closing mark can isolate "¿Nexa?" from its body.
  const closesName = afterName.startsWith('?')
  const body = closesName ? afterName.slice(1) : afterName
  const question = body.includes('?') || (closesName ? body : folded).includes('¿')
  const segments = new Intl.Segmenter('es-UY', { granularity: 'word' }).segment(body.replaceAll('.', ' '))
  let first = true, courtesy = false, closed = false, content = false
  for (const { segment, isWordLike } of segments) {
    if (!isWordLike) {
      if (!first && segment.includes('¿')) return true
      if (segment.includes('?')) closed = true
      continue
    }
    // A polite opening cannot carry across a second question or clause.
    if (closed) return true
    if ((first || courtesy) && interrogatives.has(segment)) return true
    if (first) {
      first = false
      courtesy = polite.has(segment)
      if (question && !courtesy) return true
      if (courtesy) continue
    }
    // An unmarked first-person question can survive ASR without punctuation.
    if (['puedo', 'podre', 'podria'].includes(segment)) return true
    // A prohibition or an explicit request to pay cannot support a light effect.
    if (['nadie', 'nada', 'paga', 'pagad', 'pagar'].includes(segment)) return true
    if (!['por', 'favor', 'porfa'].includes(segment)) content = true
  }
  return !content
}

function signalGuess(row: PrivateRow, slot: SignalSlot): Guess | null {
  // Brain binds the alternate channel to this same crop and computes each
  // guess from its own text. Paired windows and detector peaks are optional
  // acoustic diagnostics. They cannot establish a name or an interpretation.
  const card = row.channels
  const trial = row.signal_trials?.[slot]
  if (!card || !positive(card.frames) || card.frames > 87 || card.frames * 80 !== row.duration ||
      row.session !== null || row.voice !== null || row.continues || row.interrupted ||
      trial?.status !== 'done' || !trial.guess.named || !trial.text.trim()) return null

  // Exact digital silence only. Check the channel used for this view,
  // and this rendering's own samples. A low VAD or a quiet frame is not a veto.
  const channel = slot === 'other_neutral' ? 1 - card.live_channel : card.live_channel
  if (card.zero_frames[channel] === card.frames ||
      (trial.levels && trial.levels.zeros === trial.levels.samples)) return null

  // Lexical markers can veto a contradictory projection, never supply an
  // action or target. Keep a genuine rejection distinct from abstention.
  const words = wordMarkers(row, slot)
  if (!words?.first || words.names !== 1) return null
  const { intent, target } = trial.guess
  if (intent === 'blocked') return trial.guess
  if (target === 'other' || ((intent === 'light_state' || intent === 'climate_state') && target === null)) return null
  if (words.negations.length || words.both) return null
  const on = intent === 'light_on' || intent === 'room_on'
  const off = intent === 'light_off' || intent === 'room_off'
  if (on || off || intent === 'yellow' || intent === 'brightness') {
    // SetLight is distinct from both switch operations. An explicit light
    // also rules out a room-only effect (including Cosmos in the office).
    const roomOnly = intent === 'room_on' || intent === 'room_off'
    if (!target || words.verbs.some(verb => verb === 'Apagar' ? !off : !on)) return null
    // Absence of a light marker does not identify the whole room. A named
    // fixture can have the same room marker as a room-only command.
    if ((roomOnly && words.references.includes('Luz')) ||
        words.references.some(place => place !== 'Luz' && place !== 'Sala' && place !== targets[target]) ||
        unsupportedEffectText(trial.text)) return null
  }
  return trial.guess
}

export function simulatedOutcome(row: PrivateRow, reading: WordSlot): string | null {
  const e = row.evaluation
  if (row.kind !== 'command' || e.origin !== 'direct' || e.possible_miss) return null
  const g = reading === 'first' || reading === 'second' || reading === 'third'
    ? e[reading] : signalGuess(row, reading)
  if (!g?.named) return null
  switch (g.intent) {
    case 'time': case 'temperature': case 'light_state': case 'climate_state':
      return 'Consulta sin cambios en los dispositivos.'
    case 'clarify': return 'Pediría una aclaración sin cambiar los dispositivos.'
    case 'blocked': return 'Pedido bloqueado. Sin cambios.'
  }
  if (g.target === null || !Object.hasOwn(lights, g.target)) return null
  const desk = g.target === 'escritorio'
  const light = lights[g.target as keyof typeof lights]
  const unchanged = desk ? ' Cosmos seguiría igual.' : ''
  switch (g.intent) {
    case 'light_on': return `Se encendería ${light}.${unchanged}`
    case 'light_off': return `Se apagaría ${light}.${unchanged}`
    case 'yellow': return `Se pondría ${light} en amarillo RGB #FFFF00.${unchanged}`
    case 'brightness': return `Se ajustaría ${light} al ${g.percent} % de brillo.${unchanged}`
    case 'room_on': return desk ? 'Se encendería el grupo de luces del escritorio y después se activaría Cosmos.' : null
    case 'room_off': return desk ? 'Se detendría Cosmos y después se apagaría el grupo de luces del escritorio.' : null
    default: return null
  }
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

// Mirror nexa-web's channel bounds. S16 energy stays below 2^48 even at 12 s.
// For each possible number of nonzero frames, bound the count of samples at
// |x| >= 32441 compatible with the independently rounded level.
function levelBounds(frames: number, zeros: number, db: number | null) {
  if (db === null) return [{ active: 0, min: 0, max: 0 }]
  if (!frames || db > 0) return []
  const full = 32768 ** 2, near = 32441 ** 2, below = 32440 ** 2
  const scale = frames * 1280 * full
  const low = Math.ceil(scale * 10 ** ((db - 0.05) / 10))
  const high = Math.floor(Math.min(scale, scale * 10 ** ((db + 0.05) / 10)))
  if (low > high) return []
  const options = []
  for (let active = Math.max(1, frames - zeros); active <= frames; active++) {
    const samples = active * 1280
    const min = Math.ceil(Math.max(0, low - samples * below) / (full - below))
    // Nonzero frames with no near-limit sample need at least one unit each.
    const max = Math.floor(Math.min(samples, high / near, (high - active) / (near - 1)))
    if (min <= max) options.push({ active, min, max })
  }
  return options
}

function consistentLevels(card: ChannelCard, levels: ChannelLevels, i: 0 | 1) {
  const v = levels.voice[i], b = levels.background[i], db = card.power_ratio_db[i]
  if (v === null || b === null) {
    if (db !== null) return false
  } else if (db === null || Math.abs(v - b - db) > 0.100001) return false
  const zero = card.zero_frames[i], near = card.clipped_samples[i]
  const other = card.frames - card.voice_frames - card.background_frames
  const voice = levelBounds(card.voice_frames, zero, v)
  const background = levelBounds(card.background_frames, zero, b)
  return voice.some(a => background.some(b => {
    const left = card.frames - zero - a.active - b.active
    return left >= 0 && left <= other && near >= a.min + b.min && near <= a.max + b.max + left * 1280
  }))
}

function channelCard(value: unknown, duration: number): ChannelCard {
  const invalid = () => new Error('Invalid private channel comparison')
  const t = record(value)
  const keys = ['live_channel', 'frames', 'voice_frames', 'background_frames',
    'power_ratio_db', 'clipped_samples', 'zero_frames']
  if (t && Object.hasOwn(t, 'levels_dbfs')) keys.push('levels_dbfs')
  if (!t || !exact(t, keys)) throw invalid()
  const { live_channel: live, frames, voice_frames: voice, background_frames: floor,
    power_ratio_db: ratios, clipped_samples: clipped, zero_frames: zeros } = t
  const tenth = (n: unknown): n is number | null =>
    n === null || (typeof n === 'number' && Number.isInteger(n * 10))
  if ((live !== 0 && live !== 1) || !positive(frames) || frames * 80 !== duration ||
      !count(voice) || !count(floor) || voice + floor > frames ||
      !pair(clipped, count) || !pair(zeros, count) || !pair(ratios, tenth)) throw invalid()
  const card: ChannelCard = { live_channel: live, frames, voice_frames: voice, background_frames: floor,
    power_ratio_db: [...ratios], clipped_samples: [...clipped], zero_frames: [...zeros] }
  if (Object.hasOwn(t, 'levels_dbfs')) {
    const levels = record(t.levels_dbfs)
    if (!levels || !exact(levels, ['voice', 'background']) ||
        !pair(levels.voice, tenth) || !pair(levels.background, tenth)) throw invalid()
    card.levels_dbfs = { voice: [...levels.voice], background: [...levels.background] }
  }
  for (const i of [0, 1] as const) {
    const db = ratios[i]
    const zero = zeros[i]
    const clips = clipped[i]
    if (zero > frames || clips > (frames - zero) * 1280 ||
        (card.levels_dbfs && !consistentLevels(card, card.levels_dbfs, i))) throw invalid()
    // One class must be capable of being entirely silent if a ratio is absent.
    if (db === null) {
      if (Math.min(voice, floor) > zero) throw invalid()
      continue
    }
    // Same full-scale S16 and half-tenth rounding bounds as the private web projection.
    const bound = (n: number) => {
      const saturated = Math.max(0, clips - (frames - n) * 1280)
      const least = Math.max(1, n - zero, saturated * 32441 ** 2)
      return 10 * Math.log10(1280 * 32768 ** 2 * n / least) + 0.05
    }
    if (!voice || !floor || frames - zero < 2 || db < -bound(voice) || db > bound(floor)) throw invalid()
  }
  return card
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

// A capped interval has no live transcript or admission. Only its private
// comparisons may contain text, even if a later reading names a command.
const incompleteFields = [
  'room_id', 'index', 'kind', 'at_ms', 'duration_ms', 'expires_at', 'session', 'voice', 'continues',
  'interrupted', 'admitted', 'text', 'alternative', 'check', 'changed', 'older', 'evaluation', 'signal_trials',
]

// ReceiptSocket projects only snapshot.rows. Match Web's non_private_voice_projection
// for every nested key in those rows. Generic metadata such as blocks is allowed.
const nonPublicFields = new Set([...privateTrialFields, ...timingFields, ...rateKeys, ...pairedFields,
  'levels', 'windows', 'signal_windows', 'paired_windows', 'rate_replay',
  'quality_reasons', 'quality', 'second_quality', 'third_quality'])

// Private rows have three closed subobjects with their own decoders
// (evaluation.first and channels.frames have unrelated meanings).
function rejectTrialFields(value: unknown, forbidden: ReadonlySet<string>, privateRoot = false) {
  if (Array.isArray(value)) {
    for (const child of value) rejectTrialFields(child, forbidden)
    return
  }
  const row = record(value)
  if (!row) return
  for (const key of Object.keys(row)) {
    if (privateRoot && (key === 'evaluation' || key === 'channels' || key === 'signal_trials')) continue
    if (forbidden.has(key)) throw new Error('Unexpected private activity')
    rejectTrialFields(row[key], forbidden)
  }
}

export function assertPublicCaptures(items: readonly unknown[]) {
  rejectTrialFields(items, nonPublicFields)
}

// Keep each earlier projection closed, including in nested metadata.
const signalBandDetails = Object.freeze({
  ambient_signals: true, signal_windows: true, paired_windows: true, rate_replay: true,
  quality_reasons: true, channel_timing: true, trial_voice: true, turn_signals: true,
  voice_bounds: true, signal_bands: true,
})
const literalDetails = Object.freeze({ ...signalBandDetails, literal_probe: true })
export const privateReviewDetails = Object.freeze({ ...literalDetails, cap_levels: true })

export function privatePage(items: readonly unknown[], room: string, revision: string, before: number,
  details?: typeof signalBandDetails | typeof literalDetails | typeof privateReviewDetails): PrivatePage {
  if (!room || !revision || items.length > 24 || !Number.isSafeInteger(before) || before < 0) throw new Error('Invalid page')
  const withLiteral = details && Object.hasOwn(details, 'literal_probe')
  const withCap = details && Object.hasOwn(details, 'cap_levels')
  const expected = withCap ? privateReviewDetails : withLiteral ? literalDetails : signalBandDetails
  if (details === undefined) rejectTrialFields(items, bandFields)
  else if (!record(details) || !exact(details, Object.keys(expected)) ||
    !Object.values(details).every(flag => flag === true)) throw new Error('Invalid private capabilities')
  if (!withLiteral) rejectTrialFields(items, literalFields)
  if (!withCap) rejectTrialFields(items, capFields)
  let cursor = before || Number.MAX_SAFE_INTEGER
  let older = 0
  const rows = items.map((item, i): PrivateRow => {
    const row = record(item)
    rejectTrialFields(row, privateTrialFields, true)
    if (!row || Object.hasOwn(row, 'levels_dbfs') || Object.hasOwn(row, 'levels') || Object.hasOwn(row, 'windows') ||
        Object.hasOwn(row, 'other_neutral') || Object.hasOwn(row, 'paired_windows') ||
        timingFields.some(key => Object.hasOwn(row, key)) ||
        Object.hasOwn(row, 'rate_replay') || rateKeys.some(key => Object.hasOwn(row, key)) ||
        Object.hasOwn(row, 'quality_reasons') || Object.hasOwn(row, 'quality') ||
        Object.hasOwn(row, 'second_quality') || Object.hasOwn(row, 'third_quality') ||
        Object.hasOwn(row, 'vad_voice_ms') || row.room_id !== room || !positive(row.index) || row.index >= cursor ||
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
        (row.kind === 'incomplete' && (!exact(row, incompleteFields) || row.admitted !== false ||
          row.text !== null || row.duration_ms < 5080 || row.duration_ms > 7000 || row.duration_ms % 80 !== 40)) ||
        (row.kind === 'conversation'
          ? !row.session || !row.text || row.admitted !== null
          : row.session !== null || row.voice !== null || row.continues || row.interrupted)) {
      throw new Error('Invalid private transcript')
    }
    cursor = row.index
    if (row.older) older = cursor
    const kind = row.kind as PrivateRow['kind']
    const channels = Object.hasOwn(row, 'channels') ? channelCard(row.channels, row.duration_ms) : undefined
    const comparison = evaluation(row.evaluation, row.text, row.alternative, kind, row.duration_ms, row.admitted, row.check)
    const decoded: PrivateRow = {
      index: cursor, at: row.at_ms, duration: row.duration_ms, kind,
      session: row.session, voice: row.voice, text: row.text, alternative: row.alternative,
      check: row.check, changed: row.changed, admitted: row.admitted,
      ...(channels ? { channels } : {}),
      evaluation: comparison,
      continues: row.continues, interrupted: row.interrupted,
    }
    if (Object.hasOwn(row, 'signal_trials')) decoded.signal_trials = signalTrials(row.signal_trials, decoded)
    return decoded
  })
  rows.sort((a, b) => a.at - b.at || a.index - b.index)
  return { private: true, room, revision, rows, older }
}

export function voiceLabel(row: PrivateRow): string {
  if (row.kind !== 'conversation') return labels[row.kind]
  return row.voice === null ? 'Voz sin asignar' : 'Voz ' + row.voice
}
