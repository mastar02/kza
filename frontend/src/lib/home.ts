import { HttpError, record } from './session'
import type { Session } from './session'

const operations = {
  turn_on: 'Encender', turn_off: 'Apagar', activate_scene: 'Activar escena',
  brightness: 'Brillo (%)', rgb_color: 'Color de la luz', color_temp_kelvin: 'Temperatura de color (K)',
  set_temperature: 'Temperatura objetivo (°C)', set_hvac_mode: 'Modo del aire',
  open_cover: 'Abrir', close_cover: 'Cerrar', stop_cover: 'Detener', set_cover_position: 'Posición (% abierto)',
} as const

const lightColors: Record<string, [number, number, number]> = {
  Amarillo: [255, 255, 0], Rojo: [255, 0, 0], Verde: [0, 255, 0], Azul: [0, 0, 255],
  Naranja: [255, 128, 0], Rosa: [255, 105, 180], Violeta: [148, 0, 211], Celeste: [135, 206, 235],
  Turquesa: [64, 224, 208], Cian: [0, 255, 255], Magenta: [255, 0, 255], Blanco: [255, 255, 255],
}

export type Operation = keyof typeof operations
type BareOperation = 'turn_on' | 'turn_off' | 'activate_scene' | 'open_cover' | 'close_cover' | 'stop_cover'

export type HomeCommand =
  | { operation: BareOperation }
  | { operation: 'rgb_color'; rgb_color: [number, number, number] }
  | { operation: 'brightness'; brightness_pct: number }
  | { operation: 'color_temp_kelvin'; color_temp_kelvin: number }
  | { operation: 'set_temperature'; temperature: number }
  | { operation: 'set_hvac_mode'; hvac_mode: string }
  | { operation: 'set_cover_position'; position: number }

export type Entity = {
  id: string; name: string; domain: string; state: string; available: boolean
  capabilities: Operation[]; limits: Record<string, unknown>; observation: unknown
  voiceExample?: string | null
  brightnessPct: number | null; colorTempKelvin: number | null
  temperature: number | null; currentTemperature: number | null
  currentHumidity: number | null; hvacAction: string | null; position: number | null
}
export type Room = {
  id: string; name: string; entityIds: string[]
  temperature: number | null; humidity: number | null
  defaultLight: string | null; defaultClimate: string | null
}
export type Catalog = {
  rooms: Room[]; entities: Entity[]; observation: unknown; observed: unknown; stale: boolean
  reason: string | null; snapshotAgeMs: number | null; consecutiveFailures: number
}

const byDomain: Record<string, readonly Operation[]> = {
  light: ['turn_on', 'turn_off', 'brightness', 'color_temp_kelvin', 'rgb_color'],
  switch: ['turn_on', 'turn_off'],
  nexa_room: ['turn_on', 'turn_off'],
  climate: ['turn_on', 'turn_off', 'set_temperature', 'set_hvac_mode'],
  cover: ['open_cover', 'close_cover', 'stop_cover', 'set_cover_position'],
  scene: ['activate_scene'],
}

const knownStates: Record<string, readonly string[]> = {
  nexa_room: ['on', 'off', 'mixed'],
  light: ['on', 'off'], switch: ['on', 'off'], cover: ['open', 'closed', 'opening', 'closing'],
  climate: ['off', 'cool', 'heat', 'dry', 'fan_only', 'auto', 'heat_cool'],
}

function entries(value: unknown): unknown[] { return Array.isArray(value) ? value : [] }
function strings(value: unknown): string[] {
  return entries(value).filter((item): item is string => typeof item === 'string')
}

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

export function catalogFrom(value: unknown): Catalog {
  const doc = record(value)
  if (!doc || !Array.isArray(doc.rooms) || !Array.isArray(doc.entities)) throw new Error('Invalid home catalog')
  const entityMap = new Map<string, Entity>()
  for (const raw of [...doc.entities, ...entries(doc.unassigned_entities)]) {
    const row = record(raw)
    if (typeof row?.entity_id !== 'string' || typeof row.domain !== 'string' ||
        !row.entity_id.startsWith(row.domain + '.')) continue
    const accepted = byDomain[row.domain] ?? []
    entityMap.set(row.entity_id, {
      id: row.entity_id, domain: row.domain,
      voiceExample: typeof row.voice_example === 'string' && row.voice_example.length <= 160 ? row.voice_example : null,
      name: typeof row.name === 'string' && row.name ? row.name : row.entity_id,
      state: typeof row.state === 'string' ? row.state : '',
      available: row.available === true, observation: row.observation,
      capabilities: strings(row.capabilities).filter((op): op is Operation => accepted.includes(op as Operation)),
      limits: record(row.control_limits) ?? {},
      brightnessPct: finiteNumber(row.brightness_pct),
      colorTempKelvin: finiteNumber(row.color_temp_kelvin),
      temperature: finiteNumber(row.temperature),
      currentTemperature: finiteNumber(row.current_temperature),
      currentHumidity: finiteNumber(row.current_humidity),
      hvacAction: typeof row.hvac_action === 'string' && row.hvac_action ? row.hvac_action : null,
      position: finiteNumber(row.position),
    })
  }
  const rooms = doc.rooms.flatMap(raw => {
    const row = record(raw)
    if (typeof row?.room_id !== 'string' || typeof row.name !== 'string') return []
    return [{
      id: row.room_id, name: row.name, entityIds: strings(row.entity_ids),
      temperature: finiteNumber(row.current_temperature),
      humidity: finiteNumber(row.current_humidity),
      defaultLight: typeof row.default_light === 'string' && row.default_light ? row.default_light : null,
      defaultClimate: typeof row.default_climate === 'string' && row.default_climate ? row.default_climate : null,
    }]
  })
  return { rooms, entities: [...entityMap.values()], stale: doc.stale !== false,
    observation: doc.observation, observed: doc.observed_at,
    reason: typeof doc.reason === 'string' ? doc.reason : null,
    snapshotAgeMs: finiteNumber(doc.snapshot_age_ms),
    consecutiveFailures: finiteNumber(doc.consecutive_failures) ?? 0 }
}

const CLOCK_SKEW_MS = 5000

function millis(value: unknown): number {
  return typeof value === 'number' ? value * 1000 : typeof value === 'string' ? Date.parse(value) : NaN
}

function fresh(value: unknown, now: number): boolean {
  const observation = record(value)
  return (observation?.state === 'fresh' || observation?.state === 'partial') &&
    millis(observation.observed_at) <= now + CLOCK_SKEW_MS && now < millis(observation.expires_at)
}

export function catalogFresh(catalog: Catalog, now: number): boolean {
  if (catalog.stale || ['unauthorized', 'credentials_paused', 'forbidden', 'starting', 'disabled', 'stale'].includes(catalog.reason ?? '')) return false
  return catalog.observation != null ? fresh(catalog.observation, now)
    : millis(catalog.observed) <= now + CLOCK_SKEW_MS && now - millis(catalog.observed) < 6000
}

export function catalogNotice(catalog: Catalog, now: number): string {
  switch (catalog.reason) {
    case 'forbidden': return 'Home Assistant denegó el acceso (403). Los controles están pausados hasta recuperar la conexión.'
    case 'credentials_paused': return 'Home Assistant volvió a rechazar la credencial (401). Se pausaron los intentos hasta revisar la credencial y volver a cargar Nexa.'
    case 'unauthorized': return 'Home Assistant rechazó la credencial (401). Los controles están pausados.'
    case 'disabled': return 'Home Assistant no está configurado.'
    case 'starting': return 'Esperando la primera lectura de Home Assistant.'
  }
  if (!catalogFresh(catalog, now)) return 'Sin datos recientes de Home Assistant. Los controles están pausados.'
  if (catalog.reason) return 'Falló la última actualización de Home Assistant. Los datos anteriores aún son válidos.'
  return ''
}

export function canControl(session: Session, catalog: Catalog, entity: Entity, operation: Operation, now = Date.now()): boolean {
  const stateKnown = entity.domain === 'scene' ? entity.state !== 'unavailable'
    : knownStates[entity.domain]?.includes(entity.state) === true
  return session.can('home:read', 'home:control') && catalogFresh(catalog, now) &&
    entity.available && stateKnown && (entity.observation == null || fresh(entity.observation, now)) &&
    byDomain[entity.domain]?.includes(operation) === true && entity.capabilities.includes(operation)
}

type Control = { operation: Operation; label: string } & (
  | { kind: 'button' }
  | { kind: 'number'; min: number; max: number; step: number }
  | { kind: 'select'; options: string[] }
)

export function controlFor(entity: Entity, operation: Operation): Control | null {
  if (entity.domain === 'nexa_room') {
    if (operation !== 'turn_on' && operation !== 'turn_off') return null
    return { operation, label: operation === 'turn_on' ? 'Encender conjunto' : 'Apagar conjunto', kind: 'button' }
  }
  const label = operations[operation]
  const limits = entity.limits
  const range = (min: unknown, max: unknown, step: unknown = 1): Control | null =>
    typeof min === 'number' && Number.isFinite(min) && typeof max === 'number' && Number.isFinite(max) && min <= max &&
    typeof step === 'number' && Number.isFinite(step) && step > 0
      ? { operation, label, kind: 'number', min, max, step } : null
  switch (operation) {
    case 'rgb_color': return entity.domain === 'light' && entity.capabilities.includes(operation)
      ? { operation, label, kind: 'select', options: Object.keys(lightColors) } : null
    case 'brightness': return range(limits.brightness_min ?? 0, limits.brightness_max ?? 100)
    case 'color_temp_kelvin': return range(limits.color_temp_min, limits.color_temp_max)
    case 'set_temperature': return range(limits.temperature_min, limits.temperature_max, limits.temperature_step)
    case 'set_cover_position': return range(limits.position_min, limits.position_max)
    case 'set_hvac_mode': {
      const options = strings(limits.hvac_modes)
      return options.length ? { operation, label, kind: 'select', options } : null
    }
    default: return { operation, label, kind: 'button' }
  }
}

export function commandFor(entity: Entity, operation: Operation, raw?: string): HomeCommand | null {
  const control = controlFor(entity, operation)
  if (!control) return null
  if (control.kind === 'button') return { operation: operation as BareOperation }
  if (control.kind === 'select') {
    if (!raw || !control.options.includes(raw)) return null
    if (operation === 'rgb_color') return { operation, rgb_color: [...lightColors[raw]!] }
    return operation === 'set_hvac_mode' ? { operation, hvac_mode: raw } : null
  }
  if (!raw?.trim()) return null
  const value = Number(raw)
  const steps = (value - control.min) / control.step
  if (!Number.isFinite(value) || value < control.min || value > control.max ||
      Math.abs(steps - Math.round(steps)) > 1e-7) return null
  switch (operation) {
    case 'brightness': return Number.isInteger(value) && value >= 0 && value <= 100 ? { operation, brightness_pct: value } : null
    case 'color_temp_kelvin': return Number.isInteger(value) && value > 0 ? { operation, color_temp_kelvin: value } : null
    case 'set_temperature': return { operation, temperature: value }
    case 'set_cover_position': return Number.isInteger(value) && value >= 0 && value <= 100 ? { operation, position: value } : null
    default: return null
  }
}

export type ActionStatus = 'in_progress' | 'accepted' | 'confirmed' | 'failed' | 'partial' | 'uncertain' | 'missing'
export type ActionReceipt = { request_id: string; entity_id: string; status: ActionStatus; reason?: string; effects?: string[] }
export const actionLabel: Record<ActionStatus, string> = {
  in_progress: 'En curso', accepted: 'Orden enviada a Home Assistant. Cambio sin verificar.',
  partial: 'Orden incompleta. Revisá los dispositivos antes de volver a actuar.',
  confirmed: 'Confirmado por Home Assistant', failed: 'Falló',
  uncertain: 'Sin confirmar', missing: 'Recibo todavía no disponible',
}

export function operationLabel(operation: unknown): string {
  return typeof operation === 'string' && Object.hasOwn(operations, operation)
    ? operations[operation as Operation] : 'Operación'
}

export function outcomeLabel(status: unknown, reason: unknown): string {
  if (status === 'mode_required') return 'Falta indicar el modo del aire'
  if (status === 'unresolved') return 'Dispositivo sin identificar'
  if (status === 'denied_action' || status === 'PermissionDenied') return 'Acción no autorizada'
  if (status === 'low_confidence') return 'Orden ambigua'
  if (status === 'not_sent' || status === 'rejected') status = 'failed'
  if (typeof status !== 'string' || !Object.hasOwn(actionLabel, status)) return 'Sin confirmar'
  return receiptLabel({ status: status as ActionStatus,
    ...(typeof reason === 'string' ? { reason } : {}) })
}

export function effectLabels(raw: unknown): string[] {
  return entries(raw).flatMap(value => {
    const row = record(value)
    if (!row) return []
    const name = typeof row.entity_id === 'string' ? row.entity_id : ''
    return [[name, operationLabel(row.operation), outcomeLabel(row.status, row.reason ?? row.detail)].filter(Boolean).join(' · ')]
  })
}

export function receiptLabel(receipt: Pick<ActionReceipt, 'status' | 'reason'>): string {
  if (receipt.status === 'failed') {
    switch (receipt.reason) {
      case '401': case '403': case 'AccessDenied': return 'Home Assistant denegó el acceso.'
      case 'Unavailable': return 'El dispositivo no está disponible.'
      case 'Capability(WholeDegreesRequired)': return 'No se envió la orden. Usá grados enteros para este aire.'
      case 'Capability(Unsupported)': return 'No se pudo verificar que el dispositivo admita ese ajuste.'
      case 'PriorFailure': return 'No se envió por un fallo anterior.'
      case 'CircuitOpen': return 'Home Assistant no responde. La orden no se envió.'
      case 'StateUnverified': return 'No se pudo verificar el estado. La orden no se envió.'
    }
  }
  return actionLabel[receipt.status]
}

export async function readReceipt(session: Session, expected: ActionReceipt): Promise<ActionReceipt> {
  try {
    return receiptFrom(await session.request('/api/home/actions?request_id=' + encodeURIComponent(expected.request_id),
      { permissions: ['home:read'] }), expected)
  } catch (error) {
    if (!session.can('home:read')) throw error
    return { ...expected, status: error instanceof HttpError && error.status === 404 ? 'missing' : 'uncertain' }
  }
}

function receiptFrom(value: unknown, expected: ActionReceipt): ActionReceipt {
  const row = record(value)
  const status = row?.status
  if (row?.request_id !== expected.request_id || row.entity_id !== expected.entity_id ||
      (status !== 'in_progress' && status !== 'accepted' && status !== 'confirmed' &&
       status !== 'failed' && status !== 'uncertain' && status !== 'partial')) {
    throw new Error('Invalid home action receipt')
  }
  const effects = effectLabels(row.effects)
  return { entity_id: expected.entity_id, request_id: expected.request_id, status,
    ...(effects.length ? { effects } : {}),
    ...(typeof row.reason === 'string' ? { reason: row.reason } : {}) }
}

function commandValue(command: HomeCommand): string | undefined {
  switch (command.operation) {
    case 'rgb_color': {
      const channels = command.rgb_color
      return Array.isArray(channels) && channels.length === 3
        ? Object.keys(lightColors).find(name => lightColors[name]!.every((value, i) => value === channels[i]))
        : undefined
    }
    case 'brightness': return String(command.brightness_pct)
    case 'color_temp_kelvin': return String(command.color_temp_kelvin)
    case 'set_temperature': return String(command.temperature)
    case 'set_hvac_mode': return command.hvac_mode
    case 'set_cover_position': return String(command.position)
    default: return undefined
  }
}

export async function submitAction(session: Session, catalog: Catalog, entity: Entity, command: HomeCommand,
  requestId: string = crypto.randomUUID()): Promise<ActionReceipt> {
  const { operation } = command
  if (!canControl(session, catalog, entity, operation)) throw new HttpError(403)
  const body = commandFor(entity, operation, commandValue(command))
  if (!body || !/^[A-Za-z0-9_.:-]{1,128}$/.test(requestId)) throw new Error('Invalid home action')
  const expected: ActionReceipt = { request_id: requestId, entity_id: entity.id, status: 'in_progress' }
  try {
    const value = await session.request('/api/home/actions', {
      permissions: ['home:read', 'home:control'], method: 'POST',
      body: { ...body, entity_id: entity.id, request_id: requestId },
    })
    return receiptFrom(value, expected)
  } catch (error) {
    if (!session.can('home:read', 'home:control')) throw error
    return readReceipt(session, expected)
  }
}

export function elapsedLabel(ms: number): string {
  if (ms < 1000) return Math.floor(ms) + ' ms'
  if (ms < 60_000) return Math.floor(ms / 1000) + ' s'
  if (ms < 3_600_000) return Math.floor(ms / 60_000) + ' min'
  if (ms < 86_400_000) return Math.floor(ms / 3_600_000) + ' h'
  return Math.floor(ms / 86_400_000) + ' días'
}

const wakeLabels = {
  detected: 'Activaciones detectadas', no_speech: 'Sin habla', incomplete: 'Incompletas',
  yielded: 'Cedidas a otro ambiente', selected: 'Seleccionadas en este ambiente',
  recovered: 'Recuperadas tras descarte de otra sala',
  published: 'Enviadas al canal de voz', dropped: 'Sin entregar',
}

const frameLabels = {
  guard_blocked_frames: 'Tras varios descartes de audio',
  playback_blocked_frames: 'Sin voz suficiente durante una respuesta',
}

// The score is a rolling maximum, not a probability or a count of requests.
function wakePeak(value: unknown, elapsedMs: number) {
  const peak = record(value)
  const score = finiteNumber(peak?.score)
  const threshold = finiteNumber(peak?.threshold)
  const age = finiteNumber(peak?.age_ms)
  if (score === null || score < 0 || score > 1 || threshold === null || threshold <= 0 || threshold > 1 ||
    age === null || !Number.isSafeInteger(age) || age < 0 || !Number.isFinite(elapsedMs) ||
    elapsedMs < 0 || age + elapsedMs >= 15_000) return null
  const format = (n: number) => n.toFixed(3).replace('.', ',')
  return { score, threshold, scoreText: format(score), thresholdText: format(threshold), reached: score >= threshold }
}

export function audioStatus(row: Record<string, unknown>, expired = false, elapsedMs = 0) {
  const capture = record(row.capture)
  const playback = record(row.playback)
  const voice = record(row.voice)
  const wake = record(voice?.wake)
  const counts = (labels: Record<string, string>) => Object.entries(labels).flatMap(([key, label]) => {
    const count = finiteNumber(wake?.[key])
    if (expired || count === null || !Number.isSafeInteger(count) || count < 0) return []
    return [{ label, count, lost: key === 'dropped' && count > 0 }]
  })
  const age = finiteNumber(capture?.frame_age_ms)
  const stale = capture?.stale === true && capture.state !== 'muted'
  const muted = capture?.state === 'muted'
  const input = expired ? 'Lectura vencida' : muted ? 'Silenciado' : stale ? 'Sin audio reciente'
    : capture?.state === 'receiving' ? 'Recibiendo audio'
    : capture?.state === 'recovering' ? 'Reconectando'
    : capture?.state === 'waiting' ? 'En espera' : 'Sin conexión'
  const output = expired ? 'Lectura vencida' : playback?.state === 'degraded' ? 'Falló la última reproducción'
    : playback?.state === 'ok' ? 'Última reproducción correcta' : 'Sin verificar'
  return {
    input, output, activity: counts(wakeLabels), blockedFrames: counts(frameLabels), muted,
    peak: !expired && !stale && capture?.state === 'receiving' ? wakePeak(voice?.peak, elapsedMs) : null,
    inputFault: !expired && (stale || capture?.state === 'offline' || capture?.state === 'recovering'),
    outputFault: !expired && playback?.state === 'degraded',
    age: expired || muted || age === null ? null : elapsedLabel(age),
    failures: finiteNumber(playback?.failures), retries: finiteNumber(playback?.open_retries),
    recoveries: finiteNumber(capture?.recoveries),
  }
}

export async function loadHomeAssets(session: Session, signal: AbortSignal) {
  const [model, plan] = await Promise.allSettled([
    session.homeAsset('model', signal), session.homeAsset('plan', signal),
  ])
  signal.throwIfAborted()
  if (!session.can('home:read')) return { model: null, plan: null }
  return { model: model.status === 'fulfilled' ? model.value : null,
    plan: plan.status === 'fulfilled' ? record(plan.value) ?? null : null }
}
