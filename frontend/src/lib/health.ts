// Each daemon owns its health detail. Recognize only its published counters and
// keep unfamiliar fields visible during upgrades, without inventing zeroes.
type Field = { label: string; value: string }
const brain = new Map(Object.entries({
  consecutive_failures: 'Fallos seguidos de actualización de HA',
  stream_losses: 'Cortes del canal de voz',
  subscribe_failures: 'Fallos al conectar el canal',
  voice_admitted: 'Turnos admitidos',
  voice_rejected: 'Turnos descartados',
  unverified_wake: 'Activaciones sin verificar',
  voice_failed: 'Turnos con error',
  queue_full: 'Pedidos descartados por cola llena',
  expired_followups: 'Seguimientos vencidos',
  invalid_audio: 'Entradas de audio inválidas',
  multi_rate_admitted: 'Detector adicional · turnos admitidos',
  multi_rate_rejected: 'Detector adicional · descartes',
  multi_rate_disagreement: 'Descartes por transcripciones distintas',
}))
const audio = new Map(Object.entries({
  utterance_subscribers: 'Receptores del canal de voz',
  utterances_published: 'Segmentos publicados',
  utterances_dropped: 'Segmentos descartados',
  utterances_lagged: 'Segmentos perdidos por demora',
  playbacks_failed: 'Fallos de reproducción',
  capture_xruns: 'Interrupciones de captura ALSA',
  ring_overruns: 'Desbordes del búfer de captura',
  watchdog_reboots: 'Reinicios automáticos de micrófono',
  stale_rooms: 'Salas sin tramas recientes',
  playback_degraded_rooms: 'Salas con fallos de salida',
}))
const ha = new Map(Object.entries({
  ok: 'Actualizado', disabled: 'Sin configurar', starting: 'Esperando datos', stale: 'Datos vencidos',
  forbidden: 'Acceso denegado (403)', unauthorized: 'Credencial rechazada (401)',
  credentials_paused: 'Intentos pausados por rechazos (401)', transport: 'Error de conexión',
  invalid_response: 'Respuesta inválida', http_error: 'Error HTTP',
}))
const stream = new Map(Object.entries({
  connecting: 'Conectando', connected: 'Conectado', offline: 'Desconectado',
}))
const capture = new Map(Object.entries({
  ready: 'Listo',
  'capture control is unavailable': 'Control de captura no disponible',
  'room capture stale or recovering': 'Captura detenida o en recuperación',
  'room playback unavailable': 'Salida de voz no disponible',
  'capture muted': 'Captura silenciada',
  'capture muted, room playback unavailable': 'Captura silenciada y salida no disponible',
  'capture sealed, awaiting confirmation': 'Captura bloqueada, pendiente de confirmación',
}))

export function daemonDetails(service: string, detail: unknown): Field[] {
  if (typeof detail !== 'string' || !detail.trim()) return []
  if (service !== 'brain' && service !== 'audio') return [{ label: 'Detalle', value: detail }]
  const counters = service === 'brain' ? brain : audio
  const fields: Field[] = []
  const other: string[] = []
  for (const part of detail.split(';').map(item => item.trim()).filter(Boolean)) {
    const match = /^([a-z_]+)=([a-z0-9_]+)$/.exec(part)
    const key = match?.[1] ?? ''
    const value = match?.[2] ?? ''
    const counter = counters.get(key)
    if (counter && /^\d{1,20}$/.test(value)) {
      fields.push({ label: counter, value: BigInt(value).toLocaleString('es-UY') })
    } else if (service === 'brain' && key === 'ha' && ha.has(value)) {
      fields.push({ label: 'Home Assistant', value: ha.get(value)! })
    } else if (service === 'brain' && key === 'voice_stream' && stream.has(value)) {
      fields.push({ label: 'Canal de voz', value: stream.get(value)! })
    } else if (service === 'audio' && capture.has(part)) {
      fields.push({ label: 'Audio', value: capture.get(part)! })
    } else if (service === 'audio' && key === 'amp_mode') {
      fields.push({ label: 'Conexión del amplificador', value })
    } else other.push(part)
  }
  if (other.length) fields.push({ label: 'Detalle', value: other.join('; ') })
  return fields
}
