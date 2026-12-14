import { describe, expect, it } from 'vitest'
import { daemonDetails } from '../src/lib/health'

describe('voice health in system diagnostics', () => {
  it('separates rejected wake candidates, saturation and loss of access from a disconnected stream', () => {
    expect(daemonDetails('brain', 'ha=forbidden; voice_stream=offline; unverified_wake=2; queue_full=0')).toEqual([
      { label: 'Home Assistant', value: 'Acceso denegado (403)' },
      { label: 'Canal de voz', value: 'Desconectado' },
      { label: 'Activaciones sin verificar', value: '2' },
      { label: 'Pedidos descartados por cola llena', value: '0' },
    ])
  })

  it('keeps intentional mute distinct from an output problem even without capture frames', () => {
    expect(daemonDetails('audio', 'capture muted; stale_rooms=0; playback_degraded_rooms=1')).toEqual([
      { label: 'Audio', value: 'Captura silenciada' },
      { label: 'Salas sin tramas recientes', value: '0' },
      { label: 'Salas con fallos de salida', value: '1' },
    ])
  })

  it('keeps unknown or malformed fields visible without attributing counters to other daemons', () => {
    expect(daemonDetails('audio', null)).toEqual([])
    expect(daemonDetails('ml', 'ready; queue_full=1')).toEqual([{ label: 'Detalle', value: 'ready; queue_full=1' }])
    expect(daemonDetails('brain', 'ha=future; queue_full=-1; stale_rooms=7; voice_stream=unknown')).toEqual([
      { label: 'Detalle', value: 'ha=future; queue_full=-1; stale_rooms=7; voice_stream=unknown' },
    ])
  })
})
