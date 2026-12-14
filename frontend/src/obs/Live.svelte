<script lang="ts">
  import { onMount, tick } from 'svelte'
  import { effectLabels } from '../lib/home'
  import { ReceiptSocket } from '../lib/ws'
  import type { LiveRow, StreamStatus } from '../lib/ws'
  import { messageFor, record } from '../lib/session'
  import type { Session } from '../lib/session'

  let { session }: { session: Session } = $props()
  type Turn = {
    id: string; time: string; room: string; voice: string; transcript: string; response: string
    actions: string[]; playback: string
  }
  let live = $state.raw<LiveRow | null>(null)
  let turns = $state.raw<Turn[]>([])
  let status = $state<StreamStatus>('connecting')
  let error = $state('')
  let busy = $state(false)
  let client: ReceiptSocket | undefined
  const labels: Record<string, string> = {
    turn: 'Turno', wake: 'Activación', tts: 'Respuesta', alert: 'Alerta', cooldown: 'Cooldown', ha_state: 'Home Assistant',
  }

  function playbackLabel(status: unknown) {
    switch (status) {
      case 'completed': return 'Salida de audio finalizada'
      case 'cancelled': return 'Respuesta interrumpida'
      case 'unconfirmed': return 'No se confirmó la reproducción de la respuesta'
      default: return ''
    }
  }

  onMount(() => {
    let timer: ReturnType<typeof setTimeout> | undefined
    const cancel = () => clearTimeout(timer)
    const update = () => {
      cancel()
      timer = setTimeout(() => {
        if (!client?.ready) return
        if (busy) update()
        else void refresh()
      }, 250)
    }
    client = new ReceiptSocket(session, '/ws/live', {
      status(value) { status = value; if (value === 'ready') void refresh() },
      changed(channel, data) {
        if (channel === 'live') {
          live = data as LiveRow | null
          if ((live?.type === 'tts' && playbackLabel(live.status)) ||
              (live?.type === 'turn' && ['failed', 'action_recorded'].includes(live.status))) update()
        } else if (channel === 'conversations') turns = data as Turn[] ?? []
      },
      retired: cancel,
      cleared() { cancel(); error = '' },
      committed: tick,
    })
    const expire = () => client?.expire()
    window.addEventListener('focus', expire)
    document.addEventListener('visibilitychange', expire)
    return () => {
      cancel()
      client?.stop(); client = undefined
      window.removeEventListener('focus', expire)
      document.removeEventListener('visibilitychange', expire)
    }
  })

  function project(items: readonly unknown[]): Turn[] {
    return items.map(item => {
      const row = record(item)
      const id = typeof row?.id === 'string' ? row.id
        : typeof row?.conversation_id === 'string' ? row.conversation_id : null
      if (!id || id.length > 128) throw new Error('Invalid turn')
      const ts = typeof row?.ts === 'string' ? row.ts : ''
      const zone = typeof row?.zone === 'string' ? row.zone
        : typeof row?.room_id === 'string' ? row.room_id : ''
      const user = typeof row?.user === 'string' ? row.user : ''
      const stt = typeof row?.stt === 'string' ? row.stt : ''
      const tts = typeof row?.tts === 'string' ? row.tts : ''
      if (stt.length > 8192 || tts.length > 8192 || ts.length > 512 || zone.length > 512 || user.length > 512) {
        throw new Error('Invalid turn')
      }
      const routing = record(row?.routing)
      const actions = effectLabels(routing?.actions)
      const playback = playbackLabel(routing?.playback_status)
      return { id, time: ts, room: zone, voice: user, transcript: stt, response: tts, actions, playback }
    })
  }

  async function refresh() {
    if (!client?.ready || busy) return
    error = ''
    busy = true
    try {
      // The server defaults to 100 turns. ReceiptSocket accepts at most 50 per snapshot.
      await client.read('conversations', '/api/conversations?limit=50', { permissions: ['conversations:read'] }, project)
    } catch (failure) { if (client?.ready) error = messageFor(failure) }
    finally { busy = false }
  }
</script>

<section>
  <div class="heading-row">
    <h2>En vivo</h2>
    <span class="pill" role="status">{status === 'ready' ? 'Conectado' : status === 'connecting' ? 'Conectando' : 'Desconectado'}</span>
  </div>
  <p class="muted">Podés leer las respuestas sin parlantes. El estado del audio indica si terminó el envío, aunque no se haya escuchado en la sala.</p>
  <article class="card" aria-live="polite">
    {#if live}
      <h3>{labels[live.type]}</h3>
      {#if live.type === 'turn' && live.status === 'action_recorded'}<p>Se actualizó el resultado de una acción.</p>{/if}
      {#if live.title}<p>{live.title}</p>{/if}
      {#if live.text}<p>{live.text}</p>{/if}
      {#if live.type === 'tts' && playbackLabel(live.status)}<p>{playbackLabel(live.status)}</p>{/if}
      <p class="muted">{[live.ts, live.zone].filter(Boolean).join(' · ')}</p>
    {:else}
      <p class="muted">Sin eventos vigentes.</p>
    {/if}
  </article>
</section>

<section>
  <div class="heading-row">
    <h2>Conversaciones</h2>
    <button disabled={status !== 'ready' || busy} onclick={refresh}>Actualizar turnos</button>
  </div>
  {#if error}<p role="alert" class="error">{error}</p>{/if}
  <div class="grid">
    {#each turns as turn (turn.id)}
      <article class="card">
        <h3>{[turn.time, turn.room].filter(Boolean).join(' · ') || 'Turno'}</h3>
        {#if turn.voice}<p class="muted">Voz · {turn.voice}</p>{/if}
        <p>{turn.transcript}</p>
        {#if turn.actions.length}
          <ul>{#each turn.actions as action}<li>{action}</li>{/each}</ul>
        {/if}
        {#if turn.response}<p><strong>Nexa respondió</strong> · {turn.response}</p>{/if}
        {#if turn.playback}<p class="pill">{turn.playback}</p>{/if}
      </article>
    {:else}<p class="muted">Sin turnos vigentes.</p>{/each}
  </div>
</section>
