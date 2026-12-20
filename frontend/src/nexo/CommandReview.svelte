<script lang="ts">
  import { onMount, untrack } from 'svelte'
  import { archiveWork } from '../lib/archiveWork'
  import { Mutation } from '../lib/mutation.svelte'
  import { channelTotals, comparisonTotals } from '../lib/privateReview'
  import { Resource } from '../lib/resource.svelte'
  import { record, type Session } from '../lib/session'

  let { session, compact = false }: { session: Session; compact?: boolean } = $props()
  const owner = untrack(() => session)
  const path = '/api/admin/command-review'
  const permissions = ['admin:manage']
  const broadPermissions = [...permissions, 'voices:read', 'voices:review', 'conversations:read', 'ambient:control']
  const write = new Mutation(owner)
  const status = new Resource(owner, async signal =>
    record(await owner.request(path, { permissions, signal })) ?? null)
  const info = $derived(status.data)
  const known = $derived(!status.error && typeof info?.enabled === 'boolean')
  const active = $derived(known && info?.enabled === true)
  const unsaved = $derived(info?.persistence_failed === true)
  const privateMode = $derived(info?.private_mode === true)
  const rehearsal = $derived(known && info?.voice_evaluation_only === true)
  const comparison = $derived(comparisonTotals(info))
  const work = $derived(info?.archive_work_unavailable === true ? null : archiveWork(info))
  const incomplete = $derived([info?.archive_skipped, info?.archive_evicted, info?.archive_unreadable]
    .some(n => typeof n === 'number' && n > 0))
  const channels = $derived(channelTotals(info))
  const decibels = new Intl.NumberFormat('es-UY', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
  const hasRevision = $derived(known && !unsaved && typeof info?.revision === 'string' && info.revision.length > 0)
  const canEnable = $derived(hasRevision && !active && !privateMode && !rehearsal)
  const canExpand = $derived(hasRevision && (!active || !privateMode) && owner.can(...broadPermissions))
  const count = (value: unknown) => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : '–'

  onMount(() => {
    const sync = () => {
      if (document.visibilityState === 'visible' && !write.busy && owner.can('admin:manage')) void status.load(true)
    }
    void status.load()
    const timer = window.setInterval(sync, 20_000)
    window.addEventListener('focus', sync)
    return () => {
      window.removeEventListener('focus', sync)
      window.clearInterval(timer)
      write.destroy()
      status.destroy()
    }
  })

  function change(enabled: boolean, includeChats = false) {
    if (write.busy || !owner.can('admin:manage')) return
    if (enabled && includeChats && (!canExpand || !window.confirm(
      '¿Todas las personas de las salas aceptan guardar hasta 24 horas en KZA los pedidos, incluso los descartados, y los tramos hablados de conversaciones? El audio y los textos se cifran en memoria. Las etiquetas Voz 1 y Voz 2 se reinician en cada charla. Esta opción reemplaza la captura ambiental habitual por revisión privada, sin perfiles ni resúmenes permanentes de esas charlas. Se vacía la revisión anterior. Pausá antes de recibir visitas.'
    ))) return
    if (enabled && !includeChats && (!canEnable || !window.confirm(
      '¿Todas las personas que usan estas salas aceptan guardar pedidos de casa cifrados en KZA hasta 24 horas? Incluye órdenes de luz con sala explícita que se reconocen como «Next up» y que Home Assistant confirma. Nexa comparará los pedidos y podrá volver a interpretar una consulta de estado dudosa. Ambas tareas se hacen en KZA, sin repetir acciones.'
    ))) return
    const body = enabled
      ? { enabled, expected_revision: info?.revision, consent_confirmed: true,
          ...(includeChats ? { conversation_consent_confirmed: true } : {}) }
      : { enabled }
    status.clear()
    void write.run(path, { method: 'POST', permissions: includeChats ? broadPermissions : permissions, body }, () => status.load(), response => {
      const next = record(response)
      if (next?.persistence_failed === true) return 'No se pudo guardar la preferencia. Revisá el estado antes de reiniciar.'
      if (next?.enabled !== enabled) return 'Cambio sin confirmar. Volvé a consultar el estado.'
      if (includeChats && next.private_mode !== true) return 'No se confirmó el permiso de conversaciones.'
      if (!enabled && next.retained === 0) {
        if (next.private_mode === true && (next.saved_requests !== 0 || next.saved_segments !== 0)) return 'Borrado sin confirmar.'
        if (typeof BroadcastChannel !== 'undefined') {
          const notice = new BroadcastChannel('nexa-review-pause')
          notice.postMessage('paused')
          notice.close()
        }
        return 'Revisión pausada. Se borraron los audios de revisión.'
      }
      return enabled ? 'Revisión local activada.' : 'Revisá el estado de los audios.'
    })
  }
</script>

<div class:card={!compact} class:compact aria-label="Revisión local de pedidos" role="group">
  {#if !compact}<h2>Revisión de pedidos de voz</h2>{/if}
  {#if rehearsal}
    <div class="rehearsal" role="status">
      <strong>Ensayo de voz activo</strong>
      <p>Nexa no ejecuta pedidos de voz ni responde por los parlantes. Los controles manuales siguen disponibles.
        Pausar o reanudar la revisión no cambia el modo de ensayo.</p>
    </div>
  {/if}
  <div class="button-row">
    <span class="pill" class:active>{unsaved ? 'Pausa sin guardar' : active ? 'Revisión local activa' : known ? 'Revisión en pausa' : 'Revisión sin verificar'}</span>
    {#if privateMode}<span class="pill">{active ? 'Pedidos y conversaciones' : 'Modo visitas'}</span>{/if}
    {#if active || !known || unsaved}
      <button disabled={write.busy} onclick={() => change(false)}>Pausar y borrar audios</button>
    {/if}
    {#if !compact}
      {#if canEnable}
        <button disabled={write.busy || status.busy} onclick={() => change(true)}>Activar revisión</button>
      {/if}
      {#if canExpand}
        <button disabled={write.busy || status.busy} onclick={() => change(true, true)}>Activar pedidos y conversaciones</button>
      {/if}
      <button disabled={write.busy || status.busy} onclick={() => status.load(true)}>Actualizar revisión</button>
    {/if}
  </div>
  {#if write.feedback}<p role="status">{write.feedback}</p>{/if}
  {#if status.error}<p role="alert" class="error">{status.error}</p>{/if}
  {#if unsaved}
    <p class="error" role="alert">La revisión está suspendida ahora. Podría reactivarse al reiniciar. Volvé a pausar y verificá el resultado.</p>
  {/if}
  {#if privateMode}
    {#if active}
      <p>Si hay visitas, pausá para borrar los audios y textos de esta revisión.
        {#if known && info?.voice_evaluation_only === false}Nexa seguirá atendiendo pedidos en vivo.{/if}
      </p>
    {:else}
      <p>Se suspende la revisión de pedidos y el procesamiento ambiental privado. Para silenciar los micrófonos usá Captura.</p>
    {/if}
    {#if !compact}
      <p>En las {count(info?.rooms)} salas, KZA guarda en memoria cifrada los intentos de voz y los tramos hablados que superan el filtro de ambiente.
        Se borran al pausar, al reiniciar o antes de {count(info?.max_hours)} horas. Si el servicio se cierra de forma inesperada, la revisión queda en pausa hasta que vuelvas a activarla. Con el límite de {count(info?.archive_limit_mib)} MiB se eliminan primero los más antiguos.</p>
      <p>En Voces → Analizar conversaciones elegí una sala y pulsá Leer transcripciones privadas.
        Los números de voz se reinician en cada charla. La revisión no ejecuta pedidos, no crea perfiles personales ni agrega resúmenes permanentes a la memoria ambiental.</p>
      {#if active && !unsaved}
        <div class="metrics">
          <div><strong>{count(info?.saved_requests)}</strong><span>Intentos guardados</span></div>
          <div><strong>{count(info?.archive_sessions)}</strong><span>Charlas</span></div>
          <div><strong>{count(info?.saved_segments)}</strong><span>Tramos de charla</span></div>
          <div><strong>{count(info?.voice_uncertain)}</strong><span>Sin voz asignada</span></div>
        </div>
        <div class="comparisons">
          <div>
            <h3>Segunda lectura · ajuste local</h3>
            <dl>
              <div><dt>Completadas</dt><dd>{count(info?.rechecked)}</dd></div>
              <div><dt>Difieren de la original</dt><dd>{count(info?.recheck_changed)}</dd></div>
              <div><dt>Sin resultado</dt><dd>{count(info?.recheck_failed)}</dd></div>
            </dl>
          </div>
          <div>
            <h3>Tercera lectura · Whisper large-v3 en CPU</h3>
            <dl>
              <div><dt>Completadas</dt><dd>{comparison?.completed ?? '–'}</dd></div>
              <div><dt>Difieren de la original</dt><dd>{comparison?.changed ?? '–'}</dd></div>
              <div><dt>Sin resultado</dt><dd>{comparison?.failed ?? '–'}</dd></div>
            </dl>
          </div>
        </div>
        {#if comparison}
          <p class="possible"><strong>Posibles activaciones perdidas · {comparison.possible}</strong></p>
          <p class="muted">Se cuenta un tramo de charla cuando la lectura original o la tercera empieza con «Nexa» y
            no se conservó un intento de pedido simultáneo en ninguna sala. Son indicios que requieren revisión.</p>
          {#if incomplete}
            <p>Faltan tramos. Los indicios son incompletos y pueden sobreestimar las activaciones perdidas
              si se descartó un pedido que Nexa sí detectó.</p>
          {/if}
        {:else}
          <p role="alert" class="error">No se pudieron verificar los contadores de la tercera lectura.
            Podés pausar y borrar los audios igual.</p>
        {/if}
        <p class="muted">Tramos descartados · {count(info?.archive_skipped)}.
          De esos, {count(info?.archive_unverified)} por inicio sin verificar y {count(info?.archive_boundary)} por posible audio anterior al permiso.
          Errores al leer textos o etiquetas · {count(info?.archive_unreadable)}.
          Eliminados por espacio · {count(info?.archive_evicted)}. Las diferencias entre lecturas no indican por sí solas cuál fue correcta.</p>
        {#if work}
          <details>
            <summary>Revisión antes del borrado</summary>
            <p class="muted">Compará los tramos que siguen en memoria con los que se borraron
              por falta de espacio o por vencimiento desde que se activó la revisión.</p>
            <table aria-label="Cobertura de la revisión local">
              <thead>
                <tr><th scope="col">Estado</th><th scope="col">En memoria</th><th scope="col">Sin espacio</th><th scope="col">Vencidos</th></tr>
              </thead>
              <tbody>
                {#each work as line}
                  <tr><th scope="row">{line.title}</th>{#each line.counts as n}<td>{n}</td>{/each}</tr>
                {/each}
              </tbody>
            </table>
            <p class="muted">Un tramo puede tener un fallo y otra lectura pendiente.
              La revisión completa incluye las dos relecturas y todos los ajustes asignados.
              Para verificar si se entendió bien el pedido hace falta una referencia.</p>
          </details>
        {:else if info?.archive_work_unavailable === true || info?.archive_work !== undefined}
          <p class="muted" role="status">No se pudo verificar cuántos tramos completaron la revisión antes del borrado.</p>
        {/if}
        {#if channels}
          <details>
            <summary>Comparar canales de audio</summary>
            <p>Tramos con ambos canales en las salas con permiso · {channels.segments}.
              De {channels.frames} tramas, el detector del canal activo clasificó {channels.voice} con voz y {channels.background} de fondo.</p>
            <table aria-label="Mediciones de los dos canales de audio">
              <thead><tr><th scope="col">Medida</th><th scope="col">Canal 0</th><th scope="col">Canal 1</th></tr></thead>
              <tbody>
                <tr>
                  <th scope="row">Voz / fondo (dB)</th>
                  {#each channels.ratios as ratio}<td>{ratio === null ? '–' : decibels.format(ratio)}</td>{/each}
                </tr>
                <tr><th scope="row">Muestras saturadas</th>{#each channels.clipped as n}<td>{n}</td>{/each}</tr>
                <tr><th scope="row">Tramas en cero</th>{#each channels.zeros as n}<td>{n}</td>{/each}</tr>
              </tbody>
            </table>
            <p class="muted">Voz / fondo compara la potencia media de ambos grupos de tramas. El guion indica datos insuficientes.
              Para saber qué canal reconoce mejor los pedidos hay que comparar sus transcripciones.</p>
          </details>
        {/if}
      {/if}
    {/if}
  {:else if rehearsal}
    <p class="muted">El ensayo solo compara lecturas cuando está activa la revisión privada de pedidos y conversaciones.</p>
  {:else if compact}
    <p class="muted">
      {active ? 'Si hay visitas, pausá la revisión.' : 'La revisión se configura en Acceso y sistema.'}
      Los micrófonos y la memoria ambiental se controlan aparte.
    </p>
  {:else}
    <p>En las {count(info?.rooms)} salas se comparan pedidos de casa reconocidos con «Nexa».
      Si el nombre se reconoce como «Next up», solo se incluyen órdenes de encendido o apagado de luz con sala explícita y confirmación de Home Assistant.
      El audio se cifra en memoria de KZA. Se borra al pausar, reiniciar o cumplir {count(info?.max_hours)} horas.</p>
    {#if active}
      <div class="metrics">
        <div><strong>{count(info?.retained)} / {count(info?.capacity)}</strong><span>Pedidos guardados</span></div>
        <div><strong>{count(info?.compared)}</strong><span>Comparados dos veces</span></div>
        <div><strong>{count(info?.preferred_padding_ms)} ms</strong><span>{typeof info?.compared === 'number' && info.compared >= 4 ? 'Margen de segunda lectura' : 'Margen inicial'}</span></div>
      </div>
      <p class="muted">
        Coincidencias con la lectura original · {count(info?.matches_160)} con 160 ms y {count(info?.matches_320)} con 320 ms.
        Comparaciones incompletas · {count(info?.errors)}.
      </p>
      <p class="muted">
        Desde que se activó la revisión quedaron fuera
        {count(info?.skipped_unverified)} por inicio sin verificar y
        {count(info?.skipped_boundary)} por posible audio anterior al permiso.
        La orden se procesa por separado.
      </p>
    {/if}
    <p class="muted">La revisión activa permite una segunda lectura local de consultas de estado dudosas. Al pausar se detienen tanto la comparación como la segunda lectura.
      Si hay visitas, pausá la revisión. Los micrófonos y la memoria ambiental se controlan aparte.</p>
  {/if}
</div>

<style>
  .rehearsal { border: 1px solid currentColor; border-radius: .55rem; padding: .85rem; margin-bottom: .9rem }
  .rehearsal p { margin: .25rem 0 0; max-width: 65ch }
  .compact { margin: 0 0 1rem; border-left: 2px solid var(--line); padding-left: .85rem }
  .compact p { font-size: .88rem; margin: .42rem 0 0 }
  .pill:not(.active) { color: var(--muted) }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(7.5rem, 1fr)); gap: .9rem; margin: 1rem 0 }
  .metrics strong { display: block; font-size: 1.15rem; font-variant-numeric: tabular-nums }
  .metrics span { font-size: .84rem; color: var(--muted) }
  .comparisons { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 16rem), 1fr)); gap: 1rem; margin-block: 1rem }
  .comparisons h3 { font-size: .94rem; line-height: 1.4 }
  .comparisons dl { font-size: .9rem; font-variant-numeric: tabular-nums }
  .possible { text-wrap: balance }
  details { font-size: .9rem; margin-top: 1rem }
  summary { cursor: pointer; font-weight: 600 }
  table { width: 100%; border-collapse: collapse; font-size: .84rem; font-variant-numeric: tabular-nums; table-layout: fixed }
  th, td { border-bottom: 1px solid var(--line); padding-block: .45rem; overflow-wrap: anywhere; text-align: end }
  th:first-child { text-align: start; width: 43% }
  tbody th { font-weight: 400 }
</style>
