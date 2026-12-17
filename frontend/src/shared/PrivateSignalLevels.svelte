<script module lang="ts">
  import { timingWindows, type ClipLevels, type PrivateRow, type SignalReading } from '../lib/privateReview'

  const number = new Intl.NumberFormat('es-UY', { maximumFractionDigits: 4 })
  const db = new Intl.NumberFormat('es-UY', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
  const percent = new Intl.NumberFormat('es-UY', { style: 'percent', maximumFractionDigits: 4 })
  const bandLabels = [
    'Menos de 125 Hz', '125 a menos de 1.000 Hz', '1.000 a menos de 4.000 Hz', '4.000 a 8.000 Hz',
  ] as const
  const pairedRows = [
    ['blocks', 'Bloques completos'],
    ['both_quiet', 'Ambos tenues'],
    ['live_quiet_other_strong', 'Activo tenue y alternativo fuerte'],
    ['other_quiet_live_strong', 'Alternativo tenue y activo fuerte'],
    ['live_gap', 'En racha del activo'],
    ['other_gap', 'En racha del alternativo'],
  ] as const

  // A zero integer RMS can describe a weak, nonzero signal. Exact digital
  // silence requires a zero peak. Avoid displaying -0.0 below full scale.
  function dbfs(amplitude: number) {
    if (!amplitude) return '< ' + db.format(20 * Math.log10(1 / 32768))
    const level = 20 * Math.log10(amplitude / 32768)
    return level < 0 && level > -0.05 ? '> ' + db.format(-0.1) : db.format(level)
  }

  function signalView(label: string, reading: SignalReading) {
    return { label, levels: reading.levels, voice: reading.trial_voice }
  }

  function signs(l: ClipLevels) {
    if (!l.peak_abs) return ''
    const notes = []
    if (l.rails) notes.push('Toca un extremo digital')
    else if (l.near_full) notes.push('Alcanza el 99 % de la escala')
    if (l.zero_run >= 1280) notes.push(number.format(l.zero_run / 16) + ' ms seguidos en cero')
    if (l.repeat_frames) notes.push(l.repeat_frames === 1 ? '1 bloque repetido' : l.repeat_frames + ' bloques repetidos')
    return notes.join(' · ')
  }

</script>

<script lang="ts">
  let { trials, active }: {
    trials: NonNullable<PrivateRow['signal_trials']>
    active: 0 | 1 | undefined
  } = $props()
  let open = $state(false)
  let bandsOpen = $state(false)
  let voiceOpen = $state(false)
  let windowsOpen = $state(false)
  let pairedOpen = $state(false)
  const paired = $derived(trials.other_neutral?.paired_windows)
  const timing = $derived(trials.other_neutral?.channel_timing)
  const views = $derived([
    signalView(active === undefined ? 'Canal activo' : 'Canal ' + active + ' activo', trials.neutral),
    ...(trials.other_neutral && active !== undefined
      ? [signalView('Canal ' + (1 - active) + ' alternativo', trials.other_neutral)] : []),
    signalView('Pico objetivo 75 %', trials.peak),
    signalView('Pasaaltos 100 Hz + pico', trials.hp100),
  ])
  const measured = $derived(views.flatMap(({ label, levels }) => levels ? [{ label, levels }] : []))
  const withBands = $derived(measured.filter(view => view.levels.bands).length)
  const withVoice = $derived(views.filter(view => view.voice).length)
  const hasBounds = $derived(views.some(view => view.voice?.bounds))
  const windowed = $derived(measured.filter(view => view.levels.windows).length)
</script>

{#snippet count(n: number, samples: number)}
  {number.format(n)} · {percent.format(n / samples)}
{/snippet}

{#snippet span(blocks: number, blockMs = 20)}
  {number.format(blocks * blockMs)} ms · {blocks === 1 ? '1 bloque' : number.format(blocks) + ' bloques'}
{/snippet}

{#snippet frame(index: number)}
  {number.format((index - 1) * 80)}–{number.format(index * 80)} ms
{/snippet}

{#snippet edges(label: string, first: number, last: number)}
  <div class="voice-bounds">
    <dt>{label}</dt>
    <dd>
      {#if first === 0}
        Sin bloques positivos
      {:else if first === last}
        Único · {@render frame(first)}
      {:else}
        <span>Primero · {@render frame(first)}</span>
        <span>Último · {@render frame(last)}</span>
      {/if}
    </dd>
  </div>
{/snippet}

{#if measured.length}
  <details class="signal-levels" bind:open ontoggle={event => {
    if (!event.currentTarget.open) {
      bandsOpen = false
      voiceOpen = false
      windowsOpen = false
      pairedOpen = false
    }
  }}>
    <summary>Niveles del recorte · {measured.length} de {views.length} variantes</summary>
    {#if open}
      {@const samples = measured[0]!.levels.samples}
      <table>
        <caption>Señal antes de transcribir · {number.format(samples / 16)} ms · {number.format(samples)} muestras por variante</caption>
        <thead><tr><th scope="col">Señal</th><th scope="col">RMS (dBFS)</th><th scope="col">Pico (dBFS)</th></tr></thead>
        <tbody>
          {#each views as view}
            <tr>
              <th scope="row">{view.label}</th>
              {#if !view.levels}
                <td colspan="2" class="muted">Sin medición</td>
              {:else if !view.levels.peak_abs}
                <td colspan="2"><strong>Cero digital</strong></td>
              {:else}
                <td>{dbfs(view.levels.rms_floor)}</td>
                <td>{dbfs(view.levels.peak_abs)}</td>
              {/if}
            </tr>
          {/each}
        </tbody>
      </table>
      <p class="muted">El nivel eficaz (RMS) estima la amplitud de todo el recorte. El pico es el máximo instantáneo.
        Cuanto más cerca de 0 dBFS, mayor es la amplitud.</p>
      {#each measured as view}
        {@const note = signs(view.levels)}
        {#if note}
          <p class="note"><strong>{view.label}</strong> · {note}</p>
        {/if}
      {/each}
      {#if withBands}
        <details class="technical signal-bands" bind:open={bandsOpen}>
          <summary>Energía por banda de frecuencia · {withBands} de {views.length} variantes</summary>
          {#if bandsOpen}
            <p>Compará el mismo recorte antes de transcribir. Cada variante reparte el 100 % de su energía
              entre las cuatro bandas. Para comparar la amplitud, mirá el RMS y el pico.</p>
            <div class="grid">
              {#each views as view}
                <div class="measure">
                  <strong>{view.label}</strong>
                  {#if view.levels?.bands}
                    <dl aria-label={view.label}>
                      {#each view.levels.bands as share, i}
                        <div>
                          <dt>{bandLabels[i]}</dt>
                          <dd>
                            <svg aria-hidden="true" viewBox="0 0 100 4" preserveAspectRatio="none">
                              <rect width={share} height="4" />
                            </svg>
                            {share} %
                          </dd>
                        </div>
                      {/each}
                    </dl>
                    {#if !view.levels.rms_floor}<p>Señal muy tenue · RMS inferior a −90,3 dBFS.</p>{/if}
                  {:else if view.levels?.peak_abs === 0}
                    <p>Cero digital · Sin energía para repartir</p>
                  {:else}
                    <p class="muted">Sin medición por banda</p>
                  {/if}
                </div>
              {/each}
            </div>
            <p class="muted">En señales muy tenues, cambios mínimos pueden alterar mucho los porcentajes.
              El reparto por sí solo no indica si hay voz ni qué ajuste funciona mejor.</p>
          {/if}
        </details>
      {/if}
      {#if withVoice}
        <details class="technical trial-voice" bind:open={voiceOpen}>
          <summary>Detección de voz · {withVoice} de {views.length} variantes</summary>
          {#if voiceOpen}
            <p>Se analizan bloques completos de 80 ms en cada variante.
              {#if samples % 1280}Se excluye el tramo final de {number.format((samples % 1280) / 16)} ms.{/if}
              Silero marca voz a partir de una puntuación de 0,5. Entre esos bloques se cuentan los que también alcanzan
              un nivel eficaz (RMS) de 0,006 de la escala completa (unos −44,4 dBFS).</p>
            {#if hasBounds}
              <p>Los tiempos se miden desde el inicio del recorte. Cada bloque incluye el instante inicial y excluye el final.
                Puede haber pausas entre el primero y el último. Estos límites no confirman que se haya cortado la voz.</p>
            {/if}
            <div class="grid">
              {#each views as view}
                {@const v = view.voice}
                <div class="measure">
                  <strong>{view.label}</strong>
                  {#if v}
                    <dl>
                      <div><dt>Voz según Silero</dt><dd>{v.voiced} de {v.frames}</dd></div>
                      <div><dt>De ellos, con RMS ≥ 0,006</dt><dd>{v.strong}</dd></div>
                      <div><dt>Racha máxima con voz y nivel</dt><dd>{@render span(v.longest, 80)}</dd></div>
                      {#if v.bounds}
                        {@render edges('Límites de voz', v.bounds.first, v.bounds.last)}
                        {@render edges('Límites de voz y nivel', v.bounds.first_strong, v.bounds.last_strong)}
                      {/if}
                    </dl>
                    {#if hasBounds && !v.bounds}<p class="muted">Sin posiciones registradas</p>{/if}
                  {:else}
                    <p class="muted">Sin medición de voz</p>
                  {/if}
                </div>
              {/each}
            </div>
            <p class="muted">La racha cuenta bloques seguidos que cumplen ambas condiciones.
              Estos datos no identifican palabras ni confirman un pedido.</p>
          {/if}
        </details>
      {/if}
      {#if windowed}
        <details class="technical windows" bind:open={windowsOpen}>
          <summary>Bloques de 20 ms · {windowed} de {views.length} variantes</summary>
          {#if windowsOpen}
            {@const blocks = Math.floor(samples / 320)}
            {#if !blocks}
              <p>El recorte dura menos de 20 ms. No hay bloques completos para comparar.</p>
            {:else}
              <p>Cada porcentaje usa {blocks === 1 ? '1 bloque completo' : number.format(blocks) + ' bloques completos'} de esa variante.
                {#if samples % 320}Se excluye el tramo final de {number.format((samples % 320) / 16)} ms.{/if}
                Los ajustes de pico y pasaaltos se aplican al canal activo.</p>
              <div class="grid">
                {#each views as view}
                  {@const w = view.levels?.windows}
                  <div class="measure">
                    <strong>{view.label}</strong>
                    {#if w}
                      <dl>
                        <div><dt>Bloques tenues</dt><dd>{@render count(w.quiet, w.blocks)}</dd></div>
                        <div><dt>Bloques fuertes</dt><dd>{@render count(w.strong, w.blocks)}</dd></div>
                        <div><dt>Cerca del límite</dt><dd>{@render count(w.near_full, w.blocks)}</dd></div>
                        <div><dt>Rachas internas</dt><dd>{number.format(w.gap_runs)}</dd></div>
                        <div><dt>Tiempo en rachas</dt><dd>{@render span(w.gap_blocks)}</dd></div>
                        <div><dt>Racha más larga</dt><dd>{@render span(w.max_gap)}</dd></div>
                      </dl>
                    {:else}
                      <p class="muted">Sin medición por bloques</p>
                    {/if}
                  </div>
                {/each}
              </div>
              <p>El nivel eficaz de un bloque tenue llega hasta unos −60,2 dBFS y el de uno fuerte parte de unos −36,1 dBFS.
                Un bloque cuenta cerca del límite si alguna muestra alcanza el 99 % de la escala.</p>
              <p>Una racha interna reúne bloques tenues seguidos con un bloque fuerte justo antes y otro justo después.
                Un nivel intermedio interrumpe la racha. Una pausa natural o la reducción de ruido también pueden producirla.</p>
              <p class="muted">Incluso con cero rachas pueden pasar inadvertidas variaciones breves o débiles.
                Los recuentos por variante no indican si ocurrieron al mismo tiempo en ambos canales, ni permiten identificar palabras,
                personas o fallas de USB.</p>
            {/if}
          {/if}
        </details>
      {/if}
      {#if paired && active !== undefined}
        <details class="technical paired-windows" bind:open={pairedOpen}>
          <summary>Los dos canales al mismo tiempo</summary>
          {#if pairedOpen}
            <table>
              <caption>Bloques de 20 ms del canal {active} activo y el canal {1 - active} alternativo</caption>
              <thead><tr><th scope="col">Bloques</th><th scope="col">Desde el inicio</th><th scope="col">Desde los 10 ms</th></tr></thead>
              <tbody>
                {#each pairedRows as [key, label]}
                  <tr>
                    <th scope="row">{label}</th>
                    <td>{number.format(paired.aligned[key])}</td>
                    <td>{number.format(paired.shifted[key])}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
            <p>Leé las columnas por separado. Sumarlas contaría dos veces el mismo audio.</p>
            <p class="muted">Las dos últimas filas cuentan bloques tenues entre tramos fuertes del mismo canal.
              El otro canal se mantiene fuerte durante 100 ms y ambos tienen niveles similares en al menos un borde.
              El ruido y el procesamiento pueden influir. Un cero tampoco garantiza continuidad.
              Una caída de 20 ms puede quedar repartida entre bloques y pasar inadvertida en ambas columnas.</p>
            {#if timing}
              {@const comparison = timing.contrast}
              {@const nearLimit = trials.neutral.levels?.near_full || trials.other_neutral?.levels?.near_full}
              <div class="channel-timing">
                <strong>Desfase entre canales</strong>
                {#if comparison}
                  {@const delay = comparison.ticks_10ms * 10}
                  {#if delay === 0}
                    <p>Desfase estimado de 0 ms. Los cambios de nivel coinciden con una resolución de 10 ms.</p>
                  {:else}
                    <p>Los cambios de nivel del canal {1 - active} alternativo aparecen unos
                      <strong>{Math.abs(delay)} ms {delay > 0 ? 'después' : 'antes'}</strong> que en el canal {active} activo.</p>
                  {/if}
                  <table>
                    <caption>Ventanas con un canal tenue y el otro fuerte</caption>
                    <thead><tr><th scope="col">Canal tenue</th><th scope="col">Sin alinear</th><th scope="col">Al alinear</th></tr></thead>
                    <tbody>
                      <tr><th scope="row">{active} · Activo</th>
                        <td>{comparison.live_zero}</td><td>{comparison.live_corrected}</td></tr>
                      <tr><th scope="row">{1 - active} · Alternativo</th>
                        <td>{comparison.other_zero}</td><td>{comparison.other_corrected}</td></tr>
                    </tbody>
                  </table>
                  <p>Ambas columnas comparan el mismo tramo central en {timingWindows(paired)} ventanas de 20 ms.
                    Se inicia una cada 10 ms. Como se superponen, los recuentos no miden duración.</p>
                {:else}
                  <p>No se pudo estimar el desfase.
                    {#if samples < 38400}
                      El recorte dura menos de 2,4 s.
                    {:else if nearLimit}
                      Alguna muestra alcanzó el 99 % de la escala.
                    {:else if timing.confident_halves === 2}
                      Las dos mitades dieron estimaciones distintas.
                    {:else}
                      Hacen falta dos mitades con estimaciones coincidentes.
                    {/if}
                  </p>
                {/if}
                {#if samples >= 38400 && !nearLimit}
                  <p class="muted">Mitades con cambios de nivel similares sin ajustar el tiempo · {timing.strong_at_zero} de 2.
                    Mitades con una estimación firme · {timing.confident_halves} de 2.</p>
                {/if}
                <p class="muted">El ruido también puede producir coincidencias. Estos datos no confirman que se hayan perdido palabras.</p>
              </div>
            {:else}
              <p class="muted timing-absent">Este registro no incluye medición de desfase.</p>
            {/if}
          {/if}
        </details>
      {/if}
      <details class="technical">
        <summary>Ceros, repeticiones y límites</summary>
        <p>Los porcentajes usan todas las muestras de cada variante. Para calcular los dBFS de RMS y de componente
          continua se toma la parte entera de la amplitud. Una repetición es un bloque de 80 ms
          idéntico al anterior con alguna muestra distinta de cero. Un tono estable también puede repetir bloques.</p>
        <div class="grid">
          {#each measured as view}
            {@const l = view.levels}
            <div class="measure">
              <strong>{view.label}</strong>
              <dl>
                <div><dt>Pico absoluto (S16)</dt><dd>{number.format(l.peak_abs)}</dd></div>
                <div><dt>Componente continua</dt><dd>{l.peak_abs ? dbfs(l.bias_abs) + ' dBFS' : 'Cero digital'}</dd></div>
                <div><dt>Muestras en cero</dt><dd>{@render count(l.zeros, samples)}</dd></div>
                <div><dt>Mayor serie en cero</dt><dd>{number.format(l.zero_run / 16)} ms</dd></div>
                <div><dt>Bloques repetidos</dt><dd>{number.format(l.repeat_frames)}</dd></div>
                <div><dt>Al menos 99 % de escala</dt><dd>{@render count(l.near_full, samples)}</dd></div>
                <div><dt>Extremos exactos</dt><dd>{@render count(l.rails, samples)}</dd></div>
                <div><dt>Al límite con ×2</dt><dd>{@render count(l.x2_limit, samples)}</dd></div>
                <div><dt>Al límite con ×4</dt><dd>{@render count(l.x4_limit, samples)}</dd></div>
              </dl>
            </div>
          {/each}
        </div>
        <p class="muted">Los extremos exactos son −32.768 y +32.767. Un pico en esos valores no confirma que el micrófono se haya saturado.
          Las filas ×2 y ×4 estiman cuántas muestras alcanzarían o superarían el límite digital al multiplicar la amplitud
          sin control automático de ganancia ni limitador. Estas estimaciones no cambian la ganancia.</p>
      </details>
    {/if}
  </details>
{/if}

<style>
  .signal-levels { min-inline-size: 0; overflow-wrap: anywhere }
  summary { cursor: pointer; padding-block: .5rem; min-block-size: 2.5rem }
  p, caption { font-size: .86rem; margin-block: .45rem; text-align: start }
  table, .measure { font-size: .86rem; font-variant-numeric: tabular-nums }
  table { inline-size: 100%; border-collapse: collapse; table-layout: fixed }
  th, td { padding: .4rem .15rem; text-align: end; border-bottom: 1px solid var(--line) }
  th:first-child { inline-size: 42%; text-align: start }
  tbody th { font-weight: 500 }
  .note, .measure, .channel-timing { background: var(--raised); border-radius: .4rem; padding: .5rem .65rem }
  .channel-timing { margin-block: .6rem; font-size: .9rem }
  .technical { margin-block: .25rem }
  .technical > summary { color: var(--accent); font-size: .9rem }
  .measure { min-inline-size: 0 }
  .measure strong { display: block; margin-bottom: .4rem }
  dl div { flex-wrap: wrap; row-gap: .1rem }
  dd { margin-inline-start: auto }
  .signal-bands dd { display: flex; align-items: center; gap: .5rem; min-inline-size: 0 }
  .signal-bands svg { inline-size: 3rem; block-size: .35rem; background: var(--line); fill: var(--accent) }
  .voice-bounds dd { text-align: end; min-inline-size: 0 }
  .voice-bounds span { display: block }
</style>
