<script lang="ts">
  import { flushSync } from 'svelte'
  import { signalGuide, type SignalRoute } from '../lib/privateSignalGuide'
  import type { WordSlot } from '../lib/privateWords'
  import PrivateWords from './PrivateWords.svelte'
  import PrivateSignalLevels from './PrivateSignalLevels.svelte'
  import PrivateSignalPairs from './PrivateSignalPairs.svelte'
  import { primaryReference, type SignalSection } from '../lib/privateSignalPairs'
  import { describeGuess, describeMissing, describeMissingSignal, describeOrigin, describePrimary, simulatedOutcome,
    voiceLabel, type PrivatePage, type PrivateRow, type QualityCode, type Replay, type SignalSlot } from '../lib/privateReview'

  let { page, busy, load, close }: {
    page: PrivatePage; busy: boolean; load: (before: number) => void; close: () => void
  } = $props()
  const score = new Intl.NumberFormat('es-UY', { minimumFractionDigits: 3, maximumFractionDigits: 3 })
  const threshold = new Intl.NumberFormat('es-UY', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
  const decibels = new Intl.NumberFormat('es-UY', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
  const percentage = new Intl.NumberFormat('es-UY', { style: 'percent', maximumFractionDigits: 4 })
  // Match the detector's single-precision comparison before display rounding.
  const probeReference = Math.fround(0.90)
  const rateReference = Math.fround(0.55)
  const phrases = {
    1: 'Encendido de la luz', 2: 'Apagado de la luz', 3: 'Encendido del escritorio', 4: 'Apagado del escritorio',
  }
  const massFloor = { 1: '0,0001', 2: '0,01', 3: '0,1' }
  type Timing = { frame: number; duration: number }
  const adjustments = [
    ['peak', 'Pico objetivo del 75 %'],
    ['hp100', 'Filtro pasaaltos de 100 Hz + ajuste de pico'],
  ] as const
  function sameText(row: PrivateRow, text: string | null) {
    if (!text) return
    if (text === row.signal_trials?.neutral.text) return 'Mismo texto que el canal activo sin ajustes.'
    if (text === row.text) return 'Mismo texto que la lectura original.'
    if (text === row.alternative) return 'Mismo texto que la segunda lectura.'
    if (text === row.evaluation.text) return 'Mismo texto que la tercera lectura.'
    if (text === row.signal_trials?.peak.text) return 'Mismo texto que el ajuste de pico.'
    if (text === row.signal_trials?.hp100.text) return 'Mismo texto que el filtro pasaaltos.'
  }
  function peak(value: number, end: number, reference: number, approximate: boolean) {
    if (value === 0) return 'Sin pico'
    const rounded = score.format(value)
    const label = value < 0.001 ? 'Menos de 0,001'
      : value < reference && rounded === score.format(reference) ? 'Menos de ' + rounded : rounded
    return label + (approximate ? ' a unos ' : ' a los ') + Math.round(end) + ' ms'
  }
  const time = new Intl.DateTimeFormat('es-UY', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false })
  // Keep lexical checks and hypothetical outcomes inside the expanded
  // crop only. Even a page with identical row numbers gets fresh panels.
  class TrialPanel {
    open = $state(false)
    phraseOpen = $state(false)
    capOpen = $state(false)
  }
  const groups = $derived.by(() => {
    const seen = new Set<number>()
    return page.rows.map(row => {
      const first = row.session !== null && !seen.has(row.session)
      if (row.session !== null) seen.add(row.session)
      return { row, first, trials: new TrialPanel() }
    })
  })
  let review: HTMLElement
  let jumpSource: SignalSection = 'signal'
  const routes = $derived(signalGuide(page.rows))
  const paths = ['requests', 'recovered', 'follow_up', 'ambient'] as const
  const sides = ['liveQuiet', 'otherQuiet'] as const
  const labels = {
    requests: 'Pedidos y audios incompletos', ambient: 'Conversaciones',
    recovered: 'Capturas recuperadas', follow_up: 'Seguimientos',
    liveQuiet: 'Activo tenue', otherQuiet: 'Alternativo tenue',
  }
  const comparisons = [
    ['both', 'Tenue en ambas cuadrículas'], ['alignedOnly', 'Tenue solo en la de 0 ms'],
    ['shiftedOnly', 'Tenue solo en la de 10 ms'], ['nearFull', 'Pico ≥ 99 % de la escala'],
  ] as const
  let guideOpen = $state(false)
  let cursor = $state<{ route: SignalRoute; index: number }>()
  const step = $derived(cursor && routes[cursor.route][cursor.index])
  $effect.pre(() => {
    // Positions and open comparisons belong to exactly one private page.
    void page
    guideOpen = false
    cursor = undefined
    jumpSource = 'signal'
  })
  function visit(route: SignalRoute, index: number) {
    if (!routes[route][index]) return
    flushSync(() => { cursor = { route, index } })
    focusStep()
  }
  function focusStep() {
    review.querySelector<HTMLElement>('.signal-step > p')?.focus()
  }
  function finish() {
    cursor = undefined
    const guide = review.querySelector<HTMLDetailsElement>('.signal-guide')
    if (guide) {
      guide.open = false
      guide.querySelector('summary')?.focus()
    }
  }
  function jump(position: number, source: SignalSection) {
    cursor = undefined
    const article = review.querySelectorAll(':scope > article')[position]
    const detail = article?.querySelector<HTMLDetailsElement>('.signal-trials')
    if (detail) {
      jumpSource = source
      detail.open = true
      detail.querySelector('summary')?.focus()
    }
  }
  function returnToPairs(event: KeyboardEvent) {
    if (event.key !== 'Escape') return
    if (step) return focusStep()
    const active = review.querySelector<HTMLElement>('.signal-pairs[open] > summary')
    const text = review.querySelector<HTMLElement>('.text-pairs[open] > summary')
    const ambient = review.querySelector<HTMLElement>('.ambient-signals[open] > summary')
    const origin = { signal: active, text, ambient }[jumpSource]
    const target = origin ?? active ?? text ?? ambient
    target?.focus()
  }
</script>

{#snippet missing(fallback: string, quality?: QualityCode)}
  {#if quality}
    <small class="quality-note">
      <strong>Rechazo de calidad</strong>
      {#if quality === 8}
        El formato o la preparación de la lectura impidieron evaluar las puntuaciones.
      {:else}
        <span class="muted">Medidas fuera del intervalo indicado</span>
        {#if quality & 1}<span>Probabilidad de ausencia de voz · 0 a 0,7</span>{/if}
        {#if quality & 2}<span>Confianza media en escala logarítmica · −1,1 a 0</span>{/if}
        {#if quality & 4}<span>Compresión del texto · 0,1 a 2,4</span>{/if}
        {#if quality & 1}<span class="muted">La estimación del motor no confirma que faltara voz.</span>{/if}
      {/if}
    </small>
  {:else}
    <small class="muted">{fallback}</small>
  {/if}
{/snippet}

{#snippet simulation(row: PrivateRow, slot: WordSlot)}
  {#if row.evaluation.origin === 'direct'}
    {@const outcome = simulatedOutcome(row, slot)}
    {#if outcome}
      <small class="outcome"><strong>Casa ficticia</strong>{outcome}</small>
    {:else}
      <small class="muted">Sin simulación para esta lectura.</small>
    {/if}
  {/if}
{/snippet}

{#snippet signal(entry: typeof groups[number], slot: SignalSlot, label: string)}
  {@const row = entry.row}
  {@const trial = row.signal_trials?.[slot]}
  {#if trial}
    <div>
      <dt><strong>{label}</strong></dt>
      <dd>
        {#if trial.status === 'done'}
          {@const repeated = slot === 'other_neutral' ? sameText(row, trial.text) : undefined}
          <p dir="auto">{repeated ?? trial.text}</p>
          <small class="muted">{describeGuess(trial.guess)}</small>
          {#if entry.trials.open}{@render simulation(row, slot)}{/if}
        {:else}
          {@render missing(describeMissingSignal(trial), trial.status === 'unavailable' ? trial.quality : undefined)}
        {/if}{#if trial.replay}
          {@render detectorPair(trial.replay, true)}
        {/if}
      </dd>
    </div>
  {/if}
{/snippet}

{#snippet levels(label: string, values: readonly (number | null)[], frames: number)}
  <tr>
    <th scope="row">{label} RMS (dBFS)</th>
    {#each values as db}
      <td>{db !== null ? decibels.format(db || 0) : frames ? 'Cero digital' : 'Sin tramas'}</td>
    {/each}
  </tr>
{/snippet}

{#snippet detector(title: string, raw: number, end: number, reference: number, compact: boolean,
  timing?: Timing)}
  {@const value = Math.fround(raw)}
  <div class="detector">
    <strong>{title}</strong>
    <span>{peak(value, end, reference, !!timing)}</span>
    {#if timing && value > 0}
      <span class="muted">Bloque {timing.frame}{#if end > timing.duration} · Termina en el silencio añadido{/if}</span>
    {/if}
    <span>{value >= reference ? 'Alcanza' : 'No alcanza'}{compact ? ' ' : ' la referencia de '}{threshold.format(reference)}</span>
  </div>
{/snippet}

{#snippet detectorPair(r: Replay, compact: boolean)}
  <div class="detectors" class:compact>
    {@render detector(compact ? 'OWW' : 'Máximo del detector principal · OWW',
      r.primary_peak, r.primary_ms, primaryReference, compact)}
    {@render detector(compact ? 'P12' : 'Máximo del candidato P12',
      r.probe_peak, r.probe_ms, probeReference, compact)}
  </div>
{/snippet}

{#snippet replayNote()}
  <p class="muted replay-note">OWW (principal) y P12 (experimental) se reinician en silencio.
    La prueba agrega 800 ms de silencio final. El tiempo marca el fin del primer bloque de 80 ms con el máximo.
    El primer cruce puede ser anterior. Cada escala se compara con referencias fijas de laboratorio antes de redondear.
    Alcanzarlas no demuestra que Nexa se activó en vivo ni autoriza pedidos.</p>
{/snippet}

{#snippet reading(row: PrivateRow, slot: 'first' | 'second' | 'third', title: string, value: string | null, changed: boolean, empty: string)}
  {@const guess = row.evaluation[slot]}
  <div class="reading">
    <strong>{title}</strong>
    {#if value !== null && guess}
      <p dir="auto">{value}</p>
      <small class="muted">{describeGuess(guess)}</small>
      {#if changed}<small class="change">Difiere de la original</small>{/if}
      {@render simulation(row, slot)}
    {:else}
      {@render missing(empty, slot === 'second' ? row.evaluation.second_quality
        : slot === 'third' ? row.evaluation.third_quality : undefined)}
    {/if}
  </div>
{/snippet}

<section aria-label="Transcripciones privadas" class="review-text" bind:this={review}>
  <div class="heading-row">
    <h4>Transcripciones privadas</h4>
    <button onclick={close}>Ocultar transcripciones</button>
  </div>
  <p class="muted">Las voces se numeran desde 1 en cada charla. El ruido puede separar una misma voz o dejarla sin asignar.</p>
  <p class="muted">En una captura directa, la casa ficticia evalúa las tres lecturas principales por separado.
    En cada una, la gramática debe reconocer «Nexa» al inicio.
    Para un pedido local como «prendé la luz», la gramática puede usar la sala de la captura si el origen es claro.
    La simulación no verifica permisos, no predice la admisión, no ejecuta pedidos ni confirma cambios reales.
    Un pedido admitido también puede fallar.</p>
  <div class="button-row">
    {#if page.older}<button disabled={busy} onclick={() => load(page.older)}>Ver tramos anteriores</button>{/if}
    <button disabled={busy} onclick={() => load(0)}>Ver los más recientes</button>
  </div>
  {#key page}
    {@const stats = routes.comparison}
    {@const canVisit = paths.some(path => routes[path].length > 0)}
    {#if canVisit || stats.measured}
      <details class="signal-guide" ontoggle={event => {
        guideOpen = event.currentTarget.open
        if (!guideOpen) cursor = undefined
      }}>
        <summary>{canVisit ? 'Recorrer indicios de señal de esta página' : 'Comparar canales de esta página'}</summary>
        {#if canVisit}
          <p>Cada recorrido visita los tramos señalados una vez, en el orden de la página.
            Revisá los canales, los niveles sin ajustes y el ensayo OWW cuando estén disponibles.</p>
          <div class="button-row">
            {#each paths as path}
              {@const total = routes[path].length}
              {#if total}
                <button type="button" onclick={() => visit(path, 0)}>{labels[path]} · {total} {total === 1 ? 'tramo' : 'tramos'}</button>
              {/if}
            {/each}
          </div>
        {/if}
        <p class="muted">Se comparan solo los datos disponibles. Un indicio por sí solo no confirma una falla, una voz ni una activación.</p>
        {#if guideOpen && stats.measured}
          <div class="paired-guide">
            <p>Se cuenta el recorte si un canal está tenue y el otro fuerte en el mismo bloque de 20 ms.
              Las cuadrículas empiezan a los 0 y 10 ms. Pueden marcar momentos distintos del mismo recorte.</p>
            <table>
              <caption>Recortes de pedidos con ambos canales medidos · {stats.measured}</caption>
              <thead><tr><th scope="col">Recortes</th><th scope="col">Activo</th><th scope="col">Alternativo</th></tr></thead>
              <tbody>
                {#each comparisons as [field, label]}
                  <tr><th scope="row">{label}</th>{#each sides as side}<td>{stats[side][field]}</td>{/each}</tr>
                {/each}
              </tbody>
            </table>
            <p class="muted">Los picos se cuentan por separado. Un recorte puede figurar en ambas columnas.
              La tabla usa todo el recorte sin ajustar el desfase.</p>
            <p>Desfase · 0 ms en {stats.atZero} · distinto de cero en {stats.nonzero}
              · sin estimación en {stats.abstained} · sin datos en {stats.missing}</p>
            <div class="button-row">
              {#each sides as side}
                {@const total = routes[side].length}
                {#if total}
                  <button type="button" onclick={() => visit(side, 0)}>{labels[side]} · {total} {total === 1 ? 'recorte' : 'recortes'}</button>
                {/if}
              {/each}
            </div>
          </div>
        {/if}
      </details>
    {/if}
    <PrivateSignalPairs rows={page.rows} {jump} />
  {/key}
  {#each groups as entry, position (entry)}
    {@const row = entry.row}
    {@const evaluation = row.evaluation}
    {@const turnSignals = (row.kind === 'recovered' || row.kind === 'follow_up') && !!row.signal_trials}
    {@const precise = row.kind === 'incomplete' || (row.kind === 'conversation' && !!row.signal_trials) || turnSignals}
    {#if entry.first}
      <h5>{row.session === row.index ? 'Inicio de charla' : 'Charla en curso'} · {time.format(row.at)}</h5>
    {/if}
    {#if cursor && step?.position === position}
      {@const route = cursor.route}
      {@const index = cursor.index}
      {@const total = routes[route].length}
      <div class="signal-step">
        <p tabindex="-1">
          <strong>Tramo {position + 1} · {labels[route]} · {index + 1} de {total}</strong>
          {#each step.notes as note}
            <span>{note}</span>
          {/each}
        </p>
        <div class="button-row">
          {#if total > 1}
            <button type="button" disabled={index === 0} onclick={() => visit(route, index - 1)}>Anterior</button>
            <button type="button" disabled={index + 1 === total} onclick={() => visit(route, index + 1)}>Siguiente</button>
          {/if}
          <button type="button" onclick={finish}>Terminar recorrido</button>
        </div>
      </div>
    {/if}
    <article class:attempt={row.kind !== 'conversation'}>
      <header>
        <strong>{voiceLabel(row)}</strong>
        <time datetime={new Date(row.at).toISOString()}>{turnSignals ? 'Registro · ' : ''}{time.format(row.at)}</time>
        <span>{turnSignals ? 'Duración · ' : ''}{(row.duration / 1000).toLocaleString('es-UY', { maximumFractionDigits: precise ? 2 : 1 })} s</span>
        <span class="muted">{describeOrigin(row)}</span>
        {#if row.kind === 'incomplete'}
          <span class="pill">Solo revisión privada</span>
        {:else if evaluation.primary_status}
          <span class="pill">Ensayo · Sin ejecución</span>
        {:else if row.kind !== 'conversation'}
          <span class="pill">{row.admitted === null ? 'Sin decisión' : row.admitted ? 'Admitido' : 'Descartado'}</span>
        {:else if row.interrupted}
          <span>Sin continuidad verificada</span>
        {:else if row.continues}
          <span>Continuación</span>
        {/if}
      </header>
      {#if row.kind === 'incomplete'}
        <p class="notice"><strong>No se envió a ejecución.</strong>
          El detector de actividad de voz (VAD) registró {evaluation.vad_voice_ms} ms de voz en este tramo.</p>
        {#if evaluation.cap_levels}
          {@const cap = evaluation.cap_levels}
          <details class="cap-levels" bind:open={entry.trials.capOpen}>
            <summary>Nivel de todo el recorte</summary>
            {#if entry.trials.capOpen}
              <dl>
                {#each [cap.ch0_dbfs, cap.ch1_dbfs] as db, channel}
                  <div>
                    <dt>Canal {channel}{#if channel === cap.live}{' · '}<strong>activo</strong>{/if}</dt>
                    <dd>{db === null ? 'cero digital' : db + ' dBFS'}</dd>
                  </div>
                {/each}
              </dl>
              <p class="muted replay-note">Ambos niveles incluyen los últimos 40 ms.
                Esta medición no confirma que haya voz, no compara transcripciones ni cambia el canal activo.</p>
            {/if}
          </details>
        {/if}
      {:else if evaluation.possible_miss}
        <p class="notice"><strong>Posible activación perdida.</strong> Se leyó «Nexa» al inicio sin un intento simultáneo
          en ninguna sala. Puede ser una mención durante la charla.</p>
      {/if}
      {#if row.channels}
        {@const pair = row.channels}
        <details>
          <summary>Comparar canales de este tramo · Canal {pair.live_channel} activo</summary>
          <p>El detector de actividad de voz (VAD) del canal activo clasificó para ambos canales
            {pair.frames} tramas de 80 ms · {pair.voice_frames} con voz,
            {pair.background_frames} de fondo y {pair.frames - pair.voice_frames - pair.background_frames} intermedias.</p>
          <table aria-label="Mediciones de los dos canales en este tramo">
            <thead><tr><th scope="col">Medida</th><th scope="col">Canal 0</th><th scope="col">Canal 1</th></tr></thead>
            <tbody>
              <tr>
                <th scope="row">Voz / fondo (dB)</th>
                {#each pair.power_ratio_db as db}<td>{db === null ? '–' : decibels.format(db)}</td>{/each}
              </tr>
              {#if pair.levels_dbfs}
                {@render levels('Voz', pair.levels_dbfs.voice, pair.voice_frames)}
                {@render levels('Fondo', pair.levels_dbfs.background, pair.background_frames)}
              {/if}
              <tr><th scope="row">Muestras cerca del límite (≥ 99 %)</th>{#each pair.clipped_samples as n}<td>{n}</td>{/each}</tr>
              <tr>
                <th scope="row">Porcentaje cerca del límite</th>
                {#each pair.clipped_samples as n}<td>{percentage.format(n / (pair.frames * 1280))}</td>{/each}
              </tr>
              <tr><th scope="row">Tramas en cero digital</th>{#each pair.zero_frames as n}<td>{n}</td>{/each}</tr>
            </tbody>
          </table>
          <p class="muted">Voz / fondo compara la potencia media de las tramas con voz y las de fondo.
            El guion indica datos insuficientes. En cero digital todas las muestras valen cero.
            {#if pair.levels_dbfs}Los niveles RMS se expresan en dBFS, con 0 como máximo de escala.{/if}</p>
          <p class="muted">El porcentaje se calcula sobre todas las muestras de cada canal.
            Alcanzar el 99 % de escala no confirma saturación. Estos datos por sí solos no indican qué canal reconoce mejor.</p>
        </details>
      {/if}
      {#if evaluation.replay}
        <details>
          <summary>Detección de «Nexa» en el mismo recorte</summary>
          {@render detectorPair(evaluation.replay, false)}
          {#if evaluation.rate_replay}
            {@const rates = evaluation.rate_replay}
            <p class="muted replay-note">OWW también mide el recorte alargado un 10 % y un 20 %.
              Cada prueba cuenta sus propios bloques. El tiempo se estima sobre el recorte original.</p>
            <div class="detectors rate-replay">
              {@render detector('OWW · duración ×1,1', rates.peak_11, rates.frame_11 * 800 / 11, rateReference,
                false, { frame: rates.frame_11, duration: row.duration })}
              {@render detector('OWW · duración ×1,2', rates.peak_12, rates.frame_12 * 800 / 12, rateReference,
                false, { frame: rates.frame_12, duration: row.duration })}
            </div>
          {/if}
          {@render replayNote()}
        </details>
      {/if}
      {#if evaluation.literal_probe}
        {@const result = evaluation.literal_probe}
        <details class="literal-probe" bind:open={entry.trials.phraseOpen}>
          <summary>Frase completa · Comparación local</summary>
          {#if entry.trials.phraseOpen}
            {#if result.label === 0}
              <p>El modelo se abstuvo por falta de una coincidencia clara.</p>
            {:else}
              <p>Mejor coincidencia · <strong>{phrases[result.label]}</strong> · Puntaje desde {massFloor[result.band]}.</p>
            {/if}
            <p class="muted replay-note">Se compara todo el recorte con cuatro frases.
              Esta medida no confirma la intención ni autoriza pedidos.</p>
          {/if}
        </details>
      {/if}
      <div class="comparison">
        {@render reading(row, 'first', 'Lectura original', row.text, false, describePrimary(row))}
        {@render reading(row, 'second', 'Segunda lectura · ajuste local', row.alternative, row.changed,
          describeMissing(row, 'second'))}
        {@render reading(row, 'third', 'Tercera lectura · Whisper large-v3 en CPU', evaluation.text, evaluation.changed,
          describeMissing(row, 'third'))}
      </div>
      {#if row.signal_trials}
        {@const trials = row.signal_trials}
        {@const active = row.channels?.live_channel}
        <PrivateSignalLevels {trials} {active} />
        <details class="signal-trials" bind:open={entry.trials.open}>
          <summary onkeydown={returnToPairs}>Comparar ajustes de señal · Turbo local{#if trials.other_neutral} · Ambos canales{/if}</summary>
          <p>
            {#if trials.other_neutral}
              Turbo local compara el mismo intervalo de los dos canales del mismo micrófono seleccionado, en español y sin pistas.
              Los canales no representan salas distintas ni indican la ubicación de quien habló.
              Las dos lecturas sin ajustes usan la misma preparación neutra.
              El pico y el filtro se prueban solo en el canal activo.
            {:else if row.kind === 'conversation'}
              Turbo local analiza el mismo tramo de conversación del canal activo en español, sin pistas.
              Que el detector alcance la referencia durante una charla no prueba que alguien haya hecho un pedido ni autoriza a actuar.
            {:else if row.kind === 'incomplete'}
              Turbo local analiza en privado el tramo hasta el límite, en español y sin pistas.
            {:else if turnSignals}
              Turbo local compara solo el canal activo {row.kind === 'recovered' ? 'de la captura recuperada' : 'del seguimiento'}
              en español y sin pistas. Los tiempos de los detectores se miden desde el inicio del recorte.
              La sala identifica al micrófono y no determina la ubicación de quien habló.
              Este tramo queda fuera de los recuentos de pedidos y audios incompletos.
            {:else}
              Turbo local vuelve a transcribir las mismas muestras del canal activo en español, sin pistas.
            {/if}
            Los dos ajustes apuntan a un pico del 75 % con una ganancia de hasta ×4.
            Esta comparación no ejecuta pedidos ni cambia la configuración del micrófono.
            {#if evaluation.origin === 'direct'}
              Para simular cada ajuste se comprueban además los datos del canal, la presencia de señal
              y que «Nexa» aparezca una sola vez, al inicio.
              «Sin simulación» puede indicar que faltan datos, que el texto contradice el efecto
              o que la casa ficticia no cubre ese caso.
            {/if}
          </p>
          {#if trials.neutral.replay || trials.other_neutral?.replay || trials.peak.replay || trials.hp100.replay}
            {@render replayNote()}
          {/if}
          <dl class="comparison" class:paired={!!trials.other_neutral}>
            {#if trials.other_neutral && active !== undefined}
              {@render signal(entry, 'neutral', 'Canal ' + active + ' activo · Sin ajustes')}
              {@render signal(entry, 'other_neutral', 'Canal ' + (1 - active) + ' alternativo · Sin ajustes')}
            {:else if (row.kind === 'conversation' || turnSignals) && active !== undefined}
              {@render signal(entry, 'neutral', 'Canal ' + active + ' activo · Sin ajustes')}
            {:else}
              {@render signal(entry, 'neutral', row.kind === 'incomplete' ? 'Sin ajustes · lectura de control' : 'Original · lectura de control')}
            {/if}
            {#each adjustments as [key, label]}
              {@render signal(entry, key, label)}
            {/each}
          </dl>
        </details>
      {/if}
      <PrivateWords {row} />
    </article>
  {/each}
</section>

<style>
  .review-text { margin-block: 1rem; min-width: 0; container-type: inline-size }
  .signal-guide, .signal-step { margin-block: .65rem; overflow-wrap: anywhere; font-size: .88rem }
  .signal-guide summary { cursor: pointer; padding-block: .55rem; min-block-size: 2.6rem; color: var(--accent); font-size: 1rem }
  .signal-guide button { min-inline-size: 0; text-align: start }
  .paired-guide { margin-block-start: .7rem }
  .paired-guide caption { text-align: start; font-weight: 600 }
  .signal-step { padding: .6rem .8rem; border-inline-start: 3px solid var(--accent); background: var(--raised); border-radius: .4rem }
  .signal-step p { scroll-margin-block: 6rem; margin-block: 0 .6rem }
  .signal-step span { display: block; margin-block-start: .25rem }
  h4, h5 { font-size: 1rem; margin-block: 1.3rem .65rem }
  article { padding: .85rem 1rem; border-inline-start: 2px solid var(--line); margin: .55rem 0; overflow-wrap: anywhere }
  article.attempt { border: 1px solid var(--line); border-radius: .65rem }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 1rem; font-size: .86rem }
  p { margin-block: .45rem; line-height: 1.5 }
  .notice { padding: .5rem .75rem; background: var(--raised); border-radius: .4rem; font-size: .9rem }
  .comparison { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .85rem; margin-top: .75rem }
  .paired { grid-template-columns: repeat(2, minmax(0, 1fr)) }
  .comparison > div { border-top: 1px solid var(--line); padding-top: .55rem; min-width: 0 }
  .comparison strong, small { display: block; font-size: .84rem }
  .comparison p { white-space: pre-wrap }
  dd { margin: 0 }
  .outcome, .detector { background: var(--raised); border-radius: .4rem; padding: .5rem .65rem; line-height: 1.45 }
  .detectors { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(15rem, 100%), 1fr)); gap: .5rem; margin-block: .55rem }
  .detector { display: grid; gap: .2rem; font-size: .86rem }
  .compact { grid-template-columns: repeat(auto-fit, minmax(min(9rem, 100%), 1fr)) }
  .compact .detector { align-content: start; font-variant-numeric: tabular-nums; gap: .1rem; padding: .4rem .5rem }
  .literal-probe summary, .cap-levels summary { cursor: pointer; padding-block: .35rem; min-block-size: 2.4rem }
  .cap-levels dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(10rem, 100%), 1fr)); gap: .5rem; margin-block: .4rem }
  .cap-levels dl > div { padding: .45rem .65rem; background: var(--raised); border-radius: .4rem }
  .cap-levels dt { font-size: .86rem }
  .cap-levels dd { font-variant-numeric: tabular-nums }
  .replay-note { font-size: .86rem }
  table { width: 100%; border-collapse: collapse; table-layout: fixed; font-size: .84rem; font-variant-numeric: tabular-nums }
  th, td { padding: .35rem .15rem; border-bottom: 1px solid var(--line); text-align: right }
  th:first-child { width: 45%; text-align: left }
  small { margin-top: .3rem }
  .quality-note { line-height: 1.45 }
  .quality-note span { display: block; margin-block-start: .15rem }
  .change { color: var(--accent) }
  @container (max-width: 42rem) {
    .comparison { grid-template-columns: minmax(0, 1fr) }
  }
</style>
