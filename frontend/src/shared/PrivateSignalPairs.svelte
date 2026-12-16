<script lang="ts">
  import type { PrivateRow } from '../lib/privateReview'
  import { signalPairs, textPairsWithoutReplay, type Difference, type SignalSection } from '../lib/privateSignalPairs'

  let { rows, jump }: {
    rows: readonly PrivateRow[]
    jump: (position: number, source: SignalSection) => void
  } = $props()
  let open = $state(false)
  let textOpen = $state(false)
  let ambientOpen = $state(false)
  const ambient = $derived(rows.flatMap((row, position) =>
    row.kind === 'conversation' && row.signal_trials ? [position] : []))
  const summary = $derived(signalPairs(rows))
  const texts = $derived(textPairsWithoutReplay(rows))
  const labels = { other_neutral: 'Canal alternativo', peak: 'Pico al 75 %', hp100: 'Pasaaltos de 100 Hz + pico' }

  function ratio(n: number, total: number) {
    return total ? n + ' de ' + total : 'Sin datos'
  }

  function reason(d: Difference) {
    const parts = []
    if (d.text === 'different') parts.push('Textos distintos')
    if (d.text === 'active') parts.push('Texto solo en el activo')
    if (d.text === 'variant') parts.push('Texto solo en la variante')
    if (d.crossing === 'active') parts.push('Solo el activo llega a 0,40')
    if (d.crossing === 'variant') parts.push('Solo la variante llega a 0,40')
    return parts.join(' · ')
  }
</script>

{#if ambient.length}
  <details class="ambient-signals" bind:open={ambientOpen}>
    <summary>Conversaciones · {ambient.length} {ambient.length === 1 ? 'tramo' : 'tramos'} con análisis de señal</summary>
    {#if ambientOpen}
      <p>Elegí un tramo para comparar los ajustes del canal activo. Pulsá Esc desde el título de la comparación para volver.</p>
      <div class="grid">
        {#each ambient as position}
          <button type="button" onclick={() => jump(position, 'ambient')}>Tramo {position + 1} · Conversación</button>
        {/each}
      </div>
    {/if}
  </details>
  <p class="muted">Los tramos de conversación quedan fuera de los recuentos de pedidos y audios incompletos.</p>
{/if}

{#if summary.paired}
  <details class="signal-pairs" bind:open>
    <summary>Señales de esta página · Diferencias en {ratio(summary.different, summary.paired)}
      {summary.paired === 1 ? 'tramo' : 'tramos'}</summary>
    {#if open}
      <p>Se compara el canal activo sin ajustes con cada variante del mismo recorte.
        Hay un par cuando ambos lados tienen un ensayo del detector principal (OWW).
        El cruce es exclusivo si solo uno llegó a 0,40.</p>
      <p class="muted">El resumen cuenta una vez cada tramo con textos distintos, texto de un solo lado
        o un cruce exclusivo. Ninguna diferencia indica qué lectura acertó ni confirma una activación en vivo.</p>
      <div class="grid">
        {#each summary.comparisons as c}
          {@const label = labels[c.key]}
          {@const a = c.active}
          {@const b = c.variant}
          <div class="pair">
            {#if c.pairs}
              <table>
                <caption>{label}<span>Pares con ambos ensayos · {ratio(c.pairs, c.available)}</span></caption>
                <thead><tr><th scope="col">Recortes</th><th scope="col">Activo</th><th scope="col">Variante</th></tr></thead>
                <tbody>
                  <tr><th scope="row">Con texto</th>
                    <td>{ratio(a.texts, c.pairs)}</td><td>{ratio(b.texts, c.pairs)}</td></tr>
                  <tr><th scope="row">Cruce exclusivo</th>
                    <td>{ratio(a.exclusive, c.pairs)}</td><td>{ratio(b.exclusive, c.pairs)}</td></tr>
                  <tr><th scope="row">Extremo S16</th>
                    <td>{ratio(a.rails, a.measured)}</td><td>{ratio(b.rails, b.measured)}</td></tr>
                  <tr><th scope="row">Ceros ≥ 80 ms</th>
                    <td>{ratio(a.zeros, a.measured)}</td><td>{ratio(b.zeros, b.measured)}</td></tr>
                </tbody>
              </table>
              <p>{c.bothTexts ? 'Textos distintos · ' + ratio(c.changed, c.bothTexts)
                : 'Sin pares con dos textos.'}</p>
              {#if c.differences.length}
                <details class="jumps">
                  <summary>Ir a los tramos con diferencias ({c.differences.length})</summary>
                  {#each c.differences as d}
                    <button type="button" onclick={() => jump(d.position, 'signal')}>
                      Tramo {d.position + 1} · {label}<span>{reason(d)}</span>
                    </button>
                  {/each}
                </details>
              {/if}
            {:else}
              <strong>{label}</strong>
              <span>Pares con ambos ensayos · {ratio(c.pairs, c.available)}</span>
            {/if}
          </div>
        {/each}
      </div>
      <p class="muted">Se comparan carácter por carácter los pares con dos textos.
        Los extremos digitales y los ceros consecutivos se cuentan solo donde hay niveles.
        Los tramos siguen el orden de esta página.
        Pulsá Esc desde «Comparar ajustes de señal» para volver al resumen.</p>
    {/if}
  </details>
{/if}

{#if texts.paired}
  <details class="text-pairs" bind:open={textOpen}>
    <summary>Textos sin ambas mediciones OWW · Diferencias en {ratio(texts.different, texts.paired)}
      {texts.paired === 1 ? 'tramo' : 'tramos'}</summary>
    {#if textOpen}
      <p>El canal activo sin ajustes y la variante dieron texto para el mismo recorte.
        Falta una o las dos mediciones del detector principal (OWW). Los textos se comparan carácter por carácter.</p>
      <div class="grid">
        {#each texts.comparisons as c}
          {@const label = labels[c.key]}
          <div class="pair">
            <strong>{label}</strong>
            <span>Textos distintos · {ratio(c.positions.length, c.pairs)}</span>
            {#if c.positions.length}
              <details class="jumps">
                <summary>Ir a los tramos con diferencias ({c.positions.length})</summary>
                {#each c.positions as position}
                  <button type="button" onclick={() => jump(position, 'text')}>Tramo {position + 1} · {label}</button>
                {/each}
              </details>
            {/if}
          </div>
        {/each}
      </div>
      <p class="muted">Una diferencia no indica qué lectura acertó. Cada resumen cuenta el tramo una sola vez.
        Distintas variantes del mismo tramo pueden aparecer en ambos resúmenes.
        Pulsá Esc desde «Comparar ajustes de señal» para volver.</p>
    {/if}
  </details>
{/if}

<style>
  .signal-pairs, .text-pairs, .ambient-signals { margin-block: .6rem; min-inline-size: 0; overflow-wrap: anywhere }
  summary { cursor: pointer; padding-block: .55rem; min-block-size: 2.6rem; color: var(--accent) }
  p { margin-block: .45rem; font-size: .87rem }
  .grid { margin-block: .75rem }
  .pair { min-inline-size: 0; font-size: .86rem; padding: .65rem; border: 1px solid var(--line); border-radius: .5rem }
  table { inline-size: 100%; table-layout: fixed; border-collapse: collapse; font-variant-numeric: tabular-nums }
  caption, strong { font-weight: 650; font-size: .95rem; text-align: start }
  span { display: block; font-size: .84rem; font-weight: 400; color: var(--muted) }
  th, td { padding: .35rem .1rem; border-bottom: 1px solid var(--line); text-align: end }
  th:first-child { inline-size: 42%; text-align: start }
  tbody th { font-weight: 500 }
  button { inline-size: 100%; margin-block-start: .35rem; text-align: start }
</style>
