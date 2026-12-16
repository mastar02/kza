<script module lang="ts">
  import type { ClipLevels, PrivateRow } from '../lib/privateReview'

  const number = new Intl.NumberFormat('es-UY', { maximumFractionDigits: 4 })
  const db = new Intl.NumberFormat('es-UY', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
  const percent = new Intl.NumberFormat('es-UY', { style: 'percent', maximumFractionDigits: 4 })

  // A zero integer RMS can describe a weak, nonzero signal. Exact digital
  // silence requires a zero peak. Avoid displaying -0.0 below full scale.
  function dbfs(amplitude: number) {
    if (!amplitude) return '< ' + db.format(20 * Math.log10(1 / 32768))
    const level = 20 * Math.log10(amplitude / 32768)
    return level < 0 && level > -0.05 ? '> ' + db.format(-0.1) : db.format(level)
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
  const views = $derived([
    { label: active === undefined ? 'Canal activo' : 'Canal ' + active + ' activo', levels: trials.neutral.levels },
    ...(trials.other_neutral && active !== undefined
      ? [{ label: 'Canal ' + (1 - active) + ' alternativo', levels: trials.other_neutral.levels }] : []),
    { label: 'Pico objetivo 75 %', levels: trials.peak.levels },
    { label: 'Pasaaltos 100 Hz + pico', levels: trials.hp100.levels },
  ])
  const measured = $derived(views.flatMap(({ label, levels }) => levels ? [{ label, levels }] : []))
</script>

{#snippet count(n: number, samples: number)}
  {number.format(n)} · {percent.format(n / samples)}
{/snippet}

{#if measured.length}
  <details class="signal-levels" bind:open>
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
  .note, .measure { background: var(--raised); border-radius: .4rem; padding: .5rem .65rem }
  .technical { margin-block: .25rem }
  .technical > summary { color: var(--accent); font-size: .9rem }
  .measure { min-inline-size: 0 }
  .measure strong { display: block; margin-bottom: .4rem }
  dl div { flex-wrap: wrap; row-gap: .1rem }
  dd { margin-inline-start: auto }
</style>
