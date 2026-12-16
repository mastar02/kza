<script module lang="ts">
  const percentage = new Intl.NumberFormat('es-UY', { style: 'percent', maximumFractionDigits: 1 })
</script>

<script lang="ts">
  import type { PrivateRow } from '../lib/privateReview'
  import { compareReference, spokenPhrases, type WordSlot } from '../lib/privateWords'

  let { row, labels }: { row: PrivateRow; labels: Record<WordSlot, string> } = $props()
  let open = $state(false)
  let selected = $state<'' | keyof typeof spokenPhrases>('')
  const comparison = $derived(open ? compareReference(row, selected) : null)
</script>

<details class="private-reference" ontoggle={event => {
  open = event.currentTarget.open
  selected = ''
}}>
  <summary>Comparar con una frase conocida</summary>
  {#if open}
    <p>Elegí una frase solo si sabés de antemano qué se dijo en este tramo.
      No la deduzcas de las lecturas. La selección se borra al cerrar.</p>
    <label>Frase de referencia
      <select autocomplete="off" bind:value={selected}>
        <option value="">Sin referencia</option>
        {#each Object.entries(spokenPhrases) as [id, phrase]}
          <option value={id}>{phrase}</option>
        {/each}
      </select>
    </label>
    {#if comparison}
      <table>
        <caption>Referencia declarada · {comparison.words} palabras
          <span aria-live="polite">{selected && spokenPhrases[selected]}</span>
        </caption>
        <thead>
          <tr><th scope="col">Lectura</th><th scope="col">WER</th><th scope="col">Errores por tipo</th></tr>
        </thead>
        <tbody>
          {#each comparison.rows as { slot, errors, reason }}
            <tr>
              <th scope="row">{labels[slot]}</th>
              {#if errors}
                <td>{percentage.format(errors.rate)}</td>
                <td>
                  <span>Sustituciones {errors.substitutions}</span>
                  <span>Faltantes {errors.missing}</span>
                  <span>Añadidas {errors.added}</span>
                </td>
              {:else}
                <td colspan="2" class="muted">{reason === 'length' ? 'Lectura demasiado larga'
                  : reason === 'wordless' ? 'Sin palabras' : 'Sin lectura'}</td>
              {/if}
            </tr>
          {/each}
        </tbody>
      </table>
      <p>La tasa de error por palabra (WER) se calcula dividiendo el total de errores entre las
        {comparison.words} palabras de la referencia. Puede superar el 100 %. Las lecturas sin palabras quedan sin puntaje.</p>
      <p class="muted">El navegador separa las palabras en español de Uruguay. Se ignoran las mayúsculas
        y los signos sueltos. Las tildes cuentan. «Apaga» y «apagá» son distintas.
        Se conserva el orden, incluidas las negaciones y repeticiones. Esta comparación no autoriza acciones.</p>
    {/if}
  {/if}
</details>

<style>
  details { margin-block-start: .6rem; min-inline-size: 0; overflow-wrap: anywhere }
  summary { cursor: pointer; padding-block: .5rem; min-block-size: 2.5rem; color: var(--accent) }
  p, label, table { font-size: .86rem; line-height: 1.45 }
  p { margin-block: .5rem }
  select { inline-size: 100%; min-inline-size: 0; font-size: 1rem }
  table { inline-size: 100%; border-collapse: collapse; table-layout: fixed; font-variant-numeric: tabular-nums }
  caption { margin-block: .65rem .25rem; text-align: start; font-weight: 600 }
  th, td { padding: .4rem .2rem; text-align: start; vertical-align: top; border-bottom: 1px solid var(--line) }
  thead th:first-child { width: 25% }
  thead th:nth-child(2) { width: 22% }
  caption span { display: block; font-weight: 400 }
  td span { display: inline-block; max-inline-size: 100%; margin-inline-end: .45rem }
  @container (max-width: 28rem) {
    table { font-size: .8125rem }
    th, td { padding-inline: .1rem }
  }
</style>
