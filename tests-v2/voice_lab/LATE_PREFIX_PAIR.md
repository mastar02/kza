# LP5-P · Comparación del margen por pedido

Diagnóstico sintético del [protocolo LP5](LATE_PREFIX_MARGIN.md) sobre FJ1-R
y FJ3. La referencia A y la opción B deben provenir del mismo binario,
banco BA1, modelos y configuración, sin visitas. El responsable del ensayo
comprueba las huellas, la opción de cada instancia, los recibos de captura,
las dos direcciones y el vínculo entre las llamadas y el lector. Esta
función no abre archivos ni vuelve a ejecutar el reconocimiento o la casa.

## API

`late_prefix_pair.compare(cases, before, after)` recibe los 1.204 casos de
`journey_inputs.bank` en orden de matriz. Cada lado es un diccionario de
`forward` y/o `reverse` a listas de tuplas `(row, item, wave)`. Para armar
cada lista, concatenar lotes autenticados en su orden real.

```python
items = journey_score.analyze(root, cases, rows, asr)
side[order].extend(
    (r, i, journey_onset._wave(root, r, i))
    for r, i in zip(rows, items, strict=True)
)
```

El orden de cohortes es siempre `variant` (142), `reference` (80),
`control` (982). En `reverse` se invierten las ondas dentro de cada
cohorte. Se usa `solo`, modelo `silent`, fallo `none` y estado inicial
primario de cada caso. Todos los lados y órdenes presentes deben reunir
exactamente los mismos casos. Una dirección o cohorte entera ausente
permite diagnóstico provisional con `complete=false`, `discard=true`
y `credited_rescues=0`. Una cohorte parcial, duplicada, reordenada,
despareja o incompatible con FJ1 y FJ3 produce `Invalid("lp5_invalid_pair")`.

## Qué se cuenta

En `orders[order][cohort]`, `before` y `after` separan las detecciones,
selecciones y publicaciones del número de ondas con cada bit de FJ1.
Se conserva la primera publicación de orden (tipo 1, 4 o 5) y la primera
lectura. Una posterior no puede sustituirlas. Las sumas de muestras sólo
abarcan ubicaciones únicas, con su denominador `unique`. El histograma
`delta_samples` sólo compara intervalos únicos de un mismo micrófono.
`shift` es inicio A menos inicio B y `end_shift` es fin B menos fin A.

- `by_baseline` distingue pérdidas de inicio (también si falta el final),
  sólo final, cobertura completa, ubicación incierta y ausencia de orden.
  Se observa de nuevo la población afectada en A sin fijar los ocho
  casos históricos ni elegirlos por el resultado en B. Los desgloses
  por perfil, objetivo y control no se suman entre sí.
- `gained_coverage` cuenta las altas del bit y `extended` exige cuatro cuadros
  reales (5.120 muestras a 16 kHz) y el mismo fin. `geometry_rescue`
  requiere además un pedido con pérdida sólo inicial en A y cobertura
  completa en B. Una entrega nueva o de otra sala no acredita el margen.
- `rescue` es el subconjunto estricto con lectura válida en las dos ramas,
  primaria única de escritorio, detección y elección concordantes,
  origen solo sin ambigüedad, ni padre, continuación o marca de corte,
  cotas presentes y sin veto en ese par. `already_effect` identifica
  acciones ya correctas en A. `new_success` exige éxito integral en B
  sin efecto, respuesta válida o éxito previo en A.
- `lost` conserva las pérdidas individuales por bit aunque otro caso
  mejore. `reasons` cuenta vetos que pueden coexistir en el mismo caso.
  `digest` vincula en orden de matriz las identidades, bits y resultados
  emparejados de la cohorte. No sustituye los sellos del experimento.

## Descarte e interpretación

Se veta cualquier riesgo de FJ1 en B, exposición previa que persiste
(`control_exposure`) o nueva (`new_control_exposure`), pérdida de
detección, entrega, destino, cobertura, lectura válida o exacta, admisión
de pedido, efecto, respuesta o éxito, y toda llamada nueva al modelo. Se incluyen discontinuidad de
evidencia, entregas múltiples, cambio de selección o de marca de corte,
cambio de nivel, disparo o sombra, fin desplazado, extensión improcedente,
ubicación sin resolver y pérdida adicional en cualquier borde.

La primera lectura se contrasta por onda. Se vigilan aumentos de
ediciones, lecturas perdidas, degradación del nombre inicial, aparición
del nombre en controles sin vocativo, pérdida nueva de negación o
cancelación y deriva del texto con idéntico PCM. En `overlap`, BA1 mezcla
otra fuente desde 8.000 muestras antes del inicio marcado. Como el final
de esa fuente no consta, si el tramo agregado puede alcanzarla se veta
por `possible_background` sin afirmar que contenga palabras.

`consistency` compara las mismas ondas dentro de cada lado entre órdenes,
incluidas geometría, selección, primer texto, bits y decisiones de FJ2.
Excluye tiempos variables e identificadores efímeros. Si falta un orden
vale `null`. Se exige al menos un rescate estricto de la **misma variante**
en ambas direcciones, sin deriva ni veto en ningún caso. Sólo entonces
`credited_rescues` cuenta esas variantes una vez. Una repetición sobre
estas ondas conocidas no aporta validación independiente. Los recibos
no permiten reconstruir el VAD de cada cuadro, la posición de W0 ni la
ausencia de otras voces. Esos controles siguen correspondiendo al ensayo
nativo. Ningún resultado autoriza una acción o una promoción.
