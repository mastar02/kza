# PC3 · Cruces de P12 y entregas adicionales en pares sintéticos

Protocolo previo a la medición. Sólo laboratorio local en memoria. La pregunta
es cuántas entregas nuevas y completas de la primera oportunidad subordinada
se podrían localizar si se conservaran los bits internos de PC2. PC2 entrega
agregados por permiso. Ningún dato aquí permite localizar pedidos en una casa.

## Banco y procedencia

Usar exclusivamente `flow-pairs` a 80 ms con seguimientos. En Python, desde
`tests-v2/voice_lab`, invocar

```python
summary, rows = probe_links.evaluate(
    "flow-pairs", cases, streams, sides, records, pcm, labels=labels, paced=True
)
```

Se aplican todos los requisitos de [REARM_PROOF](REARM_PROOF.md), incluidos
los sellos externos del productor, del JSONL, del WAV y de la caché. El
llamador mantiene inmutables las entradas durante el cálculo. Usar
`rearm_proof.evaluate` y sólo su contraste `initial` entre `current` y
`subordinate`. El tercer brazo RA1 es obligatorio para esa verificación y
queda fuera de las ganancias. Ante incoherencias de ese primer contraste,
sus testigos o la preservación de las entregas, invalidar la comparación.

Son 360 ondas, 720 posiciones, cinco márgenes por par de fuentes. De las
480 posiciones de pedido, las 30 de apagado local proceden de seis fuentes
de ajuste, siempre en segundo lugar detrás de un encendido. Surge de
`flow_pairs_bank.plan` y del índice 1 de `corpus.REQUESTS`. Excluir el apagado
explícito del escritorio y el del grupo de esa categoría. Distinguir otros
pedidos y 240 controles. No estimar probabilidad de éxito en pedidos aislados
ni tratar las repeticiones como ensayos independientes.

## Recreación provisional de PC2

- Cada onda constituye un permiso hipotético nuevo, contiguo y completo.
  No hay un testigo real de permiso o de ocupación por trama en esta caché.
  Tomar los ticks sellados de `records`, primaria ≥ 0,40 y P12 ≥ 0,90 en f32.
  El banco de velocidades es distinto de la cabeza P12. No mezclarlo en el
  contador de la primaria. No ajustar umbrales ni elegir otro máximo.
- Descartar del medidor los primeros 32 cuadros. Registrar aparte los cruces
  omitidos en el calentamiento. El primer cuadro medido puede iniciar un
  grupo, pero hacen falta 12 cuadros medidos sin ningún cruce a **cada**
  lado para considerarlo cerrado y completo. Unir cruces separados por
  menos de 12 silenciosos. Clasificar el grupo por unión de bits en
  primaria sola, P12 sola o ambas, aunque los cruces sean sucesivos.
- Separar falta de margen izquierdo, derecho o de ambos. Al final de onda
  clasificar un grupo abierto como censurado a la derecha sólo para este
  diagnóstico. El medidor real puede perderlo al caducar el permiso.
  Las ondas de 130 a 334 cuadros nunca alcanzan los 750 cuadros medidos
  de una publicación. Informar cobertura pública **no observable**, sin
  concatenar ondas ni convertir la ausencia de publicación en cero cruces.
- Usar muestras a intervalos semiabiertos. El tramo desde el primer cuadro
  de cruce entero hasta el fin exclusivo del último debe caber en una sola
  zona para atribuir el grupo. Separar contacto con ambas zonas, borde de
  una zona y exterior. No emparejar por vecindad, nombre leído ni intención.
  Contar grupos y posiciones por separado, sin duplicar posiciones.

## Contraste y descarte

Una entrega adicional estricta es el único recorte extra verificado de tipo
5, íntegro sobre una sola posición de pedido y sin las marcas de
`flow_pairs_score`. Debe pasar de cero contactos a uno incluyendo
seguimientos de geometría conocida en ambos brazos. Mantener por separado
los recortes parciales, mixtos, exteriores, contactos con controles,
repeticiones y comparaciones indeterminadas. Ningún resultado es una
confirmación de lectura o efecto doméstico.

Para cada entrega estricta usar únicamente `first_attempt.first_probe`,
numerado desde uno y verificado por RA1. Contar escalones anidados de
visibilidad hipotética.

1. Primer cruce medido con el bit de P12 y primaria ausente en ese cuadro.
2. Además, grupo completo exclusivo de P12.
3. Además, grupo inequívoco dentro de la misma posición que la entrega.

El tercer escalón acota las entregas asociables bajo esta regla. Un cruce
posterior jamás rescata una primera oportunidad censurada o no observable.
Por posición informar también grupos P12 exclusivos íntegramente contenidos
y si el primer cruce o veto ordinario ya ocurrió antes de la zona. Son
condiciones acústicas, sin atribuir causalidad a un estado interno. Más
contactos sobre controles, mezclas o duplicados impiden interpretar una
ganancia como segura. Una cifra nula en el último escalón refuta la utilidad
del vínculo estricto en esa cohorte.

Salida de diagnóstico sin audio, texto ni series. Conservar por onda sólo
identidad sintética y categorías, incluido el índice desde cero del recorte
extra para contrastes posteriores sobre esos mismos recortes. Sin inferencia
adicional, permisos, adquisición, decisiones, cambios de ruta ni promoción.

## Lectura de la salida

`summary.pc2_public` es nulo. `frames` resume tramas medidas y calentamiento
por separado. `groups` es una tabla dispersa de grupos por unión de bits,
margen, localización y clase de la zona. Las filas sin zona inequívoca llevan
clase nula. `additions` cuenta los recortes adicionales por geometría.

En `summary.positions` elegir `all`, `first` o `second` y luego `off_here`,
`other` o `control`. El denominador `n` cuenta posiciones, incluso sin entrega.

- `exclusive_groups` cuenta grupos completos P12 solos dentro de la posición.
  `with_exclusive` cuenta posiciones con al menos uno. Los subconjuntos
  `exclusive_after_probe` y `exclusive_after_veto` pueden coincidir. Exigen
  que el primer cuadro de cruce o veto, respectivamente, haya terminado
  antes del inicio de la posición o justo en él.
- `touched` indica contacto del recorte extra, incluso mixto. `repeat` exige
  contacto anterior comprobado. `unknown` indica geometría de seguimiento
  insuficiente en un brazo. Una adición mixta toca dos posiciones.
- `strict_gain`, `bit`, `probe_alone` y `linked` forman el embudo de entregas
  estrictas. `warm_loss` y `censored_loss` aíslan las pérdidas por calentamiento
  y margen incompleto del grupo del primer cruce medido exclusivo por trama.

En `rows`, `id` y `added` identifican la onda y el índice del recorte adicional
en `subordinate`, nulo si faltó. `first_group` es nulo sin primer cruce P12 o
si éste ocurrió durante el calentamiento. `positions` conserva las categorías
de la comparación por posición. Sólo se cruza con recibos del mismo brazo,
cadencia, onda y recorte previamente autenticados.

## Enmienda del 16 de diciembre de 2026 · Cola desconocida al consultar

La primera corrida completa de PC3 se interrumpió al detectar
`initial.unverified_delivery` en 23 ondas. Se conserva el incidente y se
acota la regla inicial de invalidación antes de repetir la evaluación.
El número observado no es una condición del evaluador.

`rearm_proof_witness.verify` agrupa bajo esa misma alerta el tipo equivocado,
la competencia, el corte, el texto secundario vacío y una cola sin veredicto
de silencio. En `runtime/lab_probe.rs` se exige un recorte de tipo 5 sin
corte y cola tranquila antes de enviarlo. `runtime.rs` valida la lectura
secundaria y fija la fuente sin competencia. `command_tail.rs` mantiene una
decisión terminal durante ocho segundos. El lector de `tests/voice_lab.rs`
consulta la cola al final de la onda, cuando la decisión puede haber vencido.
Una respuesta desconocida también puede deberse a un fallo de consulta.
No se deduce el motivo, ni se reconstruye un veredicto temprano.

Única excepción al rechazo del lote por problemas de `initial`: si la
única alerta de esa comparación es `initial.unverified_delivery`, hay
exactamente una publicación adicional de tipo 5 sin competencia ni corte,
con segunda lectura no vacía y `command_tail="unknown"`, conservar la onda
en todos sus denominadores. Registrar la pérdida de verificación y sus
contactos incluso en controles o mezclas. Excluir la publicación de
`strict_gain` y de sus tres escalones. Una continuación contradice el
veredicto terminal previo de silencio. Esa discrepancia, cualquier otra
alerta inicial y toda evidencia inválida siguen bloqueando la evaluación.

`tail_unknown` cuenta recortes en el resumen, marca el recorte adicional
en cada fila y cuenta sus contactos en las posiciones. `tail_unknown_by_shape`
separa esos recortes por geometría. El campo previo `unknown` de una posición
mantiene su significado de seguimiento con geometría insuficiente.

El contraste acústico exclusivo se refiere sólo al par de bits de PC2.
Un cruce del banco de velocidades puede vetar la oportunidad subordinada
aunque PC2 observe P12 sola. El indicador `exclusive_after_veto` cuenta
posiciones con algún grupo exclusivo cuando la primaria **o** el banco ya
habían vetado antes del inicio de la posición. La disponibilidad de la
oportunidad subordinada requiere más comprobaciones.
La clasificación de apagado local se coteja con las seis fuentes exactas
del plan de pares. Las pruebas separan la ausencia total de cruce, válida
sin adición, de una supuesta publicación adicional sin ancla, inválida.
