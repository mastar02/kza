# Cuándo se consulta la continuación de la voz

## Protocolo fijado antes de medir el momento de consulta

**Estado** `proposed` · 15 de diciembre de 2026. Solo laboratorio.
No se cambia el criterio de silencio, la duración de las observaciones
ni el estado de los servicios de producción.

La lectura de `flow_pairs` con reloj a 80 ms de `a8716aee` dio una señal
inesperada. En 96 cuadros de separación, los 29 primeros pedidos completos
del método habitual y los 45 del método H90 tuvieron un final desconocido.
La evidencia en `command_tail.rs` se conserva durante ocho segundos después
de cerrar una observación. El ensayo pregunta al terminar el WAV. Si
aún quedaban varios segundos de silencio y un segundo pedido entero, la
decisión pudo haber caducado. Una consulta real puede llegar mucho antes.
Un final desconocido nunca debe reinterpretarse automáticamente como silencio.

- Repetir las tres capturas nativas del ensayo con reloj de
  [pares sintéticos](FLOW_PAIRS.md) sin seguimiento. Congelar el SHA-256
  del primer análisis con reloj en
  `069caee3a2e5ef16bb5f0d6ebde11bf226f8214f38c216cfbede1f61297d6b00`.
  Mantener el banco de 360 WAV, la caché, la cadencia, el verificador local,
  los umbrales, la fuente simulada y el observador tardío original.
  La repetición usa fuentes posteriores. Exigir igualdad de los resultados
  de captura por posición y de las etiquetas de la prueba tardía antes de
  atribuir una diferencia entre corridas a una sola causa. Comparar además
  dentro de cada repetición para no depender de esa hipótesis.
- Para cada publicación que se puntuaba antes, preguntar a la misma API
  local de audio al recibirla y con demoras planificadas de 250 y 1000 ms
  desde su recepción. El primer instante es el de recepción del suscriptor,
  no el del habla. Las otras dos son hipótesis de costo de preparación
  y de reconocimiento. No contienen una medida del tiempo de STT.
- Las tres lecturas son concurrentes y de solo lectura. Mantener en cada
  una el presupuesto externo de 2600 ms de Brain y el cierre interno del
  servicio. El cuarto lector conserva los 250 ms y el momento de fin de
  onda del laboratorio anterior. Contar demoras reales hasta iniciar,
  duración de cada consulta y estado. No inventar muestras al terminar,
  no alargar el período de captura ni emitir seguimientos, reproducción,
  acciones domésticas o llamadas a otros servicios.
- Guardar en otro archivo únicamente el índice sintético de onda y su
  huella, límites de publicación, tipo y resultados de estas cuatro
  observaciones. No conservar identificadores de sesión, audio o texto.
  Rechazar entradas incompletas, vinculaciones de posición inciertas,
  órdenes de consulta mal rotulados y estados no reconocidos.
- Separar cada cambio a silencioso, continuado o desconocido por variante,
  intervalo y posición. Mostrar también los casos sin publicación,
  parciales, mezclados y duplicados. Informar las demoras p50, p95, p99
  y máxima. Comparar la consulta de 250 ms con la tardía como contraste
  principal. Contrastar la inmediata y la de 1000 ms como sensibilidad.
  Considerar respaldada la hipótesis de caducidad solo si un mismo recorte
  da una decisión determinada temprano y queda sin decisión al final
  transcurridos al menos ocho segundos desde aquella respuesta. Este
  patrón es compatible con una caducidad, no la demuestra por sí solo.
  Una continuación temprana y un silencio posterior bloquearían el uso
  del resultado como referencia sin investigar la discrepancia.
- El análisis de sesiones sobre la primera corrida sigue siendo evidencia
  de consultas tardías. No sobrescribir sus entradas ni convertir el
  resultado de esta medición en autorización de dispositivos.

## Reproducir el análisis independiente

El prerregistro está en `10e733edb693ae2f7acac44e95485f77d66b6937`.
La adquisición declarada corresponde a `716efcd371e94df57fd0105f3786d04c410e1111`
con `NEXA_LAB_TAIL_REPORT=1`. El protocolo conserva las huellas de ese
corredor y, por separado, el Git del lector. Las trazas no incluyen
una certificación del ejecutable. Guardar las huellas externas al terminar
la adquisición. Mantener todos los insumos y el destino nuevo fuera de Git.

| Entrada | SHA-256 fijado |
| --- | --- |
| `PRIOR/run.json` | `069caee3a2e5ef16bb5f0d6ebde11bf226f8214f38c216cfbede1f61297d6b00` |
| `PRIOR/cases.jsonl` | `6dc66536f5a5465c5c5009f516ea4cf9348d408573348a57d02a8ee18bead14b` |
| `BANK/run.json` | `9685586d99c446bd5c276bec1c11f9b905c68a5b2206c984740888ee8699a512` |
| `CACHE` | `5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c` |

Desde el checkout limpio del lector, pasar por método la captura, su
SHA-256, el de su `.cache.json`, el archivo de consultas y su SHA-256.
`TUNE` y `GUARD` son los directorios de los bancos fuente. Esta fase
reconstruye los intervalos desde WAV sintéticos y comprueba la cadencia
por trama. No requiere ejecutar modelos ni servicios.

```sh
python tests-v2/voice_lab/paced_tail.py "$OUT" \
  --prior "$PRIOR" --bank "$BANK" --cache "$CACHE" --tune "$TUNE" --guard "$GUARD" \
  --current "$CUR" "$CUR_SHA" "$CUR_SIDE_SHA" "$CUR.tails.jsonl" "$CUR_TAIL_SHA" \
  --h90 "$H90" "$H90_SHA" "$H90_SIDE_SHA" "$H90.tails.jsonl" "$H90_TAIL_SHA" \
  --subordinate "$SUB" "$SUB_SHA" "$SUB_SIDE_SHA" "$SUB.tails.jsonl" "$SUB_TAIL_SHA"
```

## Leer OUT/run.json

- Revisar `state`, `result.capture_equal` y `result.blocked_by_reversal`.
  Si la captura cambió, el análisis entre momentos de la **nueva**
  corrida sigue siendo descriptivo. `prior` compara las listas ordenadas
  de inicio, fin y tipo. Una diferencia deja sin emparejar ese conjunto.
  Para el método se compara el WAV completo y para una posición se comparan
  sus propios contactos. La firma de contenido excluye el tiempo de Parakeet.
- `result.by_gap["96"].methods.current.first.requests.whole` corresponde a
  los primeros pedidos con una única publicación íntegra a esa separación.
  También hay controles y resultados globales en `overall`. `coverage`
  cuenta posiciones, `other_contacts` cuenta sus contactos no íntegros y
  `published` cuenta las publicaciones una vez. Una mezcla toca dos posiciones.
  No sumar contactos para deducir cuántos recortes hubo. Una ausencia no
  produce una etiqueta ni un tiempo.
- `reads` agrupa los estados y distribuciones en microsegundos para
  `0`, `250`, `1000` y `late`. El inicio se mide desde la recepción.
  `over_budget` describe duraciones observadas por encima del presupuesto.
  La suma por WAV del máximo entre última trama y tiempo de respuesta más
  largo sólo acota inferiormente el tiempo total de procesamiento.
- `to_late["250"].transitions` cruza estado temprano con estado tardío.
  `compatible_expiry` exige un resultado determinado temprano, desconocido
  tardío y al menos 8 000 000 µs entre el fin temprano y el inicio tardío.
  `compatible_at_precision_limit` señala dentro del total los márgenes de
  0 o 1 µs, sensibles al truncamiento de inicio y duración. La señal es
  compatible con caducidad y requiere confirmación independiente.
- `continued_to_quiet` cuenta una vez por publicación una continuación
  seguida de silencio según el orden previsto, o según tiempos observados
  sin solapamiento si el orden se invirtió. Bloquea usar el contraste como
  referencia. `conflicting_determined` incluye discrepancias en ambos
  sentidos. Ningún resultado concede autoridad para actuar.
