# Rearmado de P12 con aviso de ocupación

## Prerregistro del 15 de diciembre de 2026

[La regla de silencio](CARRYOVER.md) se adelantó al cierre protegido en
335 y 329 ocasiones con márgenes completos en `rc27carry1`. A 24 cuadros
hubo 43 y 35 reservas solapadas. Congelar esta comparación antes de obtener
los resultados nuevos. El objetivo es intentar refutar una mejora, sin
otorgar permisos ni modificar la captura o las inferencias.

### Entradas y variantes

Usar exactamente las 12 secuencias de `carryover.py` y su referencia por
ocurrencia. Revalidar con los mismos pines, las dos pruebas nativas, las
cachés y las ondas sintéticas registradas de `tune` y `guard`. Conservar la
alternancia, repeticiones, cuerpos y pausas. Recalcular la referencia, con
huella de las mismas filas. Los recorridos comparten entradas y no constituyen
réplicas estadísticas independientes.

1. **Referencia.** Misma puerta de `carryover_stream.observe`, sin aviso.
2. **Cota con oráculo de ocupación.** La única señal adicional es una
   ocupación que empieza en el primer cruce de cada ventana publicada en
   aislamiento, tanto habitual como adicional. El aviso de comienzo sólo
   se aplica **después** de decidir el cruce de ese cuadro. No concede ni
   recupera reservas. El cierre sólo aparece si se conservó el cuadro real
   de cierre. Desde allí esperar los 24 cuadros siguientes. En las adicionales
   simular además una verificación de 0, 640 o 1800 ms tras esa cola, como
   en `runtime/lab_probe.rs`, con redondeo hacia arriba a 0, 8 o 23 cuadros.
   La vía habitual conserva su protección de 24 cuadros en los tres ensayos.
   Todas las ventanas deben liberarse. El cierre de una no libera otra.
   Si falta el cierre, el bloqueo pendiente dura hasta el final de la sesión.
3. **Contraste causal sin oráculo.** Tras cualquier cruce habitual o P12
   exigir al menos 120 cuadros de distancia desde el último cruce. Suma
   10 de espera, 63 para cubrir cinco segundos de cuerpo, 24 de cola y 23
   de verificación. Comparar con las protecciones de la prueba de 1800 ms.
   Es un temporizador para medir coste y buscar fallos. No acredita fin de
   verificación, ausencia de colas ni disponibilidad real.

En todas las variantes iniciar bloqueado. Exigir al armar 24 cuadros
consecutivos válidos y sin cruces que terminen en ese instante. La evidencia
de silencio previa a una interrupción no se acumula. Un cero digital
invalida el armado. Solo se puede armar tras procesar el último cuadro
protegido, nunca en el de apertura. No se difieren cruces descartados.
La prioridad habitual, la exigencia de VAD previo, los umbrales nativos y
la espera original de la sonda se conservan. Etiquetas, resultado, tipo de
pedido, límites de la pieza y plazos futuros no llegan al selector.
Un cruce que la referencia no podía reservar tampoco se puede reservar aquí.

### Auditoría y criterio

- Congelar las decisiones antes de auditar. Aplicar las comprobaciones de
  `carryover_report.window` sobre las ventanas originales. Exigir el mismo
  cruce, espera, prefijo, cuerpo y cola comprobable. Un cierre ausente, cola
  parcial o verificación inconclusa no cuenta como oportunidad acreditable.
  Separar las colas que cruzan una junta. No reutilizar una verificación
  pasada como prueba de que el nuevo recorrido habría publicado.
- Durante la verificación simulada también vetar competencia habitual,
  incluso en el último cuadro. Señalar otra reserva dentro de una protección
  en ambos sentidos. Distinguir la incertidumbre tras perder un cierre de
  los solapamientos con plazo observable. Una exposición posterior al plazo
  se conserva como diagnóstico y nunca revoca una decisión pasada.
- Medir reservas, adelantos, demoras acústicas, pérdidas y motivos, además de
  nuevas exposiciones de controles, por ocurrencia. Comparar con el aporte
  aislado, la referencia original y la referencia a igual plazo. Distinguir
  cambios de reserva de cambios en la auditoría. Un tramo censurado por falta
  de cierre puede anular todo el resto del recorrido. Informarlo por separado
  para que la abstención permanente no parezca una mejora gratuita.
- Para seguir explorando exigir cero reservas y cero rearmados anticipados
  en protección, cero reservas tras perder evidencia, cero nuevas exposiciones
  de controles y ninguna pérdida de pedidos adicionales de márgenes completos.
  Señalar también las reservas repetidas y tras la prioridad habitual en la
  misma entrada. Un resultado favorable sólo justificaría un ensayo nativo.

El oráculo conoce qué cruces tuvieron publicación en el WAV aislado. Aunque
entregue cada aviso en orden y después de resolver el cruce, ese conocimiento
selecciona qué bloqueos existirán y omite ocupaciones fallidas. El oráculo
tampoco retira el aviso si la nueva puerta perdió esa reserva. Este sesgo
impide tratarlo como una solución ejecutable o una cota matemática estricta.
Las inferencias se reiniciaron entre WAV. No se midieron tiempos reales,
prioridades de CPU, continuidad de la red, épocas, reproducción, emisiones,
reconocimiento de palabras, admisión ni acciones.

## Ejecución

Desde un checkout limpio con los mismos archivos de ejecución de cada
prueba nativa. Usar las huellas externas del inventario de esas corridas y
los archivos adyacentes indicados en [CARRYOVER.md](CARRYOVER.md). El
destino debe ser nuevo, fuera de Git.

```sh
python tests-v2/voice_lab/latch.py "$OUT_NEW" \
  --tune "$TUNE" "$PROOF_TUNE/run.json" "$PROOF_TUNE_SHA" \
    "$CUR_TUNE" "$H90_TUNE" "$SUB_TUNE" "$CACHE_TUNE" \
  --guard "$GUARD" "$PROOF_GUARD/run.json" "$PROOF_GUARD_SHA" \
    "$CUR_GUARD" "$H90_GUARD" "$SUB_GUARD" "$CACHE_GUARD" \
  --reference "$CARRYOVER/run.json" "$CARRYOVER_RUN_SHA"
```

Usar `--reference` para cotejar el informe de `rc27carry1`, incluida la
huella del `cases.jsonl` adyacente frente a las filas regeneradas, los
parámetros, los insumos y los resultados de cada perfil. Al omitir la opción
también se reconstruye la referencia, sin certificar una ejecución anterior.
Salida 2 ante insumos incompatibles o destino no disponible. Salida 0 si se
completó la medición, incluso cuando se encontraron contraejemplos.
Las pruebas locales se ejecutan con
`python -m pytest -q tests-v2/voice_lab/test_latch*.py`.

## Lectura de los resultados

En `run.json`, `profiles` identifica el banco inicial y el margen objetivo.
`baseline` conserva el resultado de la puerta acústica. Cada entrada de
`trials` separa la política y los milisegundos simulados. Los cuadros duran
80 ms y sus índices comienzan en cero.

- `checks` cuenta adelantos, solapamientos, rearmados o reservas con cierre
  previo desconocido, repeticiones, reservas tras prioridad habitual en
  una misma entrada, nuevas exposiciones de controles y pérdidas de pedidos
  con margen completo. `assessment` distingue `refuted`, `partial` y
  `no_counterexample`. `partial` desglosa cierres recortados, colas cortas y
  verificaciones que exceden el recorrido. `censored_frames` cuenta una vez
  cada cuadro posterior a la primera ventana que perdió el cierre, también
  cuando el temporizador llegó a expirar. No se acreditan aportes en ese
  tramo. Una sesión sin reservas por censura no demuestra seguridad.
- `requests` y `controls` parten de las ocurrencias de aportes aislados.
  `baseline` usa el plazo acústico original. `same_horizon_baseline` aplica
  a las decisiones originales los mismos vetos y duración de verificación
  que a la candidata. `eligible` es la cantidad compatible con la evidencia
  conservada. `lost_vs_baseline`, `lost_vs_equal`, `new_vs_baseline` y
  `new_vs_equal` son diferencias pareadas. Los motivos `flags` pueden
  coincidir. Un cero digital durante la verificación impide acreditarla.
- `arm_wait_frames` sólo incluye bloqueos que terminan. `release_frames`
  cubre desde el primer cruce hasta la última observación protegida de los
  aportes compatibles, incluyendo la verificación simulada. `late_ordinary`
  y `incomplete_late_horizon` describen los 24 cuadros posteriores.
- `cases.jsonl` conserva índices, reservas, ventanas y motivos por entrada.
  `equal_flags` es el contraste a igual horizonte. El aviso no crea
  reservas, pero suprimir una reserva rival puede retirar un veto al
  primer control. La prueba `test_removing_a_second_reservation_can_expose_an_old_control`
  reproduce esa diferencia y exige marcar el contraejemplo.
