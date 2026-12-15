# Repetibilidad de Turbo con el mismo audio

## Protocolo previo al ensayo

**Propuesto** el 15 de diciembre de 2026 sobre
`e3fd2494eae594bd3f05c914a3b3cae185e3c385`. La referencia de
[TIME_ORIGIN](TIME_ORIGIN.md) procede de una ejecución anterior. Una
diferencia con ella puede incluir variación del reconocimiento. La hipótesis
es que un cambio atribuible al prefijo debe resistir la comparación con dos
lecturas nuevas sin prefijo del mismo recorte en el mismo proceso.

### Inventario cerrado

| Conjunto | Recortes | SHA-256 de run.json |
| --- | ---: | --- |
| tune | 112 | `01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c` |
| guard | 185 | `6b5e44be361a52c330707f33fcb55324a970bd8f8eec889715f8d4626a537bf7` |
| holdout | 152 | `f513f5973a49a53df23c7b532a327d426ce553ed8db82ef7074dd68b43a519dc` |
| controls | 528 | `86322556d02f3aa3192a16180c94d884c42e3c66dd51be52ad6f528c837c3a62` |

Usar exclusivamente las tres capturas H90 de `a332f34e` y la grilla
`plain` de confusores con manifiesto de SHA-256
`38983081721c13b084cd6492dda8d7ff9251b50d0e3e135aae32be53bafc922c`.
Verificar los cuatro conjuntos íntegros antes de cargar el modelo
y nuevamente al cerrar. Conservar las comprobaciones de fuentes,
versiones, pesos, recortes y etiquetas de `rate_views.reference`.
Rechazar JSON con campos duplicados o números no finitos, también en
las referencias. Rechazar faltantes, repeticiones, sustituciones o cambios
de orden. No abrir otra reserva ni aceptar audio doméstico.

### Decodificación

Un proceso, una carga del worker local Turbo FP16, GPU 0, dos hilos CPU,
español, haz 5, temperatura cero y sin VAD, contexto anterior, sugerencias
ni vocabulario. Calentar con dos entradas sintéticas de ceros de 16 000 y
48 000 muestras, excluidas de puntuación y tiempos por recorte. Ejecutar
los conjuntos en el orden de la tabla, cada uno en su orden original.
No ajustar según resultados intermedios. Cada fila se decodifica cuatro
veces en serie.

- `A` y `B` son copias nuevas e idénticas del PCM de entrada sin relleno.
- `pad5` y `pad250` anteponen exactamente 80 y 4000 ceros respectivamente.
- Comprobar 16 kHz mono, grilla PCM16/32768, entre 1 y 476 000 muestras,
  bytes F32LE del sufijo completo, prefijo e identidad antes y después
  del decoder. Conservar como `archive` la primera lectura registrada.
  La segunda lectura H90 con 320 ms no participa.

Reiniciar en cada conjunto el siguiente ciclo Williams de cuatro filas.
Cada tratamiento ocupa cada posición una vez y cada sucesión dirigida
de tratamientos distintos aparece una vez por ciclo completo. El último
ciclo de guard sólo aporta su primera fila. A y B identifican condiciones,
sin asumir que A se ejecuta primero.

| Fila módulo 4 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| 0 | A | pad5 | B | pad250 |
| 1 | pad5 | pad250 | A | B |
| 2 | pad250 | B | pad5 | A |
| 3 | B | A | pad250 | pad5 |

### Contrastes y límites

- Informar cada conjunto por separado. Medir la deriva A → B y archivo → A
  y archivo → B en cada recorte. Contar diferencias de texto literal, palabras
  normalizadas por `measure.words`, dirección y negaciones, y diferencias
  de las tres puntuaciones originales sin incorporar tiempos a la igualdad.
  Separar variación de texto de variación de puntuaciones con texto igual.
- Mantener las observaciones, denominadores y vetos por fila de
  [TIME_ORIGIN](TIME_ORIGIN.md). Contar ganancias y pérdidas brutas y
  el saldo de cada condición, incluidos nombre inicial, palabra de inicio,
  verbo literal, dirección, apagado, negaciones y correcciones. Sólo el
  primer recorte de cada pedido suma aciertos. Incluir WER de entregados y
  con omisiones, controles dirigidos, no dirigidos, publicaciones adicionales,
  cortes y controles dañados. No imputar texto íntegro a prefijos perdidos.
- Evaluar `pad5`, `pad250` y la mayoría por condición `two_of_three`
  por separado en las ternas con A, con B y con el archivo. Nunca votar
  con A y B a la vez. Mostrar ganancias de texto comunes contra A y B y
  pérdidas contra cualquiera. Distinguir vetos en una o ambas comparaciones
  nuevas. Señalar por separado la deriva de los neutros como control.
- Para justificar otra medición, exigir por alternativa una mejora estricta
  de texto exacto en pedidos de tune y holdout con cada una de las tres
  referencias, sin pérdida de texto ni veto en ninguno de los cuatro conjuntos
  frente a ninguna referencia. Informar los resultados adversos aunque
  mejore el saldo. No intercambiar variantes entre conjuntos.
- Registrar huellas, orden, preparación y decodificación p50, p95 y p99,
  consumo de CPU y máximos de memoria disponibles. Separar costos de carga
  y calentamiento. Publicar sólo el ensayo completo o un error acotado.

Los conjuntos y voces sintéticas ya se usaron. Este ensayo no estima
efectos por usuario, no separa mecanismos internos de la red ni equivale
a repeticiones entre máquinas o procesos independientes. No usa Brain
ni servicios, no ejecuta acciones y no acredita promoción ni permisos.

## Ejecutar con GPU 0

El commit `fa7b66f80009f77e5140f363a9563b9126cae36c` fijó el protocolo.
Ejecutar en un checkout limpio del lector y con las mismas dependencias
locales que las referencias, incluidas Faster Whisper 1.2.1 y CTranslate2
4.9.1. El directorio `L` contiene los bancos, `assets` y las referencias.
Elegir una carpeta `OUT` nueva fuera de Git y de los insumos. Si las rutas
locales son distintas, conservar los pines y los nombres de los bancos
H90. No usar cuatro procesos separados.

```sh
umask 077
TUNE_SHA=01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c
GUARD_SHA=6b5e44be361a52c330707f33fcb55324a970bd8f8eec889715f8d4626a537bf7
HOLDOUT_SHA=f513f5973a49a53df23c7b532a327d426ce553ed8db82ef7074dd68b43a519dc
PLAIN_SHA=86322556d02f3aa3192a16180c94d884c42e3c66dd51be52ad6f528c837c3a62
CUDA_VISIBLE_DEVICES=0 python tests-v2/voice_lab/phase_repeat.py "$OUT" \
  --assets "$L/assets" \
  --tune "$L/tune" "$L/h90-native-tune/run.json" "$TUNE_SHA" \
  --guard "$L/guard" "$L/h90-native-guard/run.json" "$GUARD_SHA" \
  --holdout "$L/holdout" "$L/h90-native-holdout/run.json" "$HOLDOUT_SHA" \
  --controls "$L/ctc-controls" "$L/rc24cn-plain/run.json" "$PLAIN_SHA"
```

Son 977 recortes y 3908 lecturas, más los dos calentamientos. El progreso
indica el conjunto y los recortes procesados. El precontrol verifica los
cuatro inventarios antes de la primera inferencia. Una vez reservado
el destino, un fallo de lectura o validación sólo publica el estado de
error y la etapa, sin resultados parciales ni detalles de excepciones.

## Inspeccionar los resultados

Conservar el SHA-256 de `OUT/run.json` junto a la evidencia local.
Cada `splits.<conjunto>` lista la huella de su JSONL. Las filas registran
el orden real, los hashes F32LE, la primera lectura histórica, las cuatro
nuevas y los motivos de veto de cada terna. No se guarda PCM.

- `drift.A_to_B`, `drift.archive_to_A` y `drift.archive_to_B` separan
  diferencias de caracteres, palabras y puntuaciones. Estas últimas son
  comparaciones numéricas exactas, sin incluir latencia. Consultar
  `requests_off` para los apagados. Un cambio en un indicador de riesgo
  tiene signo descriptivo, por ejemplo ganar una inversión es perjudicial.
- `against.A`, `against.B` y `against.archive` repiten por separado el
  análisis de TIME_ORIGIN. En cada bloque `neutral` identifica sólo a esa
  referencia. En los bancos H90, `request_direction.off` desglosa los
  apagados. En `controls` se distinguen `intact_positive`,
  `intact_noninitial` y `damaged`. Ver también `criterion` para los
  recuentos y vetos por alternativa.
- `joint.pad5.gained_both` mide cuántos primeros pedidos ganan texto exacto
  frente a A y B en la misma fila. `lost_either` y `veto_either` cuentan
  cada fila una vez si ocurre la pérdida o el veto con cualquier neutro.
  Las dos mayorías pueden diferir entre sí incluso cuando el prefijo coincide.
- `eligibility` conserva el resultado de cada contraste. Un resultado
  favorable sólo justifica investigar más. `timing` separa las cuatro
  decodificaciones actuales. La memoria GPU es un máximo muestreado cada
  diez recortes y puede omitir picos breves.
