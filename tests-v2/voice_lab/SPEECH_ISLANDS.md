# Segmentación acústica anterior a la activación

## Prerregistro experimental del 15 de diciembre de 2026

Evaluar sobre los 360 WAV sintéticos de [FLOW_PAIRS.md](FLOW_PAIRS.md) si
conviene conservar primero un episodio de voz y consultar después la evidencia
del nombre al comienzo. Son 72 pares repetidos en cinco márgenes. Se mantienen
las huellas y los 480 pedidos y 240 controles por posición acumulada. Es una
comparación de recortes para diagnóstico local sin efectos ni autorización.
La voz sin nombre no propone una ruta de producción. Se excluyen grabaciones
reales, seguimiento, órdenes, permisos, ASR y evaluación de identidad.

### Una sola regla fijada antes de medir

Reiniciar al comienzo de cada WAV. Procesar cuadros de 1.280 muestras a 16 kHz
sin conocer etiquetas, duración final, texto, posición de la frase, resultados
nativos ni cuadros futuros. Usar la caché validada de Silero y detectores
originales del par y el RMS mono del propio cuadro. La decisión acústica
ignora por completo los detectores de nombre.

1. Un cuadro quieto exige VAD inferior a 0,20 y RMS positivo inferior a
   0,0036. El nivel es 1,8 veces el piso nominal de 0,002. Un cero digital
   rompe la continuidad y nunca certifica silencio. Las señales fuera de
   rango invalidan el ensayo.
2. Abrir al primer cuadro no quieto y no nulo. Incluir hasta seis cuadros
   quietos anteriores, el margen ambiental de 480 ms. Exigir dentro del
   episodio al menos tres cuadros con VAD de 0,35 o más y RMS al menos
   0,002, aunque no sean contiguos. El cruce de nombre nunca abre,
   desplaza, prolonga ni divide un episodio.
3. Esperar 12 cuadros quietos consecutivos (960 ms) desde la última
   actividad. Una pausa más breve queda completa y la voz siguiente
   reinicia la espera. Conservar cuatro de esos cuadros (320 ms) en el
   recorte para proteger la terminación. El margen de seis cuadros del
   próximo inicio cabe sin superponer audio. El cierre se conoce 640 ms
   después del extremo derecho del recorte. Es tiempo en la señal.
4. Admitir como máximo 87 cuadros de audio por recorte (6,96 s), incluidos
   los márgenes. Descartar todo el episodio si el nuevo cuadro activo ya
   no permite conservar el final. Tras desborde o cero digital bloquear
   hasta otros 12 cuadros quietos consecutivos. El último de esos cuadros
   sólo libera el bloqueo. No reabrir en mitad del habla continua. Al
   agotarse una entrada, informar lo pendiente sin rellenar ni cerrar.
5. `speech` contiene todos los recortes completos según estas reglas. Es
   el máximo de sensibilidad de esta segmentación, sujeto a los límites
   anteriores. `named` es un subconjunto exacto. Exige 12 cuadros quietos
   anteriores al primer cuadro activo, sin cruces de detector, y el primer
   cruce observado desde ese comienzo en los primeros 15 cuadros (1,20 s),
   dentro del recorte. Usar los umbrales f32 vigentes del banco de prueba
   para cabeza principal (0,40), banco multivelocidad (0,55) y P12 (0,90),
   en ese orden si coinciden. Registrar el detector y cuadro de evidencia.
   Un cruce tardío no inicia otro recorte. La proximidad temporal por sí
   sola no demuestra que «Nexa» sea la primera palabra o una invocación.

### Medidas y refutación

Comparar `speech` y `named` con `current`, `h90` y `subordinate` a igual
entrada. Usar la integridad exacta de un solo cuerpo, cualquier contacto
con un control, mezcla, duplicado y pérdidas o ganancias por posición de
FLOW_PAIRS. Contar ambos pedidos completos y cambios pareados, general y por
margen. Medir comienzos perdidos en muestras desde el inicio conocido hasta
el primer contacto. Mantener ausencias separadas de inicios recortados.
Informar duración total seleccionada y segundos de silencio medido dentro de
los recortes, incluyendo fracciones de cuadro si la referencia lo requiere.
En las propuestas, comparar también el instante de decisión con el final
anotado de cada pedido íntegro. No mide latencia de cómputo ni servicio.

Auditar por separado los 24 cuadros posteriores al recorte. Informar cualquier
actividad y, en su ausencia, cero digital, falta de horizonte o silencio
completo. Es una inspección retrospectiva, sin efecto sobre lo ya decidido.
No equivale al certificado de cola de Nexa. Contar inicios inciertos,
descartes y ventanas pendientes. No descartar del denominador los casos
adversos ni elegir el mejor de varios recortes.

Una pérdida de cobertura de pedidos, una mezcla, una duplicación o una
exposición nueva frente a la vía habitual refutan una sustitución directa,
incluso con más aciertos netos. Explicar los contraejemplos por margen y
posición. Estos pares no son independientes entre márgenes. Los recortes
experimentales no han pasado el verificador ni las guardias del servicio.
Incluso resultados favorables requieren validación independiente.

## Reproducción y lectura

El protocolo quedó fijado en `095310b8`. Usar un checkout limpio y las
rutas y huellas de la corrida de [FLOW_PAIRS.md](FLOW_PAIRS.md). `OUT` es el
directorio de los pares, `DEST` un destino nuevo y privado fuera de Git.
Cada huella `*_SIDE_SHA` corresponde al archivo `<captura>.cache.json`.
El selector no recibe las anotaciones. Su entrada por cuadro son VAD, RMS,
cabeza primaria, máximo del banco y P12 sin mezclar.

```sh
umask 077
python tests-v2/voice_lab/speech_islands.py "$DEST" \
  --tune "$TUNE" --guard "$GUARD" --bank "$OUT" "$RUN_SHA" \
  --cache "$CACHE" "$CACHE_SHA" \
  --current "$CUR" "$CUR_SHA" "$CUR_SIDE_SHA" \
  --h90 "$H90" "$H90_SHA" "$H90_SIDE_SHA" \
  --subordinate "$SUB" "$SUB_SHA" "$SUB_SIDE_SHA"
```

- `run.json` vincula la revisión, parámetros, fuentes, huellas de las
  entradas y salidas. `result.overall` agrega los cinco márgenes y
  `result.by_gap` los separa. Por margen hay 48 pedidos y 24 controles en
  cada posición. `two_requests` es el denominador de `both_whole`.
- `methods` separa publicaciones de referencia y recortes propuestos.
  `first` y `second` distinguen ausencia, contacto parcial, mezcla y
  duplicación. `clipped_requests` requiere un primer contacto posterior
  al inicio anotado. `native_cut_alerts` recoge la señal independiente del
  guardia nativo. `quiet_s` mide silencio acústico, `outside_bodies_s`
  tiempo fuera de los cuerpos y `digital_blank_s` ceros digitales. Los
  tiempos suman lo que recibiría el lector por recorte, contando cada uso.
- `wait_s` acumula el silencio esperado y `after_crop_s` la porción posterior
  al recorte. `decision_after_end_ms` usa rango más próximo en pedidos
  íntegros únicos. `post24` describe el horizonte posterior y no determina
  qué clips aparecen. `diagnostics` incluye interrupciones de continuidad,
  voz breve, exceso de duración y estado al final de cada onda.
- `versus.named.current` y los demás pares indican cambios posicionales
  frente a la misma entrada. `lost_both` cuenta pares que antes tenían
  los dos pedidos íntegros y ya no los tienen. `counterexample` resume
  los motivos de refutación. El código de salida 0 significa comparación
  completa, aun cuando haya contraejemplos. El código 2 indica evidencia
  inválida o ruta no disponible.
- `cases.jsonl` contiene la evidencia por onda, las coordenadas y los
  cruces iniciales observados. Los cuadros se numeran desde cero. El
  extremo derecho y la decisión son exclusivos. `speech.jsonl` y
  `named.jsonl` contienen sólo `id`, `sha256` y `clips` con `start` y
  `end` en muestras. Las filas sin recortes también están presentes.
  Son propuestas de intervalos derivadas de trazas, sin recibos nativos
  ni puntuaciones de aceptación.

Para una lectura **posterior** en el laboratorio, comprobar primero la
huella indicada en `crops_sha256` y usar `recognize.py` en el entorno de
ASR de [README.md](README.md). Mantener el mismo WAV, sin relleno ni
un nuevo VAD. El comando anterior no abre modelos. Ejemplo para `named`,
con `READS` fuera del repositorio y sin archivo previo.

```sh
CUDA_VISIBLE_DEVICES=0 python tests-v2/voice_lab/recognize.py \
  "$OUT" "$ASSETS" "$READS" --engine turbo --frozen \
  --capture "$DEST/named.jsonl"
```

Sólo una referencia independiente permitiría llamar acierto de activación
a un cruce próximo al comienzo. En particular, el selector no resuelve si
una pausa larga separa dos invocaciones o una corrección. En la variante
`named` un control expuesto sigue siendo un control aunque tenga nombre.
