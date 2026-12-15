# Matriz acústica de controles en cuatro salas

## Protocolo previo

Propuesta experimental a partir de `a284abf064ab3f436ee725d01ee26db0a7531995`.
El objetivo es buscar efectos adversos de cobertura y atribución antes de
considerar cualquier cambio en casa. Toda fuente es sintética de `tune` o
`guard` registrada. Ninguna frase de esta tabla autoriza una acción. Una
activación, una publicación y un efecto doméstico son medidas diferentes.
Sólo se observan las dos primeras.

### Inventario fijado

Se incluyen 89 frases objetivo A, una voz `near` por frase. Los índices de
`corpus.phrases` empiezan en cero. La última columna fija el subconjunto
rápido, independiente de resultados. No se prueban todas las voces, perfiles
o variantes de la medición monofónica.

| Clase | Índices tune | Índices guard | Total | Rápido |
| --- | --- | --- | ---: | ---: |
| Sin nombre, órdenes y preguntas | 17–30 | 24, 29–33, 42–47 | 26 | 4 |
| Parecidos fonéticos | 31–38 | 25–28 | 12 | 3 |
| Conversación | 39–52 | 39–41 | 17 | 3 |
| Cita o mención del nombre | 53–55 | 34–38 | 8 | 2 |
| Dirigida con negación | 56–57 | 0, 1, 6, 8, 17, 23 | 8 | 2 |
| Dirigida con corrección o cancelación | — | 15–16 | 2 | 2 |
| Otras dirigidas sin efecto válido | — | 2–5, 7, 9–14, 18–22 | 16 | 2 |

Son 55 no dirigidas sin nombre literal, ocho menciones y 26 dirigidas. El
nombre en citas y en dirigidas puede ser un acierto acústico. Los resultados
de estos conjuntos se mantienen separados. Una sola frase elegida por
índice constituye el control sintético, no un usuario ni una voz nueva.

### Montaje

La fuente B es otro emisor desde el rol 2. Se usan `guard` 39–41, tres
voces y perfil `overlap`. Esa mezcla del generador original aporta voz de
fondo sobre una transmisión deportiva y tonos modulados, sin nombre.
B y A nunca comparten la misma voz principal ni la misma frase. El término
medios identifica esta aproximación a TV, no una señal de TV real.

Se congela una asignación determinista por SHA con semilla 20261215,
equilibrando las voces y dos posiciones temporales en los 18 grupos de B.
Cada grupo comparte duración máxima, semilla y perturbación. A se retrasa
8 cuadros. B se retrasa 0 o 16 cuadros. Se mide la separación conseguida
por inicios anotados, incluidos los desfases por canal. Se preservan las
ondas completas y se igualan longitudes antes de añadir ruido. Con A desde
rol 0 y B desde rol 2, la atenuación relativa en cada origen es
`[1, 0.47, 0.27, 0.15]` y el retardo en cuadros es `[0, 1, 2, 1]`.
B se escala además por 0,75. Se suma una única perturbación xorshift32 de
amplitud 0,002 por rol. Se limita la suma final a ±1. Se registran energías,
saturaciones y huellas de cada contribución y de la mezcla final. No se
descarta un caso saturado ni se cambia su ganancia después de medir.

Cada A se ensaya sola y junto a B. Cada B se calcula sola una vez por grupo.
Se esperan 196 escenas completas o 54 rápidas. Por escena se ejecutan las
cuatro rotaciones y los dos órdenes inversos de entrega. Hay 4704 o 1296
ensayos de cuatro salas entre las tres políticas. El subconjunto rápido
conserva exactamente las escenas, duraciones y perturbaciones del completo.

Mismo contrato de competencia **hipotética** de [array_onnx.md](array_onnx.md).
Se reutilizan los tres modelos en CPU por mezcla idéntica. Primaria a 0,40
y P12 a 0,90 en f32. `primary` es la referencia calculada sobre la misma
mezcla. `desk_p12` equipa sólo escritorio y `all_p12` las cuatro salas.
En cruce local simultáneo prevalece la primaria intacta. No hay disparos
forzados, ASR, permisos, recibos, ejecución ni promoción de política.

### Medidas y límites

* Informar por control, origen, mezcla y posición temporal los cruces
  acústicos, detecciones y cesiones de la tubería, publicaciones claras,
  ambiguas y múltiples, y cambios al invertir el orden. Para el primer cruce
  indicar si su bloque toca A, B, ambos o ninguno. Son marcas de cuerpo
  de frase, no de palabra. El fondo de B comienza antes del cuerpo anotado
  y no tiene final independiente. Ninguna marca identifica al hablante.
* Comparar las políticas a mezcla constante y A+B frente a A y B solas a
  orden y rotación constantes. Informar separadamente aumentos y pérdidas
  y la aparición de un evento si ninguna fuente individual lo producía.
  La reutilización de una B en varios pares no aumenta la exposición de B.
* En cada estrato, horas sintéticas de escena equivalen a la suma de cuadros
  de escenas únicas por 0,08 / 3600, sin multiplicar por micrófonos, brazos,
  rotaciones ni órdenes. El numerador promedia las ocho repeticiones de cada
  escena. Separar el relleno externo de la duración suministrada. El tiempo
  sin relleno sigue incluyendo márgenes de los WAV de origen. No se dividen
  activaciones completas por una duración que excluya parte de la evidencia.
  No sumar tasas entre conjuntos ni extrapolar falsos positivos por hora en
  la instalación.
* Una nueva activación no dirigida, un nuevo contacto de una cita, una
  publicación múltiple o un cambio por orden es un contraejemplo para
  revisar. No se deducen acciones accidentales ni riesgo porcentual en casa.
  Faltan transferencia acústica y ruido reales entre salas, reverberación y
  DSP de cada micrófono, dinámica y reproducción de TV, variación de voces
  rioplatenses, conversación prolongada sin reinicios y trayectorias reales.

## Reproducción en Linux

Desde el checkout limpio, usar un archivo nuevo fuera de Git por ejecución.
Las dos rutas de los bancos se validan contra `rebind_reads.BANKS`. Se
verifican también los WAV, la primaria, P12, sus dos frontales adyacentes,
los SHA externos de Silero y de la biblioteca ORT y las fuentes antes y
después de la medición. La referencia `primary` se construye en la misma
corrida porque los controles tienen ondas distintas del ensayo de pedidos.

```sh
python tests-v2/voice_lab/array_controls.py "$TUNE" "$GUARD" "$OUT" \
  --onnx "$MODELS" "$ORT" "$VAD_SHA" "$ORT_SHA" --p12 "$PROBE"
```

Agregar `--full` para el inventario completo y `--group-recovery` únicamente
en una réplica independiente para ensayar la recuperación experimental.
El lanzador ejecuta Cargo sin red, con un job, limita ORT a CPU y borra las
trazas intermedias. El JSON contiene el identificador del protocolo
`a831e31936f5eeedad9fefff9e3315149efbfb79` y los SHA de plan, traza, salida
nativa y modelos. Las trazas completas se sustituyen por resúmenes y
huellas de los scores. El informe conserva los identificadores sintéticos
y los intervalos anotados sin texto ni muestras.

### Consulta del informe

* `summary.strata` separa banco, mezcla y tipo de control. En `by_origin` se
  fija la sala de A y, para B sola, la de B. `summary.by_control` desglosa
  la clase y posición temporal. `summary.paired` compara cada mezcla con sus
  dos controles individuales bajo idénticos órdenes y posiciones. No sumar
  estos recuentos como si fueran observaciones independientes.
* `crossed`, `detected` y `published` cuentan réplicas con al menos un evento.
  `detections` y `emissions` cuentan eventos individuales. `raw_p12_trials`
  observa la cabeza cruda sin restringirla a escritorio. `versus_primary`
  señala presencia adicional o perdida a mezcla constante. `order_changed`
  cuenta pares con distinta sala, cantidad, ambigüedad o marca de reserva al
  invertir las entregas, sin premiar que cambie el orden de la lista.
* `per_scene_hour` usa horas sintéticas y promedia las repeticiones de cada
  escena. `extra_frames` es la diferencia con el mayor WAV de esa escena,
  incluidos el desplazamiento inicial y el relleno adicional. `results`
  permite revisar cada control y cada sala. `timing` mide el fin del primer
  bloque sobre el umbral respecto del comienzo anotado de cada cuerpo. El
  índice de cuadro comienza en cero. `boundary` significa que los canales
  del primer cruce simultáneo tocan conjuntos de cuerpos distintos.
* `summary.signal` cuenta canales y muestras saturadas de las escenas
  renderizadas, incluyendo aportes reutilizados en mezclas. `levels` detalla
  por rol el RMS, pico y muestras al límite de cada aporte y del resultado,
  más el pico previo a limitar la suma. La escala de amplitud es 1 000 000
  para fondo de escala digital.
