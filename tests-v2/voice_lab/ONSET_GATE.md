# WE3 · Apertura acústica del banco de ritmo en BA15

Diagnóstico descriptivo de una señal sintética de BA15 ya verificada. El llamador
obtiene el evento de `runs["current"][id]` mediante `addressed_inputs.load` y
vincula su registro de caché al WAV correspondiente con
`ticks, _ = rearm_proof_inputs.signal(record, event, raw_s16le)`. Entrega
`wake_onset_gate.describe(ticks, event)` sólo si hubo al menos un cuadro del
banco con puntuación ≥ 0,55, todos los de la primaria quedaron bajo 0,40 y no
hubo detección, publicación ni otra incidencia contada. P12 queda fuera del
cálculo. La salida no incluye etiquetas, identificadores, texto ni muestras.

La reconstrucción parte en reposo con un único reloj sintético continuo.
El resultado es condicional a que los cuadros hayan estado disponibles.
Los sellos nativos de continuidad, la actividad de otras salas, las ventanas
de reproducción y el arbitraje no se observan en estos datos. Una discrepancia
entre un pase acústico y la falta de apertura queda sin explicar. Ningún
resultado predice una orden, permisos o una respuesta.

## Lectura de las posiciones

Todos los índices parten de cero y cada cuadro dura 80 ms. `bank_crossings`
incluye cada cuadro en umbral o por encima. En `candidates`, un alto en reposo
inicia un registro. Sin voz previa queda en `no_prior_vad` y el cuadro siguiente
puede volver a intentarlo. Con voz se programa `due` a 18 cuadros de la
primera voz retenida, con espera de 3 a 10 cuadros desde `cross`. Durante la
espera se acumula el máximo `score`, incluido el propio cuadro de evaluación.
`peak_frame` conserva su primera posición y `cross_score` la fuerza inicial.
Un alto en `fire` no abre una segunda espera. Si la señal acaba antes, queda
`unfinished`. En ambos casos sin evaluación, `fire`, `at_fire`, `lost` y
`recovered` quedan nulos. Un `fire` es una comprobación prevista de inicio,
incluso si se rechaza.

`at_cross` aplica los mismos criterios descriptivamente al cruzar. `at_fire`
los evalúa tras la espera. Ambas ventanas cubren `[start, end)`, excluyen el
cuadro en curso y conservan hasta 24 cuadros. `age` es la distancia en cuadros
a la última voz de la señal, incluso si ya salió de la ventana. Vale 1 para
el cuadro anterior y es nula si nunca hubo voz. `first_voiced` es el índice
absoluto de la primera voz **retenida**. `ok` exige cero motivos de rechazo.
`lost` enumera motivos nuevos y `recovered` los que desaparecieron, sin
atribuir una causa única ni contar una recuperación de pedido.

| Motivo en `reject` | Predicado que falla |
| --- | --- |
| `short_history` | Hay menos de 24 cuadros previos. |
| `no_prior_vad` | Ninguno alcanza VAD 0,35. |
| `short_lead` | Hay voz y aparece en los primeros cuatro cuadros. |
| `loud_head` | Uno de los dos primeros RMS alcanza el límite de silencio. |
| `no_recent_vad` | Los últimos cinco cuadros carecen de voz. |
| `sparse_vad` | Hay menos de cuatro cuadros de voz. |
| `no_strong_pair` | Faltan dos cuadros consecutivos con voz y RMS ≥ el mínimo. |

Con motivos en `at_fire` se informa `onset_rejected`. Si todos pasan se
informa `acoustic_pass`. Se cuentan todos los predicados observables, aunque el
productor sólo necesite el primer incumplimiento. Al desaparecer toda voz
también deja de aplicar `short_lead`.

Referencia `a7811cff` en `crates/nexa-audiod/src/`. La espera y el inicio
siguen `runtime.rs` líneas 1175–1254 y 2516–2536. El percentil 20 sigue
`dsp.rs` líneas 48–82 con redondeo f32 en cada operación. Se usan los últimos
125 RMS elegibles con VAD menor que 0,20. Cada uno se añade después de
evaluar el cuadro, igual que en `runtime.rs` líneas 2739–2741 y 2992–3002.
