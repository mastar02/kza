# WE4-W · Ventana sintética con voz previa y cierre en silencio

Propuesta de diagnóstico fijada sobre `4df0a8c3` antes de ejecutar WE4-W.
WE3 ya señaló en BA15 un posible caso con edades 1 y 6 al cruzar y
vencer. Esto es exploración sobre el mismo banco. Se busca un techo de
ventanas candidatas, sin atribuir aciertos ni estimar frecuencia en casa.

## Universo y salida

Evaluar **todas** las ondas de BA15 que satisfacen la entrada de WE3 en
`current`, incluidas las rechazadas y los controles. El integrador verifica
el inventario, la caché y los cuadros con `addressed_inputs.load` y
`rearm_proof_inputs.signal` según `ONSET_GATE.md`. La función pura
`wake_quiet_probe.evaluate(ticks, event)` repite `wake_onset_gate.describe`.
Un error de vinculación, longitud o dominio interrumpe el ensayo con
`experiment.Invalid`. P12, etiquetas y transcripciones no participan.

La salida contiene `qualified`, `reasons` y tres índices absolutos de
cuadro de 80 ms desde cero. Sólo cuando no hay motivos de rechazo se
devuelve `start = fire − 24`, `fire` y `end = fire + 16`. El intervalo
`[start, end)` incluye el disparo y los 15 cuadros siguientes completos.
Son 40 cuadros, 51.200 muestras a 16 kHz. Al rechazar, los tres índices
son nulos. No rellenar, buscar otro inicio, concatenar ni recortar.

## Reglas congeladas

1. Exigir un solo candidato WE3 en la onda y que llegue a evaluación
   (`multiple_candidates`, `no_fire`). Estos motivos terminan el análisis.
   Se mantiene la espera nativa de 3 a 10 cuadros y su máximo. Una meseta
   sobre el umbral cuenta una vez. Tras bajar de 0,55 f32, volver a
   alcanzarlo hasta el disparo inclusive veta por `bank_return`.
2. Todos los predicados WE3 deben pasar al cruce (`cross_rejected`).
   Al disparo, el único rechazo debe ser `no_recent_vad`
   (`fire_not_recency_only`) y la última voz debe tener exactamente **6**
   cuadros de edad (`vad_age`). Exigir tres VAD ≥ 0,35 en los últimos
   15 anteriores al disparo (`preroll_vad`).
3. La primera voz de ambas ventanas de 24 debe coincidir (`onset_moved`).
   Desde ella hasta la última voz anterior al cruce exigir una sola racha
   ininterrumpida de VAD ≥ 0,35 (`split_voice`). En los 36 cuadros
   anteriores a la ventana del cruce que estén disponibles, rechazar
   cualquier voz así marcada (`earlier_voice`). Es más restrictivo que
   buscar una cláusula omitida de cuatro cuadros con tres audibles en
   `prefix_guard.rs:11–21,81–106`. Un hueco de VAD puede ser natural.
4. Exigir los 15 cuadros completos posteriores (`short_tail`) y energía
   S16 distinta de cero en cada cuadro desde el inicio de la ventana del
   cruce hasta el cierre inclusive (`digital_blank`). Desde el primer
   cuadro tras la última voz previa al cruce, incluido siempre el propio
   cruce, hasta el cierre, exigir VAD < 0,20 (`vad_return`) y RMS
   estrictamente menor que 1,8 veces el piso (`level_return`). Los
   cuadros de espera y de disparo usan el piso causal antes de cada
   cuadro. Desde el disparo más uno se usa el piso resultante de incluir
   el disparo elegible. Aplicar también el descenso de piso del endpoint
   al tercer RMS inferior, con factor estricto 0,85 y mínimo 0,0006.
   Reexaminar todo el tramo posterior con el menor piso alcanzado.
   Cálculos y umbrales en f32. Si no hay voz por nivel ni VAD, no entra
   en juego el ajuste por pico de voz.
5. Informar los vetos observables, incluso simultáneos. La falta de
   cuadros para abrir o cerrar nunca autoriza completar una ventana.
   Contabilizar entradas, ventanas calificadas y motivos por separado.
   Retener un resultado nulo si todos fallan. No ajustar la regla a BA15.

## Diferencias con 2.5.51 y límites

`crates/nexa-audiod/src/runtime.rs:1175–1254,2516–2536` exige voz en
los cinco cuadros recientes al vencer. Aquí se aísla la pérdida de un
cuadro de frescura y se añaden vetos conservadores. El disparo se copia
sin que el endpoint lo observe. Por eso se comprueba expresamente junto
con la espera (`runtime.rs:2739–2741,2864–2899,2916–2929,2992–3002`).
Se estudia sólo el cierre con voz previa y 1.200 ms sin voz posterior
(`endpoint.rs:110–120,241–256,299–311,332–349`). Una nueva voz en el
disparo o al cuadro siguiente puede mezclarse aunque después haya
silencio. La unicidad en la onda completa es un veto retrospectivo.

La continuidad observable es la del vector completo vinculado al evento.
Los cuadros carecen de sello de procedencia y de reloj físico. No se
deducen de ellos continuidad de dispositivo, propiedad del prefijo,
reproducción, reservas, competencia, autorización ni disponibilidad del
verificador. El resultado nunca habilita apertura, publicación o acción.
No se simulan las consecuencias de ocupar captura, desplazar otro turno
o retirar conversación ambiental. Una ventana favorable sólo permite
plantear otro contraste sintético con verificación independiente.
