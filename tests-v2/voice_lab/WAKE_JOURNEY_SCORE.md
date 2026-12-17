# WN7-M · Sentido de la orden en las ondas sintéticas de FJ1

Protocolo previo a la comparación del 17 de diciembre de 2026 UTC. Se pregunta
si WN6 conserva más encendidos y apagados completos que WN5 en las mismas
ondas de [FJ1](FUNCTION_JOURNEY.md), fuera de los dos bancos de transferencia
de [WN6](WAKE_POSTERIOR.md). Los tres conjuntos BA1 se han utilizado antes.
El ensayo mide sentido, sin determinar habitación, dispositivo, autorización,
recibo ni ejecución. Ningún resultado habilita acciones en la casa.

## Población y contrato

`summarize(cases, observations)` opera en memoria. El llamador autentica
manifiestos, archivos, pesos y réplicas, comprueba las huellas del PCM
sin cabecera y mantiene separadas las medidas de cómputo. Validar la grilla
y anotaciones de `function_journey.load(root)[0]` en orden canónico de
`tune`, `holdout` y `guard`. No abrir `blind` ni consultar otros bancos.
Conservar exactamente 1.204 ondas, una sola decisión por onda y modelo.

Cada fila de la lista de observaciones contiene únicamente `id`,
`pcm_sha256`, `trace`, `wn5` y `wn6`. Comprobar orden, unicidad y formato
de las huellas. La huella de los bytes PCM16 difiere conceptualmente de la
del archivo WAV registrada en el caso. Esta función no puede calcular una
a partir de la otra. Exigir una única traza [WN5-E](WAKE_COMPLETE_WINDOW.md)
sin relleno ni cola extra y con la longitud en muestras del manifiesto.
Usar el validador de [WN5-S](WAKE_COMPLETE_SCORE.md). Sin cierre las dos
lecturas deben ser nulas. Con cierre, cada una es una tupla o lista de
tres probabilidades float finitas entre cero y uno, en orden `on`, `off`,
`reject`, con suma a distancia máxima 1e-6 de uno. Invalidar discrepancias.

## Primera decisión

Aplicar WN5-S sin puerta adicional, umbral inclusivo de 0,99 para cada
sentido. Cualquier otra salida o la falta de cierre es una abstención.
La referencia de transcripción, el objetivo, el perfil y la cobertura del
recorte jamás alteran la propuesta. Sólo después se evalúa su corrección.
Exigir que el recorte incluya íntegros los intervalos de referencia
`[onset, end)` en muestras. Contar los cortes inicial y final por separado.

- De 80 referencias, evaluar 18 encendidos y 12 apagados. Reservar como
  subgrupo literal sólo las seis referencias de f02, sin sus variantes.
- De 142 variantes, evaluar 44 encendidos y 36 apagados. Agrupar `on` y
  `room_on` como encendido, `off` y `room_off` como apagado.
- Separar los otros 112 pedidos de los 982 controles de FJ1. Los 1.094
  casos juntos cuentan como controles para la decisión de sentido. Una
  propuesta en cualquiera de ellos es una exposición, incluso si el
  objetivo original requería otro cambio de estado o una respuesta oral.

## Pares, grupos y vetos

Mantener las celdas de [WN6-P](WAKE_POSTERIOR_PAIRS.md). `before` corresponde
a WN5 y `after` a WN6. Incluir por modelo abstenciones totales, sin ventana
y tras cierre, inversiones, exposiciones, positivos incompletos, motivos y
desfase de señal respecto del final anotado. Registrar aciertos completos
ganados, perdidos, conservados y ausentes en ambos sobre todos los elegibles,
sin quitar del denominador los casos fallidos antes del clasificador.

Informar total, 222 pedidos, 110 elegibles, otros pedidos, controles de FJ1,
literal y desgloses por cohorte, familia f01 a f12, clase de control,
partición, voz por índice local dentro de cada partición, perfil y sentido
objetivo. La huella global de observaciones conserva el orden incluido
el identificador de cada fila. La de decisiones cubre las dos listas
ordenadas de propuestas. No emitir textos, identificadores de fila,
nombres de voz ni detalles de audio.

Vetar WN6 por cualquier exposición, inversión o propuesta incompleta,
incluidas las que ya cometía WN5. Vetar también una sola pérdida de acierto
completo en una de las seis ondas literales aunque otras mejoren. Exigir
ganancia estricta en número de aciertos completos tanto en las referencias
como en las variantes por separado. El llamador descarta además diferencias
entre réplicas. No seleccionar épocas o umbrales con esta evaluación.
