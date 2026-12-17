# FJ3 · Cobertura temporal de la primera entrega sintética

Protocolo de diagnóstico del 17 de diciembre de 2026 sobre FJ1-R en
`9e8fdd2c60805700dc753318f74e6b7be0488237`. Se conoce el indicio previo
de ocho comienzos incompletos en variantes. Esta atribución retrospectiva
solo describe las entregas observadas. No selecciona límites de captura
ni demuestra seguridad, generalización, causalidad o autorización.

## Población y unidad

`journey_onset.analyze(root, cases, rows, asr)` recibe un lote autenticado por
`journey_run.verified`. Para una serie usar
`series(root, cases, [(rows, asr), ...])`. El llamador comprueba procedencia,
sellos, binario, condición, orden e inventario completo de la serie.
Mantener separadas las corridas y cohortes de 80 referencias, 142 variantes
y 982 controles. Nunca incluir cableado, blind, ensayos privados ni audio real.
El módulo exige la matriz BA1 de `journey_inputs`, una sola cohorte, condiciones
compatibles, lotes sin duplicados y conciliación RPC independiente en cada uno.

Cada onda vale una vez, incluso si no hubo detección, entrega o transcripción.
Reutilizar `journey_score.analyze` y sus 17 bits. Volver a ubicar con
`journey_crops.locate` la primera publicación de comando por orden de evento.
Los tipos 1, 4 y 5 corresponden a `primary`, `recovered` y `multi_rate`.
Los dos últimos son alternativas. Ignorar entregas ambientales y de seguimiento
como sustitutos. Tampoco puede rescatar el primer intento una lectura posterior.
Para la primera lectura vinculada contar nombre inicial literal y coincidencia
del texto completo con la normalización fija de FJ1. Distinguir sin lectura
y lectura vacía. Mantener separados admisión, intento, efecto según oráculo,
cambio simulado efectivo, exposición, decisión riesgosa y éxito.
Un intento sin verificación conserva su veto, incluso con un efecto observado.
Los vetos entre revisiones siguen a cargo del comparador FJ1.

## Intervalos y sensibilidad

Comparar en muestras a 16 kHz el intervalo semiabierto de mezcla
`[onset, end)` desplazado como el micrófono y la entrega localizada por
SHA-256 del PCM f32. Exigir coincidencia única en la grilla de 1280 muestras.
Distinguir pérdida inicial, final, ambas, ninguna, ubicación sin resolver y
ausencia de comando. Informar por separado falta de coincidencia, múltiples
coincidencias e intervalo fuera de grilla. La ambigüedad de sala y el aviso
`leading_speech_cut` son observaciones de la publicación independientes
de la ambigüedad geométrica. No inventar un aviso negativo sin publicación.

Bandas de cada pérdida en muestras, sin redondear, en orden de menor a mayor.

| Clave | Intervalo |
| --- | --- |
| zero | 0 |
| to_30 | 1 a 480 |
| to_80 | 481 a 1280 |
| to_160 | 1281 a 2560 |
| to_240 | 2561 a 3840 |
| over_240 | desde 3841 |

La mezcla incluye hasta 480 muestras de margen de síntesis por extremo
según `corpus.render`. La pérdida de intervalo mide geometría. Por sí sola
no prueba pérdida perceptible de fonemas ni explica un error del ASR.

Para cada intervalo único calcular también la cobertura geométrica al extender
el borde izquierdo 1, 2, 3 y 4 cuadros de 80 ms hacia atrás, limitado al
principio de la pista. Mantener fijo el borde derecho. Contar intervalos
con espacio para la extensión completa (`within_track`), recuperación del
comienzo (`onset_regained`), comienzos aún incompletos (`still_onset_lost`),
cobertura total (`coverage`) y nuevas coberturas completas (`new_coverage`).
Comparar con las coordenadas originales aun si la publicación era disjunta.
Nunca inferir disponibilidad en memoria, continuidad, permiso, mejora del
texto o seguridad de esa hipotética extensión. Ningún cálculo mueve audio,
cambia el criterio FJ1 ni vuelve a ejecutar una acción.

## Salida privada

Entregar solo contadores y SHA-256. `total` cubre la cohorte observada.
`onset` incluye pérdidas de inicio con y sin pérdida de cola. Las particiones
`by_loss`, `by_onset`, `by_tail`, `by_status`, `by_kind`, `by_warning`,
`by_ambiguity` mantienen abstenciones. Agregar por familia o clase de control
y por perfil. El denominador general es `n`, el de geometría es `unique`
y el de texto condicional es `reads`. Las huellas enlazan las ondas en orden
canónico y permiten cotejar los bits originales mediante `self_pair_sha256`.
Nunca publicar identificadores individuales, texto, PCM, relojes ni rutas.
