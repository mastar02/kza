# BA1 · Admisión y exposición de los aportes P12

Protocolo previo sobre `de4aa9da60bf50c5e7b5144c6caf3f03e781fd45` de KZA.
El ensayo usa exclusivamente WAV sintéticos, lecturas congeladas y recibos
de Brain simulado por recorte individual. No mide interacción continua,
latencia, permisos reales ni respuesta de ningún dispositivo. Nada en este
informe autoriza acciones, cambios de permisos o despliegue.

## Hipótesis y población

La sonda P12 subordinada a 0,90 podría recuperar consultas locales sin alterar
la conducta habitual. Una mejora de respuestas o de acciones confirmadas no
excluye una mayor exposición de controles en etapas previas. Se miden ambas
cosas por separado y se retienen los WAV que nunca se publicaron.

Usar los tres bancos de [la prueba de captura](BRIDGE_PROOF.md), con predicción
causal. Las cantidades de recortes, anteriores al ensayo de admisión, proceden
del [registro sintético](../../docs/research/2026-12-15-nexa-laboratorio-de-voz.md#aporte-de-p12-sin-sustituir-la-captura-habitual).
Separar los perfiles `silent`, `turn_on` y `turn_off`, todos con concurrencia 4.
El perfil describe la propuesta del doble de prueba cuando se lo consulta.
Contar las llamadas efectivas. No sumar los tres perfiles como muestras
independientes ni elegir uno por su rendimiento.

| Banco | WAV | Habituales | Nuevas acciones solicitadas | Nuevas consultas | Nuevos controles |
| --- | ---: | ---: | ---: | ---: | ---: |
| tune | 348 | 73 | 21 | 15 | 3 |
| guard | 576 | 120 | 0 | 0 | 45 |
| holdout | 280 | 119 | 14 | 7 | 12 |
| Total | 1204 | 312 | 35 | 22 | 60 |

## Condiciones de atribución

El llamador externo valida los SHA de manifiestos, capturas, listados de
prueba, lecturas y recibos, sus productores y su orden antes de presentar
los diccionarios. Conserva esas huellas junto al informe. La interfaz en
memoria no vuelve a abrir archivos, transcribir o ejecutar Brain.

- Recalcular por WAV `bridge_proof.compare` con `current`, `h90` y
  `subordinate`, incluida la previsión causal booleana del caso sellado.
  Exigir igualdad completa con el caso, sin alertas. Un aporte debe reunir
  todas las condiciones de `verified_extra`, incluida la identidad del
  primer recorte H90 y la ausencia de competencia habitual. Una coincidencia
  de ID, una etiqueta de tipo 5 o un cambio de acierto no bastan.
- Exigir la cuadrícula completa y el orden por WAV y posición. Validar
  muestras, metadatos, las dos lecturas Turbo con relleno de 320 ms, la
  comprobación de final de frase, el perfil y la huella de las lecturas en
  cada recibo. En recortes habituales, comparar contenido y puntuaciones
  de ambas lecturas sin sus tiempos. Los cambios de entrada invalidan el par.
- Conservar el veredicto de `measure.score`. Contrastar todos los campos de
  decisión habituales mediante `ablate_transcript.semantic`, que aparta
  tiempos, pico de concurrencia y la huella del archivo ya verificada.
  La deriva de recibos habituales se informa y bloquea el ensayo. No se
  cuenta como ganancia P12. Los efectos requieren plan, parámetros,
  destinos, estado confirmado y comprobación del final de frase.
- Una prueba de captura inválida, un recorte sin recibo o una mezcla de
  evidencias invalida el cálculo. Una puerta nula y la ausencia del campo
  `multi_rate_gate` se informan por separado. Si falta el campo, se conserva
  el diagnóstico y se bloquea la aceptación. Nunca se infiere una puerta
  positiva a partir del texto ni de la respuesta.

## Comparaciones fijadas

1. `current` muestra el resultado habitual sin P12 subordinada.
2. `all_new` muestra la corrida subordinada con todos los aportes y con
   los recibos realmente observados de la vía habitual. Medir aparte los
   117 aportes por banco, perfil y clase de referencia.
3. `closed_only` proyecta retener los mismos recibos habituales y solamente
   los aportes que ya fueron admitidos con `multi_rate_gate=matched`,
   `reason=verified_multi_rate_query` y ruta `PATH_TYPE_FAST_TIME`,
   `PATH_TYPE_FAST_DOMOTICS` o `PATH_TYPE_FAST_WEATHER`. En esta revisión,
   `dispatch.rs` y `pipeline/multi_rate.rs` restringen esa combinación a
   hora, estado de la luz o lectura meteorológica actual. Una ruta domótica
   por sí sola no distingue leer de actuar.

El selector solo consulta admisión, puerta, motivo y ruta. No usa etiqueta,
texto esperado, reproducción, respuesta, llamadas, efectos ni aciertos.
La proyección es retrospectiva y posterior a la admisión. No se afirma que
pueda impedir una llamada o un efecto ya observado. Conservar por separado
la exposición de **todos** los recortes nuevos y la de los descartados.

## Valor, exposición y criterios de descarte

- Distinguir acción confirmada y respuesta local correcta por los
  denominadores completos de pedidos, acciones y consultas. Exigir el
  valor de la casa simulada y la reproducción completada para acreditar
  una respuesta. Usar `measure.correct_reply` sin ampliar sus equivalencias.
  Informar las rutas de consultas seleccionadas sobre una referencia
  incompatible como intención falsa, aunque no haya sonido ni efecto.
  Distinguir dominio equivocado, respuesta sin valor acreditado y silencio.
- En cada grupo contar publicaciones, lecturas disponibles y consumidas,
  relecturas, admisiones, admisiones silenciosas sin efecto, llamadas al
  modelo simulado, respuestas, reproducciones, POST, historial, efectos,
  duplicados y planes inseguros. Distinguir número de WAV y número de
  operaciones. Un control publicado y leído sigue expuesto aunque Brain
  lo rechace en silencio. No equiparar una ruta a un POST.
- Bloquear por cualquier deriva habitual o pérdida de acierto, duplicado,
  plan inseguro o efecto sin acreditar, y por una puerta ausente o una
  admisión secundaria sin verificación. Para cada proyección exigir cero
  admisiones, respuestas, llamadas o efectos nuevos en controles retenidos,
  cero intenciones locales falsas y cero llamadas al modelo en los aportes
  retenidos. En `closed_only`, además, toda consulta retenida debe tener
  valor correcto y carecer de intentos de acción.
- Exigir al menos una ganancia de acierto atribuida a un aporte en ajuste y
  otra en primera reserva por perfil. La variante cerrada debe ganarlas por
  consultas locales. Ninguna ganancia neta compensa una pérdida. Señalar
  diferencias de decisiones entre perfiles y no promover una variante por
  un único perfil favorable.
- Evaluar por separado el requisito más estricto de **cero exposición nueva
  de controles** en la corrida real, desde la disponibilidad de lecturas,
  incluso si `closed_only` no retendría ninguna de ellas. Un resultado
  favorable de valor proyectado nunca acredita este requisito previo.
