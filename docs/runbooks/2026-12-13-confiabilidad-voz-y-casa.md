# Si Nexa no responde o la casa no cambia

Primero mirá la sala, el estado de Home Assistant (HA) y el último recibo. Que el
servicio esté activo solo indica que su proceso sigue vivo. Una orden puede
haberse ejecutado aunque falle el parlante. **Antes de repetirla, comprobá el
estado del dispositivo.**

Esta guía describe las versiones que incorporan los diagnósticos por sala y los
recibos por dispositivo. En versiones anteriores algunos campos aparecen como
`?` o `unknown`. Significan que falta telemetría.

## Ubicar el corte sin grabar audio

Desde el checkout, con el alias SSH de la cuenta de ejecución configurado, usar
la sonda pasiva una vez. Lee metadatos, toma dos muestras y resume categorías
del journal. No abre un stream de audio ni envía acciones a HA.

```sh
bash deploy/nexa/watch-audiod-arch.sh --once
```

Anotar versión, hora con zona y sala. Comparar **incrementos** entre muestras
del mismo proceso. Los contadores vuelven a cero al reiniciar. En el panel,
**Casa → Micrófonos** requiere lectura del hogar y de diagnósticos.

| Síntoma | Indicador | Qué verificar |
| --- | --- | --- |
| Una sala dejó de escuchar | `stale=1`, edad de trama de al menos 2 s, sin tramas nuevas o en recuperación | Revisar primero el silencio total. En captura activa son esperables unas 12,5 tramas/s de 80 ms por sala. Verificar puerto, dispositivo ALSA, reconexiones y errores USB del mismo instante. |
| Hay tramas pero todas son ceros | RMS sostenido en cero y cambios en `watchdog_reboots` | Distinguir ceros digitales de ruido bajo. El watchdog usa tramas completas y limita los reinicios a cuatro por hora por sala. Un fallo de inferencia con señal presente se investiga por separado. |
| Las salas reciben pero nadie contesta | `command_subscribers=0` o `voice_stream=offline` en el estado de brain | Verificar conexión al socket de audio, permisos y cambios de `stream_losses` y `subscribe_failures`. Un suscriptor por sí solo no demuestra que brain esté procesando voz. |
| Se detectó la activación pero no hay turno | **Actividad de voz** y contadores de brain | Separar detección, recorte, selección de sala, entrega, transcripción y admisión. Confirmar el problema con frases conocidas antes de tocar umbrales. |
| La orden figura pero no se oyó la respuesta | **Salida de voz**, fallos y reintentos de apertura | Contrastar `playback_degraded_rooms` con los errores de ALSA y del puerto USB. Una salida queda degradada hasta completar una reproducción. Verificar el recibo antes de repetir. |
| Se oye la respuesta pero nada cambia | Aviso de HA, **Diagnóstico → Acciones recientes** y detalle por dispositivo | Distinguir acceso denegado, datos vencidos, permisos, dispositivo fuera de servicio y efecto sin verificar. |

La ausencia de actividad durante un silencio intencional es esperable. Si el
diagnóstico del panel lleva 12 s sin actualizarse, volver a consultar la fuente.
La sonda estima tramas/s con tiempo monótono. En versiones antiguas calcula la
edad desde el último dato de cada sala, aun si todas se detienen juntas.

## Si el micrófono recibe y el parlante falla por USB

El XVF3800 puede entregar tramas mientras su canal de control rechaza la
preparación de la salida. Comparar el puerto de la sala en el panel con el que
informa el kernel en `usb_set_interface failed (-71)`. Una prueba de apertura y
preparación de ALSA sin enviar muestras no acredita que haya sonido audible.

- Si ambas aperturas de una reproducción devuelven `EPROTO`, audiod espera al
  menos 30 s y cinco segundos de quietud antes de consultar el canal de control.
  La evidencia caduca a los cinco minutos. Una apertura posterior exitosa la
  invalida. El intento nuevo nunca repite la orden ni reproduce el audio anterior.
- Dos errores de E/S al leer la ganancia permiten retirar la captura de esa sala.
  Una activación, voz o seguimiento durante el sondeo invalida el resultado.
  Tras cerrar el PCM se comprueban el puerto, el modelo y otras dos lecturas.
  Solo un fallo de E/S persistente permite restablecer ese dispositivo. Un
  dispositivo ocupado, un permiso insuficiente o una espera agotada no bastan.
- Si la captura tampoco arranca, tres fallos consecutivos sin señal disparan
  primero la recuperación habitual del firmware. Si falla y el canal de
  control sigue con errores de E/S se permite la misma comprobación USB.
- El restablecimiento USB tiene un límite de un intento por sala y hora y
  comparte el máximo de cuatro intentos de recuperación por hora del proceso.
  Una reproducción activa lo impide. Al reabrir se reaplica la configuración
  de la sala. El contador `watchdog_reboots` incluye los restablecimientos.
  La alerta del parlante requiere una reproducción completa para despejarse.

Si persiste, revisar el cable y el puerto de la sala según el
[diagnóstico del XVF3800](2026-07-25-diagnostico-mic-mudo-isocronos.md).
No reiniciar el concentrador compartido, que también conecta otros equipos.

## Leer la actividad de voz

En **Observabilidad → En vivo**, con permiso para leer conversaciones,
mirá la tarjeta más reciente. Si Nexa pide repetir un fragmento privado
o nombrar la habitación, solo se proyecta ese aviso fijo mientras está
vigente. No se agrega la frase al historial. En **Conversaciones**,
**Actualizar turnos** permite distinguir lo reconocido, lo que respondió
Nexa y el recibo de cada acción. La salida de audio finalizada no acredita
que el parlante esté conectado ni que se escuche en la sala.

En **Casa → Micrófonos → Actividad de voz**, el pico de activación permite
comparar salas aunque no haya un turno en el historial. Esperá 15 s sin
llamar a Nexa, decí el nombre y una sola pregunta de estado. Mirá el pico
y los contadores después de la actualización del panel, que consulta cada
5 s. Ese pico corresponde al detector principal. Si queda por debajo
del umbral, revisá también el [detector adicional del escritorio](#detector-adicional-del-escritorio).
Una señal que superó el umbral todavía puede pasar por filtros o no aportar voz útil.
Si no hubo frase, contrastá también el estado de captura y los descartes.
Los eventos `near-threshold wake score` están limitados a uno cada tres
segundos por sala y pueden omitir el máximo.

El pico toma hasta 188 puntuaciones de bloques de 80 ms procesados en los
últimos 15 s de esa captura. Excluye el eco reconocido y los bloques durante
el recorte de una orden. Incluye señales que luego pueden bloquearse.
Se actualiza con la siguiente trama sin demorar el indicador de captura.
Se mide el tiempo de procesamiento. Si se acumulan más de 188 bloques y
se procesan de golpe, el pico puede omitir un máximo anterior de esos 15 s.
La cifra se redondea para mostrarla. El umbral se compara antes de redondear.
No representa volumen, probabilidad ni número de pedidos. Cada sala conserva
en memoria solo puntuaciones y tiempos para esta medición. La ventana se
reinicia con la captura y se oculta si los datos vencen, la sala deja de
recibir audio o se silencia. El panel necesita lectura de casa y diagnóstico.
Ver `recent_peak` y `a_subthreshold_peak` en las pruebas.

- En **Casa → Actividad de voz**, los bloques filtrados duran 80 ms.
  `guard_blocked_frames` registra señales que llegaron al umbral pero
  quedaron fuera tras varios descartes de audio en esa sala.
  `playback_blocked_frames` registra señales sin evidencia suficiente
  de interrupción durante la reproducción. Se excluyen el eco ya identificado
  y los bloques de una captura de orden en curso. Una frase o un ruido
  pueden sumar varios bloques. No sumarlos a las activaciones ni usarlos
  para contar pedidos o personas.
- `detected` cuenta activaciones acústicas. `no_speech` e `incomplete`
  describen recortes sin voz útil o sin final válido. `yielded` indica que
  una sala cedió la prioridad. La otra sala puede terminar sin voz útil.
- `selected` identifica una activación elegida. `recovered` es la parte de
  `selected` rescatada tras el descarte de otra sala. No sumarlos. El panel
  muestra ambos en **Actividad de voz**. `published` y `dropped`
  indican entrega al canal o descarte. Estos contadores excluyen conversación
  ambiental y seguimientos. Una publicación aún puede fallar en etapas posteriores.
- En **Sistema → Daemons y ML**, mirar el canal y los turnos en
  `nexa-brain`, y las salas y segmentos en `nexa-audiod`. Los segmentos
  publicados por el servicio de audio también incluyen audio ambiental y
  seguimientos. No compararlos directamente con los turnos admitidos.
- Si el inicio de la voz cruza el límite de los 1,2 s previos a la activación,
  audiod puede conservar hasta 720 ms más para transcribir un pedido. El
  máximo anterior era de 400 ms. Para ampliar ese margen hace falta una
  pausa de al menos 160 ms, evidencia de voz contigua y marcas de captura
  continuas. Si no se puede verificar, se conserva la regla anterior. No se
  suma al audio de una interrupción. El límite del recorte sigue en 7 s.
  En los pedidos ordinarios, `onset_frames` muestra las tramas adicionales.
  Para un disparo tardío ya en silencio, `voiced_level` considera la energía
  de dos tramas de voz consecutivas dentro de los 1,2 s originales. Excluye
  picos aislados y todo el prefijo extra. No cambia el volumen transcrito.
- En brain, `unverified_wake` cuenta activaciones sin evidencia suficiente.
  `queue_full` indica saturación. Cada sala admite una transcripción y una
  espera, con 10 s desde la recepción para completar la admisión. Una
  activación descartada no reemplaza el turno en curso.
- Cada seguimiento requiere la última activación admitida de esa sala y
  de la misma sesión de captura. El audio envía su referencia efímera
  (`follow_up_of`). Una nueva detección consume la oportunidad anterior,
  incluso si pierde el arbitraje o falla el reconocimiento. Una referencia
  ausente o distinta no habilita el seguimiento. Si se intercaló un ruido,
  repetí «Nexa» antes del pedido. Para actualizar o revertir, mantener
  juntos `nexa-audiod` y `nexa-brain` de la misma versión.
- Si el modelo local devuelve la pregunta completa como respuesta, Nexa
  puede pedir que la reformules. Compara palabras sin distinguir acentos
  ni puntuación, admite que falte el nombre al inicio y conserva los saludos
  breves. Los recibos de acciones tienen prioridad sobre el texto del
  modelo. En respuestas por partes, la comparación solo retiene un posible
  eco inicial dentro del límite de 1024 bytes por segmento.
- Si Whisper separa «Nexa» como «Next up,» al principio, se exige activación
  acústica propia y destino explícito para luces, aire y escenas, salvo el
  [encendido o apagado local sin competencia](#luz-de-la-sala-y-conjunto-con-cosmos).
  El resto de los pedidos ambiguos se descartan o piden aclaración. Con esa
  transcripción también se exige la sala al consultar estados. Las consultas
  son de solo lectura. Un veto del reconocedor
  o una puntuación no finita bloquea el turno incluso si llegó texto.
- La suscripción tiene 3 s para abrirse y reconecta con esperas de 250 ms a 2 s.
  Un corte invalida el contexto de seguimiento. Para volver a hablar, nombrar a Nexa.
- Si la apertura del parlante falla por un error transitorio, audiod puede
  reintentar **una vez** tras 120 ms, antes de emitir muestras. Una escritura
  fallida o un cierre de audio fallido no se repiten.

En `utterance endpoint`, los pedidos ordinarios y recuperados pueden incluir
`quiet_start_ms` y `quiet_end_ms`. Se cuentan ventanas completas de 20 ms
desde cada extremo del recorte, con energía RMS por debajo del umbral original
`level_threshold`. Se omiten las medidas si faltan datos del detector, el
umbral es inválido o la captura dura menos de 20 ms.
Incluyen el inicio extra si lo hay. Si todo quedó por debajo del umbral,
ambos pueden abarcar la captura completa. No sumarlos. Un inicio en cero
indica energía en la primera ventana, pero no demuestra que falte una palabra.
`near_limit_samples` cuenta muestras con amplitud absoluta de al menos 0,99.
Un valor alto sugiere revisar la ganancia. No prueba por sí solo saturación.
Son métricas de diagnóstico. No modifican el recorte, el arbitraje ni el
volumen y no se calculan para el canal ambiental o los seguimientos.

En `NLU route resolved`, el campo opcional `state_check` explica el filtro de
consultas sin nombre verificado. Se muestra el primer impedimento en orden.
`shadow_present` indica una segunda transcripción. Por debajo de 0,60
también cuenta una salida que solo contiene signos de puntuación.
En el rango habitual se consideran las palabras. `insufficient_evidence`
agrupa los controles de vigencia, confianza y temporizadores.
`below_state_floor` indica que la activación no alcanza el mínimo de
0,60 y que tampoco se cumplen los requisitos de la excepción local
[desde 0,55](#pregunta-breve-con-activación-acústica). No confirma
que el texto haya sido una pregunta.
`outside_pattern` no cumple la forma exacta o la admisión de la ruta local.
`eligible` aún puede descartarse si la sala está ocupada. Revisar también
`admitted` y `reason`. Este campo no incluye texto, estado ni dispositivo.

Si la ruta preliminar es de conversación pero solo se reconocen «Nexa» y
una palabra, sin corroboración y con `avg_logprob` menor a −1,10, el motivo
`weak_named_fragment` indica que Nexa pide repetir el nombre y la orden. Es
una respuesta local. No se consulta al modelo generativo, no se ejecuta una
acción y no se conserva la frase en el historial. Una transcripción en
conflicto o un temporizador activo impiden esa respuesta (`fragment_vetoed`).
La ruta registrada
por el clasificador describe la decisión inicial. Para saber qué ocurrió
finalmente, mirar también el motivo, la admisión y el recibo.

Un conteo alto de activaciones sin validar no mide cuántos pedidos humanos se
perdieron. Para medirlo hace falta una serie conocida de intentos por sala. No
guardar grabaciones, transcripciones, credenciales ni identificadores personales
en reportes de diagnóstico.

### Detector adicional del escritorio

**Estado** `proposed` · 2026-12-15 · Nexa v2. Ensayo operativo reversible
para la rama de confiabilidad. Queda pendiente medir el resultado con la voz
de los usuarios. Se mantienen los permisos de la casa y de revisión local.

En el escritorio hubo pedidos que llegaron completos al micrófono, pero la
activación principal no alcanzó el umbral. Otros disparos llegaron al terminar
la frase. Que haya tramas USB recientes no demuestra que se haya entendido
la orden. Las pruebas con voces sintéticas también encontraron frases sin
nombre que superaron el umbral. Por eso se conserva el umbral principal y se
descarta usar como órdenes los textos de conversaciones o del archivo.

La opción queda apagada por defecto. En la sección `[audio]` de la configuración
privada, con `parakeet_model` vacío y antes de `[audio.ma1260_connection]`,
la opción de prueba para una sola sala es

```toml
multi_rate_wake = { room_id = "escritorio", verifier_model = "stt/nemo-parakeet-tdt-0.6b-v3" }
```

- En esa sala, dos instancias adicionales del mismo detector procesan
  versiones de la señal alargadas un 10 % y un 20 %. Solo buscan el nombre.
  La detección de voz y la transcripción reciben el sonido original.
  Si falta un modelo opcional al iniciar, sigue el detector habitual.
- La ruta adicional pide al menos 0,55, nunca menos que el umbral de la
  sala, inicio separado, marcas continuas y voz sostenida. No interviene
  durante una reproducción, un seguimiento o una reserva. Un disparo
  principal de cualquier sala tiene prioridad durante el recorte y la
  verificación. El intento adicional no puede hacer ceder al principal.
- Se comparan Parakeet y Whisper en KZA. Ambos deben reconocer «Nexa»
  al inicio y coincidir en todas las palabras, admitiendo diferencias de
  acentuación y puntuación. Se comprueban también la puntuación de la orden,
  la confianza de Whisper, la antigüedad y la gramática. El margen de
  silencio para Parakeet es de 320 ms por extremo. El verificador tiene
  1,8 s. Si falla, queda vacío o vence, se descarta el intento.
- Para actuar solo pasan el encendido o apagado de la luz, el color con
  permiso RGB y el conjunto explícito de la propia habitación. Para leer
  se admiten «¿cómo está la luz del escritorio?» y «¿qué hora es?».
  En 2.5.24 también se ensayan «decime la hora», «¿qué hora tenés?»,
  «¿cómo está la luz?», «¿qué brillo tiene la luz?» y «¿qué temperatura
  hace?». Estas formas nuevas exigen al menos 0,60, una activación sin
  competencia y un origen inequívoco. Los dos motores deben conservar la
  pregunta directa, sin citas ni otra cláusula. Para preguntas de sí o no
  sobre la luz de la propia sala se exigen signos de pregunta en la primera
  lectura. La temperatura exterior actual usa el estado meteorológico local
  configurado. No se consulta el pronóstico ni se ajusta el aire.
- Para «por favor, prendeme la luz» y variantes locales se requieren las dos
  interpretaciones directas, idéntica operación, grupo o luz inequívocos
  con permiso, origen único y al menos 0,60. Solo se admite una fórmula de
  cortesía. Se descartan las capturas con habla inicial cortada. Esta regla
  no enciende Cosmos. Las formas breves existentes sin sala necesitan 0,60
  y activación única para cambiar una luz. Si no lo cumplen pueden pedir
  sala. El color ambiguo se descarta. La vía adicional no permite control de
  climatización, escenas, programaciones, modelo conversacional, un segundo
  pedido ni interrupción de otro turno. Ver `pipeline/multi_rate.rs` y las
  pruebas `room_lighting::multi_rate_queries` y `multi_rate_switches`.
- En **Sistema → Daemons y ML**, `multi_rate_admitted` y
  `multi_rate_rejected` cuentan las decisiones de admisión del detector
  adicional. `multi_rate_disagreement` cuenta el subconjunto de descartes por
  palabras distintas. No sumarlos otra vez. Si no hay decisión, revisar los
  descartes de audio, la cola y los fallos de transcripción. Los contadores
  no incluyen texto. La actividad del detector no prueba una acción. Para
  confirmarla usar el recibo de Home Assistant. Los turnos de esta vía no
  muestran el texto de la voz en el historial ordinario. Las consultas
  privadas no desplazan los recibos. El permiso de revisión cifrada es aparte.
- Para verificar sin mover equipos, desde el escritorio decir «Nexa, ¿cómo
  está la luz del escritorio?» una vez, esperar 15 s y repetir con una pausa
  breve después del nombre. Comparar la sala, el pico principal, la selección,
  la verificación y la admisión. Una frase de prueba negativa debe ejercitarse
  en simulación aislada, nunca con dispositivos reales.
- Para deshabilitar la prueba, quitar la opción con respaldo. Antes de
  volver a una versión que no conoce la clave, restaurar la configuración
  compatible. Verificar que no haya ediciones posteriores y conservar
  propietario y modo. Promover y revertir el paquete completo por el
  instalador habitual. Los reinicios vacían los recortes cifrados en memoria.

La evidencia reproducible está en `crates/nexa-audiod/src/wake_bank.rs`,
`crates/nexa-audiod/tests/room_pipeline.rs`, `crates/nexa-brain/tests/e2e/room_lighting.rs`
y `crates/nexa-brain/tests/e2e/light_color.rs`. Los resultados sintéticos no
establecen la tasa de aciertos de una persona en la sala.

### Interrumpir la respuesta desde la misma sala

**Estado** `accepted` · 2026-12-14 · Nexa v2 en la rama de confiabilidad.
El pedido es poder hablar mientras Nexa responde, incluso antes de que
termine la frase. La detección anterior solo interrumpía por energía
sostenida. Una activación acústica podía llegar durante una locución, perder
el inicio del pedido y dejar que la locución siguiera.

Con `audio.barge_in_enabled`, se corta una sola reproducción de la sala
que está capturando si se acepta una activación acústica o se reconoce voz
local sostenida. Se mantiene también la vía original por energía. La vía de
voz requiere tres de cuatro tramas de 80 ms con probabilidad de voz de al
menos 0,85 y RMS de al menos 0,0024 y el doble del piso local. Con probabilidad
de al menos 0,95 y RMS de al menos 0,005 y el doble del piso bastan dos
tramas consecutivas. Durante la respuesta, una activación de puntuación
inferior a 0,85 requiere además voz en la trama actual o un inicio de voz
limpio inmediatamente anterior de esa misma reproducción. Se mantienen
las restricciones del detector de activación.

Si hay coincidencia con la salida reciente de esa reproducción se descarta la
trama como evidencia de interrupción o de activación. Se envía silencio a
ambos detectores durante esos 80 ms para que la propia voz del parlante no
provoque una detección posterior sobre ruido. También se excluye de los
segmentos de audio y se conserva su duración como silencio si el pedido
ya estaba abierto. Se comparan hasta 640 ms de salida reciente en
memoria, incluso en las dos primeras tramas tras el cierre. Si ambas voces
se parecen demasiado puede perderse una sílaba del usuario. Sin la opción
de interrupción no se aplica el filtro. No se modifican el umbral de activación, los
modelos, los permisos ni la selección de la sala.

Solo si el corte se produjo, el próximo pedido con activación acústica
puede recuperar hasta 640 ms de voz inicial de esa interrupción, dentro
del límite de 1,2 s previo a la detección. La oportunidad vence a los
960 ms, al cambiar de reproducción o al cerrar la captura. Esas muestras
quedan fuera del cálculo de prioridad y del audio de ambiente y seguimiento.
Cortar una frase por sí solo no autoriza a ejecutar otra orden. Si la orden
anterior ya fue enviada, se conserva su recibo. No se la repite ni se la
deshace.

En el registro de audiod, revisar `barge-in triggered`, motivo `wake`,
`voice` o `energy`, y `playback cancelled` con motivo `barge_in`.
En `wake word detected`, `interruption_frames` cuenta el inicio recuperado.
El tiempo `ttfa_ms` se calcula al completar la primera escritura, ahora en
paquetes de hasta 40 ms. No mide cuándo se oye el sonido en la sala.

En el procesador, un recibo de la misma reproducción con
`interrupted_by_barge_in=true` y `completed=false` produce
`TTS playback interrupted` y `Voice turn cancelled` con motivo `barge_in`.
El historial conserva `playback_status=cancelled` y los recibos de acciones.
El corte no suma `voice_failed` ni habilita la segunda orden breve de luz.
Un error de transporte `Cancelled` no acredita una interrupción. Un recibo
de otra reproducción o con ambos indicadores activos se trata como error.
Si el canal de envío se cierra antes de la última trama, el procesador
espera hasta 350 ms por el recibo dentro del plazo del turno. Si falta,
registra un fallo de tiempo de espera. El límite corto no se aplica al
vaciado normal del parlante después de enviar la última trama.
Probar con `playback_stop` y `a_barge_in_preserves_the_action` en nexa-brain.

Se descartó bajar el umbral general de energía porque también haría más
probables los cortes por eco. La comparación no identifica personas y puede
fallar con reverberación o voces que se superponen. Cubren el contrato los
tests de `barge_in`, `echo`, `grpc` y `room_pipeline` de nexa-audiod.
Validar en una sala interrumpiendo una respuesta con una consulta de
estado, sin ejecutar acciones físicas.

### Recuperación entre salas

**Estado** `accepted` · 2026-12-14 · decisión del responsable de KZA para
Nexa v2, aplicable a las consultas de estado y al control de luces, aire y
escenas revisadas. No reemplaza la selección habitual de un único micrófono.

Cuando dos micrófonos oyen el mismo pedido, el más fuerte puede terminar
sin habla o sin un final válido. Descartar automáticamente la otra captura
pierde el pedido. Usar la ubicación del micrófono restante puede encender
una luz en otra habitación. Se eligió recuperar una única captura completa
con «Nexa» y sala explícita, independientemente de cuál termina primero.
Si falta la sala, Nexa pide repetir el pedido con el destino. No elige la
sala de origen, no abre seguimiento ni consulta al modelo generativo.

Por ejemplo, «Nexa, prendé la luz del living» puede seguir a los controles
habituales de permisos. «Nexa, prendé la luz» requiere aclaración. Las
escenas necesitan un nombre local revisado y un calificador como «del
living». Si hay una pregunta de estado, solo se consultan datos recientes.

Las activaciones deben empezar a no más de 1,5 s de distancia. La captura
completa puede esperar en memoria hasta 2,5 s, con un límite de 8 s desde
su activación. Una nueva activación, el cierre de su captura, la reproducción
durante la espera, la cola llena o el vencimiento invalidan la reserva. Si
el otro micrófono completa su captura, conserva la prioridad. Ni el silencio
manual ni un fallo de ese micrófono liberan la reserva. No se rescata cuando
compiten tres o más salas. El recorte posterior a la activación dura como
máximo 5 s de audio. Se exige evidencia acústica y de transcripción válida
con menos de 10 s desde la activación al admitir el turno. El contador de
recuperadas mide selección en audio. Para conocer el resultado posterior,
revisar la admisión y el recibo de la acción.

La implementación y las pruebas están en `crates/nexa-audiod/src/arbiter.rs`,
`crates/nexa-audiod/tests/room_pipeline.rs`, `crates/nexa-nlu/tests/router.rs`
y `crates/nexa-brain/tests/e2e.rs`.

### Sala incierta y audio elegido

**Estado** `proposed` · 2026-12-15 · Nexa v2. Prueba reversible de la rama
de confiabilidad para 2.5.23. Sigue vigente la restricción de recuperación
entre dos salas. No se habilita el rescate de tres o cuatro.

Un micrófono lejano puede detectar el nombre antes que el cercano. Un golpe
también puede producir el mayor pico de la casa. Para comparar las señales
se toma el nivel sostenido durante tres bloques de 80 ms con probabilidad de
voz de al menos 0,50, relativo al umbral de ruido de cada sala. El comienzo
puede aprovechar hasta dos bloques previos contiguos y verificados. No se
modifican las muestras entregadas al reconocedor. Se conserva evidencia de
las otras capturas aunque hayan cedido antes de la elección.

Si hay competencia, para inferir una habitación se exige evidencia de voz
en todas las capturas y una ventaja de amplitud de al menos √2 sobre la
siguiente. En caso de duda, el audio aún puede servir para una consulta o
un pedido con destino propio. El indicador `ambiguous_source` impide usar
la ubicación del micrófono como destino. No concede permisos. En un empate,
«prendé la luz» necesita aclaración. «Prendé el escritorio» conserva sus
comprobaciones de nombre, destino, permisos y capacidades. Una orden con
varias partes se comprueba completa antes de empezar. No se abre una
ventana de seguimiento local a partir del empate.

En una instalación con varias salas revisar tanto la selección como la
admisión y el recibo. Un audio publicado una sola vez puede requerir una
aclaración. En el [banco de cuatro salas](../../tests-v2/voice_lab/ARRAY.md)
se simulan las activaciones, la actividad de voz y las desconexiones. Para
revertir, volver al paquete anterior completo con el instalador de KZA.
Evitar mezclar un proceso de audio nuevo con un receptor que ignore el
campo de sala incierta. Antes de reiniciar, terminar las comparaciones
privadas útiles.

**Extensión propuesta para 2.5.24** · 2026-12-15. Si al menos tres
micrófonos compiten y el que tenía la mayor evidencia vuelve a activarse,
descartar su máximo anterior podía ocultar también el de otra sala. Se
conservan los dos valores más altos de salas distintas por categoría
(voz sostenida que cedió y pico rechazado). Se excluye la sala propia al
decidir. Los valores heredados permiten vetar una captura y nunca acreditan
su ubicación. La memoria queda acotada a la elección activa, que puede
alargarse si hay varios solapamientos seguidos. Se descartó guardar un
historial de todas las capturas. Ver `arbiter::tests::retrigger`.

### Segunda orden de luz en la misma sala

**Estado** `accepted` · 2026-12-14 · decisión del responsable de KZA para
Nexa v2. Complementa la recuperación entre salas y no cambia sus requisitos.

Al repetir una orden, el detector puede marcar una nueva activación aunque
el reconocedor omita el nombre. Se perdía una frase local bien formada.
Permitir cualquier orden posterior podría cambiar otra habitación por error.
Se eligió una sola oportunidad para encender o apagar la misma luz, durante
ocho segundos desde que finaliza la respuesta hablada.

1. La orden inicial debe empezar con «Nexa», ser directa y encender o apagar
   la luz predeterminada de la misma sala que escuchó el pedido. El destino
   debe ser único. Home Assistant tiene que confirmar todos los efectos y el
   reproductor completar la respuesta. Un envío aceptado sin confirmación,
   una escena, una orden compuesta o una recuperación entre salas no habilitan
   esta excepción.
2. Para la siguiente captura de esa sala se acepta, por ejemplo, «prendé la
   luz», «apagá la luz» o «encendé la luz del escritorio». Un conjunto
   configurado con Cosmos queda excluido de esta excepción. El detector
   puede clasificarla como una nueva activación o un seguimiento. Se exige
   una orden completa de encendido o apagado, con la misma luz, evidencia
   acústica y transcripción claras. No se aceptan preguntas, negaciones,
   pronombres sueltos, escenas, frases compuestas ni cambios de sala por esta
   vía. Si hay otra transcripción, debe coincidir.
3. La captura debe ser posterior a la respuesta y la admisión debe terminar
   antes de los ocho segundos, también dentro de la ventana general. Si se
   pierde el canal de voz, cambia la época de captura, la sala está ocupada
   o hay un temporizador sonando, no se recupera la orden. La oportunidad
   se consume al iniciar el reconocimiento, incluso si este falla o la
   frase se rechaza. No hay encadenamiento ni interrupción de otra respuesta.
4. En los eventos, `confirmed_light_followup` indica admisión, no éxito del
   dispositivo. El recibo conserva el resultado. El texto recuperado no va a
   la conversación, al modelo generativo ni al registro de transcripciones.
   Ante `unverified_light_followup`, repetir el nombre y el pedido completo.

Tras encender o apagar una luz por la ruta directa, el seguimiento nativo
sin nombre queda limitado a este control y a consultas independientes de
hora o estado con ruta local. Esas consultas también consumen la oportunidad.
Para iniciar otra orden sin esperar, comenzar con «Nexa». Una expresión
rechazada en este seguimiento se descarta sin emitir sonido. Esto evita
interpretar una orden abreviada
en el micrófono equivocado si se actuó sobre otra sala. El control de brillo
y de tono conserva su seguimiento general. Una nueva activación que ya
cuenta con evidencia suficiente por sí misma sigue la admisión ordinaria.
Una captura en la cola no hereda permisos vencidos. Si la suscripción se
corta durante el reconocimiento, `stale_voice_stream` descarta las
recuperaciones y los seguimientos pendientes. Las órdenes independientes y
la petición de detener un aviso conservan su verificación habitual.

Las reglas están en `crates/nexa-brain/src/pipeline/followup.rs` y
`dispatch.rs`. Las pruebas en `crates/nexa-brain/tests/e2e/light_followup.rs`
usan Home Assistant simulado y verifican los envíos por ambas vías.

### Luz de la sala y conjunto con Cosmos

**Estado** `accepted` · 2026-12-14 · Nexa v2. Decisión del responsable
de KZA. Precisa el destino al nombrar solo el escritorio y complementa la
regla de la segunda orden. Antes ambos pedidos podían apuntar a la misma
luz, y el nombre de activación separado podía dejar una orden local sin
destino. No se infiere el conjunto a partir de todo lo que haya en una sala.

| Pedido con activación directa | Destino autorizado |
| --- | --- |
| «Nexa, prendé la luz» o «Nexa, apagá la luz» | Luz predeterminada de la sala que escuchó el pedido. |
| «Nexa, prendé la luz del escritorio» | Grupo de luces del escritorio. Cosmos queda como estaba. |
| «Nexa, prendé el escritorio» | Encender todo el grupo y después activar Cosmos. |
| «Nexa, apagá el escritorio» | Detener Cosmos y después apagar todo el grupo. |

Con el nombre reconocido como «Next up,» y un pedido completo de encender
o apagar la luz sin sala, se exige activación directa de al menos 0,60,
voz clara, una sola sala en la elección acústica, destino único y permiso
para esa operación. Si no hay esa certeza, pedir la habitación cuando sea
posible. Esta excepción no guarda audio ni habilita otra orden. Una
recuperación por competencia entre salas sigue exigiendo destino explícito.

El conjunto requiere una orden simple, directa y explícita con «Nexa»
o la separación «Next up,» ya admitida, voz clara y activación de al
menos 0,50. No se activa por recuperación, seguimiento, frase compuesta,
rutina o propuesta del modelo conversacional. En **Casa**, elegir
**Luces y Cosmos** y el botón para encender o apagar el conjunto. La TV
y los demás equipos quedan fuera. El estado mixto indica que las partes
no están todas encendidas ni todas apagadas.

También podés decir «Nexa, encendé el escritorio» o «Nexa, enciende el
escritorio». Si la transcripción marca la pausa con un punto después de
«Nexa», se admite el mismo pedido. El punto solo se admite en ese lugar
como separador del nombre exacto. No se unen dos órdenes.

Si el reconocimiento escribe «¡Nexa!» o «Nexa!» seguido de un espacio,
el signo de cierre podía desviar una orden completa al modelo conversacional.
La corrección se limita a un encendido o apagado directo en la sala del
micrófono. Exige voz clara y reciente, activación sin competencia, sin
segunda transcripción y coincidencia entre la frase completa y la gramática.
Para la luz local exige al menos 0,60 y un destino único. Para el conjunto
exige el nombre de la propia sala, su vinculación configurada y al menos
0,50. Por ejemplo, desde el escritorio, «¡Nexa! ¡Prendé la luz!» solo
enciende la luz y «¡Nexa! Apagá el escritorio» detiene Cosmos y apaga el
grupo. Esta corrección no se aplica a continuaciones, recuperaciones,
preguntas, otros nombres ni pedidos compuestos. Se conserva el texto
original para los controles de privacidad y seguimiento de la orden directa.
El motivo `exclaimed_light_switch` indica que se reconoció esta forma. Para
comprobar el efecto, revisar el recibo de HA por separado.

Si al pedir el conjunto aparece «aprende» en vez de «prendé»,
Nexa puede sugerir «encendé» en **Observabilidad → En vivo**. El aviso
no ejecuta ninguna acción ni abre una nueva ventana de seguimiento.

Si una frase queda para el modelo conversacional y este sugiere actuar,
se comprueban también las negaciones, preguntas y referencias de tiempo
antes del envío, incluso cuando la frase solo nombra la sala. Si se veta
la sugerencia, Nexa informa que no hizo cambios. Las consultas de estado
usan la lectura de HA. Si falta esa evidencia se evita afirmar un estado
a partir de una acción sugerida por el modelo.

Para aceptar una propuesta se necesita una activación directa con voz
clara y sin discrepancias entre reconocedores. El plazo de diez segundos
desde la detección incluye el reconocimiento y la espera del modelo.
Nexa comprueba que la frase completa determine por sí sola el dispositivo,
la operación y sus valores. Por ejemplo, ante «¿podés por favor poner la luz
al 40%?» se rechaza una propuesta de aplicar el 50% o de cambiar otra sala.
Una receta, una cita y un recordatorio no autorizan al modelo a actuar.
Si Nexa rechaza el pedido, repetir con equipo y sala explícitos o usar
**Casa**. Los atajos directos y el seguimiento de luz tienen sus propios
controles. Esta validación se limita a las propuestas del modelo.

«Tengo poca luz» y «está oscuro» pueden resultar en una propuesta de
encendido de la luz propia. Se rechaza toda propuesta de apagarla o cambiar
otro equipo ante esas frases. Por precaución, quejas con negación como
«no veo nada» o «estoy sin luz» no permiten inferir una acción. Pedir
«Nexa, prendé la luz» para encenderla. Esta protección depende del texto
reconocido. Una negación perdida en la transcripción sigue siendo un riesgo.

La vinculación es opcional en `ha-controls.toml`. Solo se configura con
el grupo predeterminado y un interruptor ya autorizados para ambas
operaciones. Los permisos individuales no se amplían. Sin vinculación se
conserva el atajo anterior de luz. Se verifica el plan antes del envío,
incluida la composición del grupo. Se ejecuta en orden con un único
identificador. Si falla una parte puede quedar un cambio parcial. Mirar los
recibos por dispositivo antes de repetir. No se reenvía ni deshace a ciegas.
La confirmación de HA describe el estado informado por las entidades.

Antes de volver a una versión que desconoce `room_lighting`, restaurar
la copia verificada de la política anterior y comprobar sus permisos.
Si hubo cambios posteriores, conciliarlos primero. Las pruebas de
`tests/e2e/room_lighting.rs` y `tests/e2e/light_followup.rs` de
`nexa-brain` aíslan estos casos de la casa real.

#### Preguntas de cortesía para el escritorio

**Estado** `accepted` · 2026-12-24 · Nexa v2. El responsable de KZA
autorizó tratar «Nexa, ¿me podés prender el escritorio?», «Nexa, ¿me
prendés el escritorio?» y «Nexa, ¿me apagás el escritorio?» como órdenes
directas solo desde el propio escritorio. La pregunta completa expresa
un pedido con destino explícito. Antes podía terminar en una respuesta
conversacional sin accionar el conjunto. Se mantiene la prohibición de
deducir este permiso de una propuesta del modelo o de una charla ambiental.

Se exige nombre, voz y destino inequívocos, silencio comprobado al final
y permisos vigentes para el grupo, cada luz y Cosmos. Rige el orden de
operaciones de la tabla anterior. Si la primera etapa no se confirma, la
segunda queda sin enviar. Revisar el recibo en **Casa** antes de repetir
una operación parcial. Sin vínculo con Cosmos, la pregunta no se convierte
en una orden para la lámpara. Se excluyen las citas, las negaciones, las
rectificaciones, los pedidos diferidos o compuestos y los seguimientos.

La implementación inicial exige una sola lectura primaria con «Nexa»,
activación de al menos 0,60 sin competencia, inicio conservado y cierre
interrogativo en la transcripción. Admite «me podés» con «prender»,
«encender» o «apagar», y «me prendés» o «me apagás», con «el escritorio»
y, opcionalmente, «por favor» o «porfa» al final. Si el reconocedor
omite el signo de cierre, esta vía no se activa. El motivo
`direct_desk_question` identifica la interpretación del pedido. Solo un
recibo confirmado acredita el resultado. La fecha del acuerdo no indica
qué versión está instalada.

### Color de las luces compatibles

**Estado** `accepted` · 2026-12-14 · Nexa v2. El responsable de KZA
eligió interpretar «amarilla» como amarillo RGB `[255, 255, 0]`. La misma
palabra figuraba en dos reglas incompatibles. Para pedir blanco cálido
usar «luz cálida». La temperatura y el color son controles diferentes.

- Por voz, decir «Nexa, poné la luz amarilla» en la sala o «Nexa, poné
  la luz amarilla del escritorio». Se puede agregar «al 40 por ciento».
  Hace falta una orden directa, nombre al inicio, luz y color inequívocos
  y evidencia suficiente. La sala implícita exige una activación sin
  competencia de al menos 0,60. Con destino explícito se exige 0,50
  además de los controles habituales. El permiso de repetir una orden
  breve de encendido no se extiende al color.
- **Variante propuesta para 2.5.24** · 2026-12-15. En una orden directa
  se admite también «poné amarilla la luz» y «poné amarillas las luces».
  Se aplica el mismo control RGB a ambas posiciones del adjetivo. Si
  falta la capacidad o se mezclan colores, comprobar que no se haya
  enviado una orden de encendido genérica. Ver `light_color.rs`.
- En **Casa**, abrir la luz, elegir un color y enviar. El selector empieza
  vacío. Para ofrecerlo y ejecutar se vuelven a comprobar el permiso
  `rgb_color` y la compatibilidad real (`hs`, `xy`, `rgb`, `rgbw` o
  `rgbww`). En un grupo se comprueba cada miembro. Un permiso exclusivo
  de temperatura o brillo no alcanza. Tampoco se agrega la operación a
  las escenas, programaciones, órdenes compuestas ni propuestas del modelo.
- Si falta confirmación del color observar el recibo y el estado de la
  lámpara. Algunas conversiones entre espacios de color dan tonos próximos.
  Un envío aceptado no acredita que se haya visto el color. Una frase
  incompleta o errónea no autoriza a encender como sustituto.

En una reversión a 2.5.18 restaurar primero la copia previa de la política
de controles de Nexa, después seleccionar la versión anterior. Comparar
la configuración vigente antes de restaurar para conservar cambios ajenos.
No hace falta cambiar Home Assistant. Evidencia reproducible en
`nexa-brain/tests/e2e/light_color.rs`, `nexa-ha/src/policy.rs` y
`tests-v2/e2e/specs/home.spec.ts`.

### Pregunta breve con activación acústica

La excepción de solo lectura se mantiene. El alcance de conservación
en la revisión privada se rige desde 2.5.19 por
[Pedidos y conversaciones con voces anónimas](#pedidos-y-conversaciones-con-voces-anónimas).

**Estado** `accepted` · 2026-12-14 · Nexa v2. Hasta la 2.5.15, si el
reconocedor omitía el nombre, todas las consultas por esta vía requerían
una puntuación de al menos 0,60. Una detección apenas inferior podía
descartar incluso una pregunta clara antes de verificar sus palabras.

Desde la 2.5.16 hay una excepción para puntuaciones de al menos 0,55
e inferiores a 0,60. Si falta el nombre, solo se puede contestar «cómo
está la luz» cuando se nombra la misma sala del micrófono que ganó.
La frase completa y la gramática deben coincidir. Se admite «del», «de el»
o «en el» para escritorio, living y hall, y «de la» o «en la» para cocina.
Se toleran mayúsculas, las tildes de la pregunta y los signos de
interrogación o un punto final. No se admite un prefijo, otra cláusula,
un alias de sala ni una segunda transcripción. Por ejemplo, desde el
escritorio se admite «¿Cómo está la luz del escritorio?». Para esta
excepción quedan afuera «¿Cómo está la luz?», «¿Está prendida la luz del
escritorio?» y «¿Cómo está la luz de la cocina?».

Además de las protecciones comunes de vigencia, confianza y actividad
de la sala, se exige probabilidad de silencio de 0 a 0,03 y
`avg_logprob` entre −0,45 y 0. El umbral configurado del micrófono se
sigue aplicando. Se eligió acotar la frase y el destino para recuperar
una lectura local sin ampliar las órdenes. También se consideró esperar
otro bloque acústico de 80 ms con puntuación de al menos 0,60. Se mantiene
una sola decisión sobre la activación original. Persiste el riesgo de
responder durante una charla que contenga la pregunta exacta.

A partir de 0,60 se conservan las formas de consulta anteriores con sala
explícita y confianza suficiente. En ambos rangos, la excepción
`acoustic_state_query` solo lee el estado autorizado. No habilita acciones,
seguimiento, revisión de audio ni envío al modelo generativo. Omite el
texto de la consulta en los eventos. La pregunta y la respuesta quedan
fuera del historial. La respuesta cierra cualquier ventana de seguimiento
de la sala, incluso los ocho segundos tras una orden de luz confirmada.
No se aplica al rescate entre salas.
Ver `lower_light_floor_requires_the_complete_local_question_and_clear_voice`
y `a_clear_question_missing_the_wake_spelling_can_only_read_fresh_explicit_state`
en `nexa-brain`.

Las siete formas originales llevan una sala al final, por ejemplo «del living» o
«en la cocina». También se reconoce la escritura separada «de el escritorio».

- «Cómo está la luz», «cómo están las luces» y «qué brillo tiene la luz».
- «Cómo está el aire», «en qué modo está el aire» y «a qué temperatura está el aire».
- «Qué temperatura hay».

También puede contestar una pregunta de sí o no si la transcripción tiene
los dos signos de interrogación, una única sala explícita y una estructura
exacta. Por ejemplo, «¿Está prendida la luz del escritorio?» o «¿El aire
del living está apagado?». Se admiten «prendida», «encendida» y «apagada»
para la luz, sus plurales para las luces y «prendido», «encendido» o «apagado»
para el aire. El estado puede ir antes o después del dispositivo con su sala.
Nexa dice el estado observado para evitar ambigüedad en el sí o el no. Sin
verificación del nombre, una afirmación como «Está prendida la luz del
escritorio» no recibe respuesta por esta vía. No se habilitan órdenes.

### Revisión local de pedidos y visitas

Esta sección describe la modalidad anterior, limitada a pedidos. Con
la confirmación adicional de [Pedidos y conversaciones con voces anónimas](#pedidos-y-conversaciones-con-voces-anónimas)
quedan reemplazadas sus condiciones de conservación y reinicio. Se
conservan aquí por compatibilidad y para interpretar registros anteriores.

**Estado** `accepted` · 2026-12-14 · Nexa v2. Se autorizó reutilizar
pedidos de las cuatro salas con consentimiento de quienes las usan,
cifrados en KZA durante un máximo de 24 horas. Las pruebas anteriores
sin audio no se pueden repetir. La revisión nace desactivada en una
instalación nueva. No requiere identificación de personas ni cambia la
configuración ambiental.

- En **Casa**, una cuenta de operación con `admin:manage` puede usar
  **Pausar y borrar audios** antes de recibir visitas. También está en
  **Acceso y sistema → Revisión de pedidos de voz**. Verificar el estado
  de pausa y que no haya aviso de persistencia. Un fallo de comunicación
  deja el resultado sin confirmar. Consultar o volver a pausar.
- La pausa cancela la comparación en curso y retira de la revisión los
  recortes, su clave y sus resultados. No borra los recibos de la casa
  ni apaga los micrófonos. Para privacidad de ambiente o silencio total
  usar los controles específicos de captura. Borrar una conversación
  confirmada también retira su recorte de la revisión.
- Para reanudar, **Acceso y sistema → Activar revisión** exige volver a
  confirmar el consentimiento en todas las salas y una revisión vigente.
  Una pestaña anterior a la pausa no puede reactivar la revisión con su
  estado viejo. Al cambiar el conjunto de salas se debe confirmar otra vez.
  Si falla el registro de la pausa, se descarta el audio en memoria pero
  podría volver a habilitarse al reiniciar. Resolver el aviso primero.
- Al reanudar, se comprueba que el audio entero sea posterior al permiso.
  La marca de la activación por sí sola no alcanza. El cálculo incluye
  el búfer negociado con ALSA, la cola de captura, el inicio de la frase y
  la voz recuperada al interrumpir. Si se pierde la continuidad o falta la
  marca de inicio, se omiten la segunda lectura y la conservación del pedido.
  El trámite ordinario de la orden se mantiene. Un emisor anterior sin
  esta marca también queda fuera de la revisión. En **Acceso y sistema**,
  el administrador ve cuántos intentos de guardar se omitieron por inicio
  sin verificar y cuántos podrían incluir audio anterior al permiso. Ambos
  contadores se reinician al pausar o reiniciar. No cuentan pedidos perdidos.
  El búfer de ALSA se redondea hacia arriba y se añade una trama de 80 ms
  de margen. La latencia interna del micrófono no se mide.
- Solo son elegibles pedidos de luz, clima, escenas o consultas de casa
  con activación directa, nombre inicial «Nexa», evidencia suficiente y
  ruta local admitida. La única excepción al nombre, aceptada el 2026-12-14,
  es «Next up,» al comienzo de una orden directa y clara de encendido o
  apagado de luz con sala explícita. Exige activación de al menos 0,50,
  luz única, confirmación de todos los efectos por HA y consentimiento
  todavía vigente al recibirla. Evita perder comparaciones cuando el
  reconocedor separa el nombre. No alcanza a Cosmos, al conjunto de la sala
  ni a pedidos sin sala con esa variante. Se mantienen el cifrado, la
  caducidad y la pausa. Quedan fuera los seguimientos, los rescates de otra
  sala, los textos en conflicto, la conversación, los rechazos y el canal
  ambiental. Un pedido puede contener sonidos simultáneos de la sala.
- En `nexa-brain` se conservan hasta 64 recortes en memoria, cifrados
  con ChaCha20-Poly1305 y una clave aleatoria por sesión. Vencen antes de
  las 24 horas y se pierden al reiniciar. Solo persiste la autorización
  delimitada a las salas en `household/local-command-review-v1` bajo
  el directorio de datos. No hay descarga o reproducción de esos audios
  por API. No se incorporan a índices, al historial ni a entrenamiento.
- Cada recorte se vuelve a transcribir en KZA en momentos sin pedidos
  activos ni pendientes de reconocimiento, con 160 y 320 ms de silencio al
  inicio. El servicio de voz verifica que las puntuaciones de cada segmento
  sean finitas antes de combinarlas. Se compara el resultado con la primera
  lectura normalizada. Si hay al menos cuatro pares completos y 160 ms
  coincide más veces y al menos en el 75 % de los pares, se prefiere ese
  margen. En los demás casos se prefiere 320 ms. El indicador mide
  coincidencia, no exactitud. La preferencia se recalcula al vencer o
  borrar recortes. Las comparaciones no pueden actuar en la casa ni
  volver a hablar. No ajustan modelos, palabras de activación o permisos.

El margen se usa en un único segundo intento de lectura local durante
un pedido nuevo. Requiere revisión activa, «Nexa» al comienzo, activación
de al menos 0,60, transcripción clara y una pregunta de estado que la
gramática no haya resuelto, con una variante breve de «cómo está», luz
o aire y sala explícita. Solo se puede consultar el estado si el segundo
texto identifica con claridad el mismo dispositivo en la misma sala.
Si no coincide, se pausa o tarda más de 650 ms, pedir aclaración.
Este intento transitorio no se conserva para medir coincidencias.

Si el pedido con «Next up,» no cumple la excepción local y la activación
alcanza 0,50 con voz clara, se puede pedir la habitación para una orden
breve de luz o una consulta de luz o aire. Algunos fragmentos de luz con
nombre pero con verbo o destino dudoso y puntuación inferior a −0,70
también piden repetir. Los avisos no cambian dispositivos ni dependen
del permiso de conservación.

Se eligió retención volátil para acotar la exposición. Se descartaron
grabar ambiente, guardar órdenes en disco y entrenar con transcripciones
sin verificar. Ver pruebas de `pipeline::review`, `command_review` y
`tests-v2/e2e/specs/review.spec.ts`. La autorización de una instalación
se verifica desde su control de operación, nunca a partir de este documento.

### Análisis de conversaciones y patrones de voz

Este análisis corresponde a los datos de la captura anterior. Para las
nuevas conversaciones consentidas ver
[Pedidos y conversaciones con voces anónimas](#pedidos-y-conversaciones-con-voces-anónimas).

**Estado** `accepted` · 2026-12-14 · Nexa v2. Se pidió integrar al
análisis cómo se separan las conversaciones y cómo se distingue la voz.
La revisión acordada es anónima y acotada. No amplía el consentimiento
para grabar, identificar personas, crear perfiles ni cruzar conversaciones.
Cada uso requiere el consentimiento correspondiente. Las decisiones sobre
cuándo se admite una orden de casa y la revisión cifrada de pedidos se
mantienen separadas.

**Cómo revisar desde el panel**

1. En **Observabilidad → Voces** o **Voces y consentimientos**, elegir
   **Analizar conversaciones**, una sala y **Consultar grupos**. Se requieren
   permisos de operación para revisar voces y administrar el sistema. La
   lista de salas usa el catálogo de Casa.
2. La vista toma hasta los 50 últimos registros vigentes agregados en esa
   sala. Muestra la hora local del dispositivo. Un grupo puede estar
   incompleto por el límite, un rechazo o un borrado. El orden de llegada
   puede diferir del de captura. Dentro de cada grupo se ordena por inicio.
3. **Leer** consulta una sola vista previa. Los avisos de repetición, cierre
   o frase breve orientan una revisión humana. Sin audio de referencia ni
   una transcripción verificada no se puede medir la tasa de errores de
   palabras. No se corrigen palabras ni se entrena con esos avisos.
4. Usar **Limpiar vista** para retirar la consulta. Al cambiar de sala,
   ocultar la pestaña, perder el canal o vencer el recibo se retiran los
   resultados. Limpiar la pantalla no borra los registros de origen. La
   opción **Pausar y borrar audios** afecta a pedidos de voz. La captura
   ambiental y el silencio total tienen controles propios.

**Cómo interpretar los resultados**

- El audio ambiental se segmenta con voz sostenida, silencios y un tope
  de 12 s. El clasificador comprueba la calidad y las señales de medios,
  incluida la reproducción declarada por la sala cuando está disponible.
  Cuatro tramos seguidos con voz casi continua desde una dirección estable
  pueden parecer un medio. La racha vence al cambiar de época de captura,
  retroceder la hora o superar 45 s entre inicios. No se toma una frase
  parecida al cierre de un video como prueba de su origen.
- El cerebro agrupa por sala y hasta 45 s entre inicios. El barrido espera
  otros 12 s de captura y 1 s de entrega para que llegue un tramo ya iniciado.
  Esa espera no extiende el intervalo de agrupación. Una continuación puede
  contener otra voz. Se preservan las dos líneas anónimas aunque compartan
  palabras en el borde.
- Un patrón repetido significa que la agrupación anónima existente figura
  al menos dos veces en ese grupo visible. La consulta usa únicamente
  metadatos de pertenencia vigente y pendiente, sin recuperar audios ni
  comparar vectores. Se omite la marca si hay vínculo, suspensión o
  procedencia dudosa. Los números empiezan de nuevo en cada grupo y
  consulta. La vista no estima una cantidad de personas.
- El agrupador de captura admite una distancia de coseno de hasta 0,38
  y exige margen de al menos 0,05 si hay dos candidatos. Se preservan
  los umbrales porque la fragmentación también puede ser efecto de
  recortes breves, ruido y voces superpuestas. Aflojar el criterio sin
  referencias verificadas arriesga mezclar voces. La identificación
  individual depende de su propio interruptor, un vínculo y consentimiento
  vigentes. Esta consulta no los modifica.

**Diagnóstico técnico**

`Ambient observation` separa `queue_ms` y `latency_ms`. Los trabajos
ambientales tienen 15 s totales desde su admisión en el cerebro.
`expired_in_queue` indica que se descartó antes de la inferencia.
`before_resume` indica que el inicio con su margen de audio pudo preceder
a la reanudación. Se protege el prefijo de 480 ms al inferir y escribir.
El límite de antigüedad de 2 s en el búfer del proceso se cuenta desde
la entrega del audio al programa. No mide el búfer físico del dispositivo.
En una discontinuidad se puede perder audio ambiental reciente para excluir
muestras pendientes. El detector de activación conserva su flujo.

Comprobar con `room_pipeline`, `ambient_e2e`, `ambient_conversation_e2e`,
las pruebas de `voice::captures`, `routes::voices::analysis`,
`frontend/tests/voiceAnalysis.test.ts` y `tests-v2/e2e/specs/obs.spec.ts`.
Usar datos sintéticos. No incluir muestras, vistas previas ni identificadores
reales en reportes o fixtures.

### Pedidos y conversaciones con voces anónimas

**Estado** `accepted` · 2026-12-14 · Nexa v2. Quienes usan las cuatro
salas aceptaron conservar en KZA, cifrados y hasta 24 horas, los pedidos y
las conversaciones para comparar el reconocimiento. Eligieron distinguir
«Voz 1», «Voz 2» y así sucesivamente solo dentro de una charla. Esta
decisión amplía el alcance de conservación únicamente con la nueva
confirmación. Reemplaza en ese modo las restricciones previas a ciertos
pedidos admitidos y al análisis de grupos antiguos. Mantiene intactas las
reglas para actuar en la casa.

**Operación**

1. En **Acceso y sistema → Revisión de pedidos de voz** elegir
   **Activar pedidos y conversaciones** con todos de acuerdo. Confirmar el
   indicador **Pedidos y conversaciones**. La instalación requiere
   permisos de administración, lectura y revisión de voces, lectura de
   conversaciones y control de ambiente. Una aprobación vieja de pedidos
   nunca se convierte sola. Al cambiar las salas hay que volver a confirmar.
2. En **Observabilidad → Voces → Analizar conversaciones**, elegir una sala
   y **Leer transcripciones privadas**. Las páginas muestran hasta 24 tramos
   con la primera lectura disponible y, si se obtuvo, la alternativa. Los
   cuatro permisos de lectura, revisión y administración se verifican de
   nuevo al consultar. Al terminar, cerrar la vista. El panel no descarga
   audio ni ofrece vincular estas voces a perfiles.
3. Antes de recibir visitas usar **Casa → Pausar y borrar audios**. Comprobar
   **Modo visitas**, sin errores de persistencia. La pausa borra la ventana
   privada, descarta sus claves e interrumpe el análisis ambiental. La
   pantalla en otro dispositivo puede tardar unos segundos en ocultarse.
   Nexa sigue atendiendo pedidos en vivo. Los recibos y el historial
   ordinario de pedidos admitidos son independientes. Para silenciar los
   micrófonos usar **Captura**. Para reanudar, repetir el primer paso.

**Alcance y límites**

- Se usan los intentos detectados, incluso los rechazados, y los tramos con
  habla que entrega la captura ambiental habilitada. No se reconstruyen
  sonidos perdidos ni se garantiza una grabación sin cortes. Se filtran
  ruido y medios detectados. El filtro puede equivocarse. Si falta el
  inicio verificable, se cruzó una pausa o se cambió la captura, se descarta
  el audio dudoso. El panel cuenta descartes, errores y lecturas diferentes.
- Las etiquetas son estimaciones locales. Se reinician al cambiar de sala,
  charla, captura, control o modelo, al interrumpirse la continuidad o
  tras unos 45 segundos sin habla. Una voz puede quedar sin asignar por
  brevedad, mezcla, incertidumbre o fallo del codificador. Se distinguen
  hasta ocho por charla. Nunca usar esa cantidad como censo de personas.
  El análisis evita identificar, alimentar perfiles o generar resúmenes
  permanentes. Se descartaron guardar perfiles comunes y comparar entre
  charlas.
- La ventana usa cifrado autenticado en memoria, con un máximo de 8192
  tramos o 768 MiB. Salen primero los más antiguos. Vence antes de 24 horas
  desde el inicio más temprano verificable, incluso con retrocesos de reloj.
  Al reiniciar desaparece el contenido. Solo un cierre ordenado y completo
  permite retomar la revisión sin revalidarla. Un cierre abrupto deja en
  pausa. En disco se conserva la preferencia, sin audio, textos ni claves.
  Una versión previa desconoce el modo privado. Antes de volver a ella,
  pausar y revisar por separado la captura ambiental y el uso de memoria.
- Una segunda lectura local espera un período sin pedidos y cede el turno
  a la voz en vivo. Nunca reproduce el audio ni repite acciones. Una
  diferencia entre versiones no demuestra cuál es correcta. Se descartó
  entrenar o reemplazar reglas automáticamente con hipótesis sin verificar.

**Criterio operativo** Con la revisión privada o las visitas, abrir una
charla libre requiere el nombre o una variante reconocida al principio.
Una detección acústica fuerte puede coincidir con una charla de la sala.
Esto reduce respuestas espurias y puede perder una pregunta si el texto
omite el nombre. Los pedidos comprobables de casa, las consultas locales
y los seguimientos válidos mantienen sus reglas. La comparación privada
no equivale al historial de respuestas.

Ver `pipeline::review::archive::tests`, `pipeline::review::speakers`,
`shutdown_tests`, `nexa-brain/tests/e2e/private_review.rs` y
`tests-v2/e2e/specs/private-review.spec.ts`. Validar la activación real
con los indicadores del servicio.

### Interpretar las lecturas en paralelo

**Estado** `proposed` · 2026-12-15 · Nexa v2. La vista de revisión privada
contrasta las lecturas disponibles sobre el mismo recorte. La gramática
local informa la intención y el destino que reconoce. Los cruces de 0,40
en el modelo habitual y 0,90 en el experimental P12 son referencias de
laboratorio. Reiniciar el detector al comienzo del recorte cambia su
historia. Ni el cruce ni el acuerdo entre motores validan el pedido.

La simulación del panel usa una casa ficticia de cuatro salas. Solo expone
un desenlace hipotético para lecturas con el nombre en una captura directa
apta. La gramática puede asignar el origen de una captura directa a una
orden de luz local. El panel nunca completa un destino ausente con otra
lectura. Separa la luz del escritorio
del conjunto con Cosmos y distingue el orden de encendido y apagado. No
consulta la instalación, no llama al modelo conversacional y no genera
recibos. Tramos ambientales, recuperados, secundarios, con recorte inicial,
de seguimiento, de origen incierto o de versiones sin origen identificado
quedan sin simulación. Los resultados desaparecen con la ventana privada.
La pausa para visitas y el límite de 24 horas siguen vigentes.

Las comparaciones locales ceden el turno al habla en vivo. En la candidata
2.5.24, cuando el intervalo mínimo entre las segundas lecturas ambientales
pendientes ya suma cinco segundos, la primera oportunidad de comparar un
pedido con el tercer motor puede adelantarse a esa cola. Los segundos
intentos de pedidos van primero. Si el tercer motor está ocupado o se
interrumpe, el reintento pierde esa prioridad. Se respeta el presupuesto
de caducidad más próximo en ambos relojes. Un resultado pendiente puede
perderse al reiniciar.

### Comparar canales y ajustes por pedido

**Estado** `proposed` · 2026-12-15 · Nexa 2.5.25. Una activación puede
contener el nombre y el objeto, pero perder el verbo o la sala. Antes de
cambiar el canal, la ganancia o el detector, separar esos problemas en la
vista privada de la sala. Rigen los permisos, la pausa y la caducidad de
[Pedidos y conversaciones con voces anónimas](#pedidos-y-conversaciones-con-voces-anónimas).

1. En **Analizar conversaciones**, localizar el tramo por sala y hora.
   Verificar su duración y origen. Comparar por separado el nombre inicial,
   las negaciones, el verbo, el objeto y el destino. Si faltan lecturas,
   distinguir una fila pendiente de un resultado vacío, rechazado por
   calidad, interrumpido, ocupado, agotado por tiempo o fallido.
2. Abrir **Comparar canales de este tramo**. Los bloques de 80 ms proceden
   del mismo intervalo y de la misma generación de captura. El canal activo
   clasifica los bloques para ambos lados. Se muestran la relación de
   potencias medias de voz y fondo, las muestras cerca del límite y los bloques
   íntegramente en cero. Si falta voz o fondo medible aparece un guion.
   Una relación mayor puede coexistir con saturación, eco o peor dicción.
   Los contadores de 2.5.24 eran globales. Es imposible reconstruir el
   audio alternativo a partir de esas cifras.
3. Para un pedido directo o del detector secundario de hasta siete segundos,
   con medidas de ambos canales válidas, abrir **Comparar ajustes de señal**.
   El trabajador local vuelve a leer el canal activo con Turbo en español,
   haz de cinco, sin vocabulario ni contexto. Se prueban el original,
   el ajuste de pico al 75 % y el pasaaltos de 100 Hz seguido del mismo
   ajuste. La ganancia nunca supera cuatro veces el nivel de entrada.
   Cada prueba vuelve a partir de la misma matriz de muestras. El primer
   resultado permite distinguir un cambio de preparación de un cambio de
   reconocedor. Las cifras de canal y las tres transcripciones representan
   pruebas distintas.
4. Comparar cada intención y destino hipotéticos. Un desacuerdo sobre el
   verbo exige revisar el reconocimiento. Si la sala es ambigua, no usar
   la intensidad por sí sola para asignarla. Un tramo ambiental sin pedido
   correlacionado puede ser una omisión. Se necesita una referencia
   independiente para contarla como tal.

El procesamiento espera al menos cinco segundos desde el último pedido y
da prioridad a las lecturas anteriores. Usa el modelo ambiental compartido
con baja prioridad. Las interrupciones y la falta de capacidad permiten
hasta tres intentos por ajuste. Cada resultado queda cifrado por separado
en la misma ventana, con un máximo de 512 bytes de texto. No se conserva
otra copia de audio. La pausa solicitada bloquea el ingreso y la consulta
privada aun mientras espera confirmar el cambio. Al borrar, vencer o
cerrar se pierden las comparaciones. No cambian la captura, el vocabulario,
la política de la casa ni la autorización de un turno.

Se descartó aplicar el filtro en vivo por su efecto en controles negativos.
Ver [resultados sintéticos](../research/2026-12-15-nexa-laboratorio-de-voz.md#comparación-de-señal)
y [receta reproducible](../../tests-v2/voice_lab/SIGNAL_VIEWS.md).

### Medición de niveles y pérdidas previas a la entrega

**Estado** `proposed` · 2026-12-15 · Nexa 2.5.27. Una relación de
potencias idéntica puede corresponder a señales con ganancias muy distintas.
En la ficha privada de cada tramo se agregan el nivel RMS de la voz y del
fondo de cada canal en dBFS y el porcentaje de muestras cuyo valor absoluto
alcanza 32 441 en S16. Una décima de dB es la resolución de presentación.
El máximo de escala es 0 dBFS. Un cero digital no tiene nivel finito.
Las tramas intermedias solo entran en los contadores de todo el tramo.

Comparar primero si suben ambos niveles por igual. Con más voz y más
fondo en la misma proporción, subir la ganancia no separa mejor las
palabras. Un valor cerca del límite por sí solo tampoco demuestra recorte.
La referencia de voz sigue siendo el VAD del canal activo. Las lecturas
de los tres ajustes se hacen sobre el mismo canal activo. Ninguna ficha
permite reconstruir el sonido del otro ni modifica la captura.

Desde esta versión, tras dos trabajos de revisión en reposo se ofrece
un turno a un ajuste listo, si no hay pedidos que necesiten su primera
lectura o comparación prioritaria. La comparación larga requiere 18 s
disponibles y un ajuste requiere 2 s. Se mantiene el intervalo mínimo de
cinco segundos tras el último pedido. La pausa, la caducidad, el cambio
de ventana y el borrado tienen prioridad en todo momento.

Si un intento secundario se seleccionó y no se publicó, filtrar en
`nexa-audiod` los campos de sala, `reason` y `cause`. En versiones
anteriores `no_verified_text` era ambiguo. Distinguir los siguientes casos.

| Causa | Alcance y comprobación |
| --- | --- |
| `queue_full`, `queue_closed`, `next_turn`, `capture_closed` | Saturación, cierre o relevo. Revisar continuidad y contadores por sala. |
| `empty_text`, `model_error`, `verifier_disabled` | El verificador devolvió vacío, falló o estaba deshabilitado. Si falló la carga al arrancar, puede faltar todo el detector adicional. |
| `permit_timeout`, `worker_timeout` | Se agotó el mismo presupuesto de 1,8 s esperando el turno o después de obtenerlo. El segundo incluye despacho, bloqueo y cálculo. |
| `permit_closed`, `worker_join_error`, `model_lock_error` | Verificar el estado del servicio y la recuperación del trabajador. |
| `missing_quiet_proof`, `quiet_proof_invalid`, `playback_active`, `playback_state_error` | Falta evidencia de silencio o hay reproducción o incertidumbre. No atribuirlo automáticamente a una sala rival. |

Un intento descartado antes de publicar queda fuera del archivo. No
reprocesarlo como ambiente ni autorizar una acción a partir del diagnóstico.
Ver [experimentos y límites](../research/2026-12-15-nexa-laboratorio-de-voz.md#medidas-por-recorte-y-verificación-secundaria).
Para revertir, comprobar la finalización de las lecturas útiles y el
respaldo, y usar `deploy/install-release.sh --user rollback v2.5.26`
desde `/opt/nexa`. La vuelta conserva la protección de cancelaciones y
pierde el desglose nuevo.

### Releer el mismo intervalo del otro canal

**Estado** `proposed` · 2026-12-15 · Nexa 2.5.28. En pedidos como
«Nexa, apagá la luz» puede faltar el verbo en la transcripción. Un mejor
nivel de voz tampoco garantiza que el canal conserve esa sílaba. El
contraste debe usar el mismo micrófono, el mismo intervalo y el mismo
reconocedor. No se elige canal, volumen ni destino a partir de esta prueba.

1. Confirmar que sigue habilitada la [ventana de revisión privada](#pedidos-y-conversaciones-con-voces-anónimas).
   Con visitas, mantener la pausa y el borrado. El permiso de revisión
   de pedidos por sí solo no habilita el canal alternativo.
2. En la ficha del pedido, desplegar **Comparar ajustes de señal · Turbo
   local**. Cuando aparece **Ambos canales**, cotejar las dos filas
   **Sin ajustes**. Las lecturas usan Turbo local en español con haz de
   cinco y sin pistas. El pico y el pasaaltos siguen correspondiendo
   al canal activo. La ficha muestra hipótesis de intención y destino.
   No reproduce audio, cambia la sala ni envía acciones.
3. Buscar el nombre al principio, el verbo, la negación, el objeto y
   el destino en cada lectura. Si solo se entiende «Nexa, la luz» en
   una lectura directa, clara, admitida y sin conflicto, corresponde
   pedir que se repita. El aviso se resuelve localmente y no abre un
   seguimiento. Una lectura posterior del archivo nunca completa la
   orden original.
4. Si falta la cuarta fila, comprobar en `nexa-audiod` el contador
   `bound` de `private paired capture sources changed` y el cierre
   `private paired capture closed`. Vincular una fuente no demuestra
   que se haya conservado una pareja. Verificar también el origen y la
   continuidad del recorte y distinguir una lectura aún pendiente de una
   no disponible.

Solo entran órdenes directas de 1 a 87 cuadros completos de 80 ms, con
ambos canales válidos. Una sala de origen incierta sigue siendo incierta.
Quedan fuera el inicio recortado, las continuaciones, el seguimiento,
la captura ambiental, la recuperación y el detector secundario. Una
pérdida, un cambio de fuente o un desacuerdo de muestras anulan el par.
Si no hay capacidad se conserva la vía habitual.

El servicio de audio necesita una concesión vigente del proceso de
revisión. Se coteja la identidad del par local con los sockets de los
servicios, de modo `0600`. La renovación se emite cada segundo y el
enlace tolera menos de dos segundos sin renovar. El anillo cifrado de
la señal alternativa cubre como máximo 12 s. La transferencia por
socket Unix utiliza X25519 efímero, HKDF-SHA256 y ChaCha20-Poly1305
de un solo uso, vinculados al pedido y a la huella del intervalo activo.
Hay dos plazas por sala entre solicitudes en cola y en espera de réplica.

La señal alternativa se contabiliza en el límite de la misma ventana
cifrada y se libera al finalizar su lectura o al descartar el tramo.
El texto cifrado caduca con la fila original, siempre antes de 24 h.
No se permite reproducir solicitudes antiguas contra la casa. Antes
de reiniciar, comprobar tanto las segundas lecturas y comparaciones
como los estados de los ajustes por tramo. El reinicio pierde la ventana.
Para volver tras verificar el respaldo, ejecutar desde `/opt/nexa`
`deploy/install-release.sh --user rollback v2.5.27`. Se recupera la
comparación del canal activo y se pierde la lectura del canal alternativo
y el aviso local para el fragmento nominal de alta confianza.

Ver [resultados y límites](../research/2026-12-15-nexa-laboratorio-de-voz.md#comparar-canales-y-frases-seguidas).

### Distinguir el descarte y medir el nombre por ajuste

**Estado** `proposed` · 2026-12-15 · Nexa 2.5.29. Conservar separados
el diagnóstico de cada recorte, los contadores de captura y la decisión
en vivo. Una transcripción vacía puede coincidir con un máximo claro del
detector. Un máximo alto también puede acompañar a palabras sin destinatario.

En Casa, con revisión privada habilitada y sin visitas, abrir la ficha
de un pedido y desplegar **Comparar ajustes de señal · Turbo local**.
Si la carga lo permite, cada fila muestra dos máximos para el mismo
intervalo. Comparar primero los dos canales sin ajustes y después el pico
y el pasaaltos sobre el canal activo. Si no se conservó el otro canal
no hay cuarta fila. El texto y los dos máximos se comprueban por separado.
La falta de máximos no equivale a cero.

- OWW es el detector principal y P12 es un candidato de laboratorio.
  Se contrasta cada uno con su referencia fija, 0,40 y 0,90, en precisión
  de 32 bits antes de redondear los números de pantalla. El tiempo es el
  final del primer cuadro con el máximo, medido desde el inicio del recorte.
  El reinicio en silencio y 800 ms de cola forman parte del experimento.
  No confundir este tiempo con el primer cruce durante la escucha continua.
- Para una fila pendiente, comprobar primero la cola de revisión y la
  caducidad. Si falla la lectura, distinguir ausencia de texto, calidad,
  almacenamiento, espera agotada, interrupción, falta de capacidad y error
  de operación. El máximo solo puede acompañar a las tres primeras causas
  y a las lecturas completas. Las fichas antiguas pueden omitir la causa.
- Se usa Turbo y, solo si los modelos de CPU ya están cargados y el
  trabajador está libre, se intenta la comprobación acústica. Dispone de
  hasta 350 ms dentro de los dos segundos de la prueba y reserva 100 ms
  para responder. Si no hay margen, el resultado de texto sigue su curso.
  No se reserva la GPU para repetir el detector ni se cambia el plazo de
  un pedido en vivo.
- Para localizar caídas previas a la publicación, cotejar el incremento
  `wake.dropped` de cada sala con los eventos `wake_dropped=true` de
  `nexa-audiod` de la misma invocación. Agrupar por `room_id`, `stage`
  y `cause`. No sumar a ese contador las tramas bloqueadas, la falta de
  voz, los finales incompletos ni las cesiones a otra sala. Si no hay
  contador de sala disponible se emite `wake_drop_unattributed=true`
  sin el nombre de sala. Pueden faltar eventos si se filtra el registro.

| Etapa | Qué verificar |
| --- | --- |
| `capture`, `provisional` | Discontinuidad, relevo por la captura principal, señal fuera de rango, reproducción, seguimiento o pérdida de la prueba de silencio. |
| `arbitration`, `standby` | Vencimiento explícito de la elección o de la reserva. No interpretar una cesión como vencimiento. |
| `secondary_enqueue`, `recovery_enqueue` | Cola llena o cerrada, distinguiendo el origen de la solicitud. |
| `secondary_verification`, `secondary_publication` | Revisar el turno de verificación, su plazo y si se perdió la condición de silencio. |
| `publication` | Cierre de la captura o falta de suscriptores. |

El registro de descarte no contiene texto, identificadores de recorte
ni errores libres. Describe incrementos ya contabilizados. Un proceso que
muera antes de contabilizar un intento no deja necesariamente esa señal.
Mantener los controles de continuidad, carga y salud del micrófono.

Se mantiene la ventana cifrada, el borrado con visitas y la prohibición
de actuar a partir de archivos o conversaciones. Antes de reiniciar,
comprobar la ventana y todas las lecturas pendientes. Para volver desde
`/opt/nexa` con el respaldo verificado, usar
`deploy/install-release.sh --user rollback v2.5.28`. Se conservan las
lecturas de ambos canales y se pierden los máximos por ajuste y el
desglose ampliado de descartes. El reinicio descarta las muestras en
memoria. Ver [evidencia de 2.5.29](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2529).

### Evaluar niveles de cada recorte y exposición a rechazos

Desde la candidata 2.5.32, si la revisión privada ya está autorizada,
abrir **Observabilidad → Voces → Analizar conversaciones**, elegir sala
y **Leer transcripciones privadas**. Si hay pares, abrir **Señales de
esta página**. Cada columna se calcula solo sobre tramos comparables
de esa página. El resumen cuenta cada tramo una vez aunque cambie en
varias variantes. Los textos se comparan literalmente, incluida la
puntuación. Usar **Ir a los tramos con diferencias** para enfocar la
ficha correspondiente. Escape desde el encabezado de los ajustes
devuelve el foco al resumen.

Para evaluar una ficha individual se puede seguir esta secuencia.

1. Abrir **Niveles del recorte**. Comparar primero el canal activo y el
   otro sin ajustes en el mismo intervalo. Anotar si hay tramas en cero o
   repetidas, picos en los extremos o un desplazamiento sostenido. El RMS
   incluye las pausas y el fondo. El pico puede deberse a un solo golpe.
2. En **Ceros, repeticiones y límites** revisar la duración de la serie
   de ceros más larga y las muestras en los extremos exactos. Un bloque
   repetido equivale a 80 ms idénticos al anterior y no nulos. Un tono
   estable puede repetirlos. Confirmar recurrencia en varios recortes
   y contrastar con los contadores del dispositivo antes de atribuir
   una avería. Las filas ×2 y ×4 predicen el límite digital sin AGC ni
   limitador. No ordenan modificar el equipo.
3. En **Comparar ajustes de señal** contrastar las lecturas y el cruce
   del detector con las mismas vistas. Un texto diferente o un cruce
   aislado no certifica que faltara una orden. El ensayo puede devolver
   niveles sin texto. Si no hay medición, no suponer que hubo silencio.
   El cálculo, el reconocimiento y la comparación se hacen dentro de KZA.
   No hay reproducción por parlantes ni descarga de PCM.
4. Cerrar la vista al terminar. Antes de recibir visitas usar **Pausar
   y borrar audios**. No copiar transcripciones ni identificadores al
   informe. Conservar solo los recuentos técnicos agregados. El reinicio
   elimina la ventana cifrada, aunque todavía no hayan transcurrido 24 h.

Si dejan de entrar pedidos después de varios rechazos, consultar la
[exposición a las protecciones de ruido](../../tests-v2/voice_lab/VOICE_HEALTH.md#exposición-a-las-protecciones-de-ruido)
entre dos muestras válidas de la misma sesión. Para cada sala contrastar
la fracción de tramas con voz en `strict` y `cooldown` y cuántas de ellas
cruzaron el umbral primario pero quedaron bloqueadas. Las distribuciones
deben sumar el total y se excluyen los intervalos con reinicios o lecturas
incompletas. En una versión anterior estos datos pueden faltar. No sumar
los vetos a la cantidad de pedidos ni desactivar la protección por ese
solo indicador.

El [registro de ensayos](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2532)
separa las observaciones de la instalación de las mezclas sintéticas y
de los cambios en una casa simulada.

### Revisar un descarte por duración

**Estado** `proposed` · 2026-12-15 · Nexa 2.5.30. El contador de finales
incompletos no permitía comprobar si se agotó el tiempo con voz o ruido.
Enviar el recorte como pedido normal, aun con una marca de diagnóstico,
lo expondría a las rutas de respuesta. Alargar el turno retrasaría el
cierre sin demostrar que conservamos una orden completa. Para comparar
el mismo intervalo se usa un mensaje privado distinto del de ejecución.

En **Casa → Actividad de voz**, si está habilitada la revisión privada,
buscar **Audio incompleto** con la marca **Límite de duración**. Figura
como intento descartado. No hubo transcripción en vivo ni conversación
iniciada por este recorte. El tiempo de voz detectado por VAD no indica
quién habló ni si la frase era una orden.

1. Contrastar los finales incompletos de cada sala con las fichas. El
   contador incluye casos que no deben conservarse. Solo se considera
   la captura principal que agotó los cinco segundos posteriores al
   disparo y acumuló al menos 240 ms de VAD. Con el audio anterior dura
   entre 5,08 y 7 s. El último bloque de 40 ms se conserva. Excluir
   continuaciones, seguimiento, interrupciones, pérdidas de continuidad
   e indicios de inicio cortado. Si hay dudas sobre el permiso al inicio
   del audio, descartar.
2. Cotejar las lecturas locales, los máximos disponibles y la prueba de
   señal sin ajustes, con normalización de pico y con pasaaltos de
   100 Hz. En estos descartes solo hay un canal. No hay atribución de
   hablante, selección de sala, inferencia de una acción ni simulación.
   La falta de una lectura o una ficha no acredita silencio. No usar
   otras conversaciones para completar un verbo que falta.
3. No confundir estos intentos con los pedidos publicados. La vía privada
   autenticada cifra la señal, limita las autorizaciones a menos de dos
   segundos y comprueba origen y antigüedad. La ventana cifrada en memoria
   dura como máximo 24 horas desde el inicio del audio. Estos descartes
   no desplazan pedidos ya guardados y no pueden ocupar más de un octavo
   del cupo de filas ni de bytes. Ante una cola llena o un permiso vencido
   se puede perder el diagnóstico. El pedido en vivo no espera su envío.
4. Con visitas, pausar y comprobar el borrado. Antes de reiniciar o
   revertir, terminar los cotejos útiles dentro de KZA. El reinicio
   destruye la ventana. Nunca exportar ni reproducir pedidos históricos
   en la entrada de ejecución.

La misma versión permite que falte el espacio detrás de una coma, punto
o signo de exclamación ya admitido tras «Nexa» al conmutar luces o el
conjunto del escritorio. No se reconstruyen palabras ausentes ni se
habilita una variante del nombre. El detector secundario conserva sus
requisitos propios. Un texto compacto en una prueba no demuestra la
causa de un fallo acústico en la instalación.

Ante una regresión con 2.5.30, comprobar la copia y la configuración
privada de 2.5.29 y usar como `nexa`
`/opt/nexa/deploy/install-release.sh --user rollback v2.5.29`. Verificar
las siete unidades, el suscriptor y el progreso de las cuatro capturas.
No se cambia Home Assistant. Ver [pruebas y límites](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2530).

### Comparar conversaciones completas y detectar cruces fuera de los pedidos

**Estado propuesto · 2.5.33 · 16 de diciembre de 2026 UTC.** Conserva el
[consentimiento de revisión](#pedidos-y-conversaciones-con-voces-anónimas),
los límites de las cuatro salas y la pausa para visitas. En 2.5.32 una
conversación podía tener dos lecturas y ninguna comparación de preparación
del micrófono. Además, repetir el detector sobre el recorte empezaba con un
historial distinto al de la escucha continua. Se separan las dos mediciones.

**Revisión de un recorte ya archivado**

1. En la vista privada de la sala, abrir **Conversaciones** en el resumen de
   la página y elegir el tramo. El nombre de voz solo vale para la conversación
   actual. Saltar al ajuste y volver con Escape. Revisar las lecturas originales,
   el estado de cada prueba y los niveles. Un hueco significa que falta una
   observación. Una divergencia entre lecturas no prueba cuál entendió bien.
2. Solo se comparan conversaciones completas con ficha de canales válida,
   de 10 a 87 cuadros de 80 ms. Se excluyen origen dudoso, corte de comienzo,
   continuación, interrupción incluida la asignada al final, seguimiento y
   marca de invocación inequívoca. Se usa el mismo canal archivado, sin
   solicitar el canal opuesto. El original sin pistas, la normalización de pico
   y el pasaaltos de 100 Hz con normalización comparten el intervalo. Ver
   [niveles y límites](../../tests-v2/voice_lab/CLIP_LEVELS.md).
3. Las tres vistas solo caben si sobra espacio de la reserva de 4.096 bytes
   tras cifrar la primera lectura, contando capacidad, etiquetas y estructura.
   La falta de espacio omite las pruebas de esa fila. Se conservan la antigüedad,
   el presupuesto de audio, el orden de descarte y la pausa que borra la
   ventana. Dentro de los turnos de señal se favorecen los pedidos tres a uno
   mientras ambas clases están listas. La espera de la conversación no bloquea
   el reconocimiento en vivo.
4. Solo el panel con la capacidad explícita `ambient_signals: true` en el
   cuerpo de la consulta privada recibe esas variantes ambientales. El servidor
   retira la clave antes del RPC y valida la página completa incluso cuando
   contesta a clientes previos. Se mantienen los permisos conjuntos, el control
   de sesión y revisión y la prohibición de consultas privadas por URL. Actualizar
   el panel al cambiar de versión. No hay simulación para conversaciones.
   Una lectura ambiental, incluso si coincide con una orden, jamás permite
   actuar. Ni el resumen ni la repetición habilitan reenvío de órdenes.

**Cobertura acústica sin conservar recortes adicionales**

La [sonda PC1](../../tests-v2/voice_lab/PRIVATE_WAKE_COVERAGE.md) usa las
representaciones que calcula la vía primaria. Solo la activa la presencia
del recurso privado validado `/opt/nexa/review-models/pc1.onnx`, una copia
independiente de `probe-12.onnx` de 4.837 bytes, SHA-256
`9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184`.
Debe pertenecer a la cuenta de servicio con modo 0400. Verificar el recurso
antes de instalar y al respaldar. No modificar los pesos activos del detector.
Los modelos y los inventarios privados quedan fuera del repositorio.

Desde el checkout verificado de la misma versión, una consulta puntual puede
ejecutarse con la identidad de servicio mediante el socket privado.

```sh
ssh -o BatchMode=yes nexa /opt/nexa/ml-venv/bin/python -IB - private-coverage < deploy/nexa/watch_audio.py
```

Esperar 32 tramas consecutivas y al menos 750 tramas medibles por sala.
Usar la exposición informada, que ya excluye las interrupciones. Solo cuentan bloques
completos de 60 s de señal. Leer por separado OWW ≥0,40, P12 ≥0,90,
coincidencias en un cuadro, grupos con doce cuadros sin cruce a cada lado
y bordes censurados. No sumar sondeos acumulados ni unir ventanas al
reconectar. Un valor ausente indica falta de cobertura comprobada. El
monitor ordinario no solicita esa proyección. No guardar la salida privada
en historiales, índices ni tickets.

La sonda requiere fuente, reloj y concesión vigentes, sin reproducción,
eco ni continuación. Una discontinuidad, pausa o pérdida de autorización
invalida la comparación. El acumulado en RAM vence a las seis horas como
máximo. Los cruces carecen de capacidad de respuesta, elección de sala
y autorización. Para estimar omisiones de pedidos hace falta una referencia
externa al detector. Un exceso de cruces por hora de señal elegible no
constituye por sí solo una tasa de activaciones falsas.

**Reversión.** Antes de cualquier reinicio, comprobar la ventana cifrada y
agotar las comparaciones pendientes mientras exista consentimiento. Respetar
la pausa y el vencimiento aun cuando falten resultados. Para retirar solo
PC1, retirar exclusivamente la copia opcional verificada y reiniciar la
captura con el GO aplicable. Para volver de 2.5.33 a 2.5.32 usar el instalador
de KZA con la versión e inventarios verificados y volver a cargar el panel.
La versión anterior ignora la copia opcional. No usar 2.5.30. Las mejoras
de consultas y las alternativas de laboratorio se distinguen en
[las mediciones](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2533).

### Medir qué pasa tras una activación de nivel bajo

**Propuesto en 2.5.34, 16 de diciembre de 2026 UTC.** Para separar una
puntuación alta de una captura utilizable, [PC2](../../tests-v2/voice_lab/PRIVATE_STARTS.md)
mide el desenlace de cada apertura primaria observable. Se aplican los
mismos permisos, límites, recurso opcional, reloj y pausa de visitas que
en PC1. La consulta conserva la proyección anterior. Usar un cliente de
la versión correspondiente y no guardar la salida privada.

```sh
ssh -o BatchMode=yes nexa /opt/nexa/ml-venv/bin/python -IB - private-starts < deploy/nexa/watch_audio.py
```

Leer cada sala por separado. `observed` exige un inicio efectivo tras
quince cuadros consecutivos medidos, incluido el actual. Un cruce aislado
durante una inhibición puede contar para PC1 y no abrir una captura.
`quiet_observed` es el subconjunto con VAD menor de 0,20 y RMS normalizado
de hasta 0,004 en **cada** cuadro de esos 1,2 s y sin actividad incompatible.
Para cada total restar los cierres sin voz, incompletos al límite de tiempo
y completos. El resto incluye capturas en curso o que perdieron cobertura.
Un cierre completo precede al arbitraje, la lectura y la autorización.
Un valor cero exige cobertura válida. No sumar consultas sucesivas.

No inhibir una apertura por nivel bajo. Una persona lejana también puede
llegar con poca energía y el final completo puede corresponder a una
conversación. Mirar en el panel privado, solo con permiso vigente, si hay
intervalos comparables antes de cambiar parámetros. Esta medición no
incorpora muestras, deriva perfiles ni modifica el enrutamiento.

**Órdenes y contexto.** Cuando el reconocimiento separa el «por favor»
final por un punto, se puede resolver una única orden directa de luz
de la sala, con nombre literal, puntuación acústica mínima de 0,60, fuente
única, comienzo íntegro, cola verificada y destino autorizado. No cambia
el grupo del escritorio ni Cosmos. Tampoco genera un seguimiento libre.
Una negación, una cita o el recuerdo de una pregunta pueden impedir una
respuesta. Distinguir una decisión de abstención de un fallo de captura.

**Volver a 2.5.33.** Agotar la comparación cifrada mientras corresponda,
verificar el respaldo y usar el instalador de KZA con la release anterior.
Comprobar sus siete servicios, el modo de captura `linux-hardware` y las
cuatro fuentes. Volver a consultar `private-coverage`. Los contadores
nuevos no sobreviven al reinicio. No se necesita cambiar Home Assistant,
el firmware ni los modelos activos. Ver los
[resultados comparativos](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2534).

### Distinguir caídas breves en cada canal

**Propuesto en 2.5.35, 16 de diciembre de 2026 UTC.** Comparar en KZA el
mismo recorte antes de cambiar ganancias, canales o procesamiento del
XVF3800. Mantener el consentimiento de las cuatro salas, el límite de
24 horas y la pausa con borrado para visitas. Para cada fila elegible
en la revisión privada de la sala, abrir **Niveles del recorte** y después
**Bloques de 20 ms**. La vista usa la misma consulta privada. No añade
reproducción, descarga de audio ni un mecanismo de ejecución.

1. Contrastar el canal activo sin ajustes con el alternativo del mismo
   intervalo. Mirar el total de bloques y los porcentajes tenues, fuertes
   y cerca del límite. El denominador excluye el final de menos de 320
   muestras. Un bloque con una sola muestra extrema cuenta una vez.
2. Contrastar las rachas internas, la suma de su duración y la mayor
   duración individual. Una racha requiere nivel fuerte en ambos bordes.
   Un recorte corto, una pausa en un extremo o un nivel intermedio pueden
   ocultar una caída. Los contadores no ubican el momento de la anomalía.
   Una racha también puede corresponder a una pausa al hablar o al DSP.
3. Comparar el texto leído por el mismo motor en cada variante. Distinguir
   el nombre, el verbo y su dirección, una eventual negación y el destino.
   Un pico más alto no asegura una lectura mejor. El ajuste digital no mide
   el efecto que tendría cambiar una ganancia antes de la captura.
4. Si falta una lectura, separar la falta de medición de un recuento cero.
   Correlacionar con las alertas de captura, el final de voz y el arbitraje
   antes de atribuirlo al enlace USB. Las conversaciones y los descartes
   siguen excluidos del control de la casa.

El panel pide `signal_windows` junto a `ambient_signals` en la consulta
privada. La validación antecede a la proyección de compatibilidad.
[W20](../../tests-v2/voice_lab/CLIP_WINDOWS.md) fija los umbrales, las
restricciones y el tratamiento de las lecturas anteriores.

**Lenguaje de casa.** Una orden de luz local con «de acá» o «de aquí»
requiere nombre inicial literal, evidencia acústica suficiente, sala única,
dispositivo permitido y final comprobado. El destino local no equivale al
grupo del escritorio. Una prohibición indirecta puede terminar en
`non_immediate:negation`, sin consulta al modelo ni respuesta hablada.
Una referencia a la hora dentro de una cita no autoriza una consulta actual.

**Reversión.** Verificar las comparaciones pendientes antes del reinicio,
el respaldo de 2.5.34 y su binario de captura Linux. Seguir la reversión
con el instalador de KZA. Comprobar las siete unidades, las cuatro salas
y el estado de la revisión privada. Recargar el panel. La versión previa
conserva la vista de niveles sin las rachas y no recupera recortes
anteriores al reinicio. No hace falta cambiar Home Assistant ni modelos.

### Comparar caídas simultáneas y distinguir copias entre salas

**Propuesto en 2.5.36, 16 de diciembre de 2026 UTC.** Antes de tocar el
XVF3800, comprobar que la revisión privada sigue autorizada, sin visitas,
y que las lecturas pendientes terminaron. Usar solo la pantalla local
de KZA. Ningún paso de diagnóstico requiere volver a hablar, reproducir
grabaciones ni hacer una acción real.

1. En **Niveles del recorte** abrir **Los dos canales al mismo tiempo**.
   Verificar los números del canal activo y del alternativo. Cuando falta
   un canal, no se autorizó, venció, faltó memoria o no pudo medirse, el
   panel puede no tener pareja. Una comparación ausente queda sin evaluar.
2. Leer primero **Desde el inicio** y repetir con **Desde los 10 ms**.
   Cada columna usa bloques de 20 ms y desplaza el origen. Sumarlas
   duplica casi todo el audio. Comparar los bloques tenues a la vez y los
   que son tenues solo en uno mientras el otro sigue fuerte.
3. Prestar atención a las dos últimas filas. Cuentan bloques tenues
   interiores donde ambos canales tienen potencia parecida en algún
   borde fuerte y el opuesto es fuerte a lo largo de 100 ms. Verificar
   si la misma dirección se repite entre recortes. Un cero admite
   pérdidas cortas o falta de contexto. Un valor positivo puede deberse
   al ruido, a la acústica o al procesamiento.
4. Dentro de cada fila, contrastar ambas lecturas neutras y las variantes
   digitales del activo. Revisar por separado nombre, verbo, negación
   y destino. No inferir que conviene cambiar el canal por uno o dos
   ejemplos. Revisar los contadores de captura y la salud USB antes de
   atribuir un defecto al micrófono. Conservar la pausa con borrado para
   visitas y el máximo de 24 horas.

El panel privado pide `paired_windows` junto a `ambient_signals` y
`signal_windows`. Las tres opciones pertenecen a la capa Web. La
respuesta interna autorizada puede incluir los contadores en
`signal_trials.other_neutral.paired_windows`. Web valida la respuesta
antes de quitar las extensiones que el cliente omitió. Las consultas
ordinarias quedan excluidas. [PW1](../../tests-v2/voice_lab/PAIRED_WINDOWS.md)
especifica las dos fases, los umbrales y los límites.

**Dos micrófonos.** Para una segunda entrega cercana en otra sala,
distinguir el instante de entrada del cuadro y el de la decisión. Una
demora del detector puede separar las decisiones aunque ambas lleven
el mismo comienzo. En 2.5.36 la evidencia de llegada puede impedir
esa entrega tardía. No vuelve más confiable una sala ni autoriza una
acción. Correlacionar los avisos de marcas faltantes con pérdidas del
anillo antes de concluir que se trataba de dos pedidos distintos.

**Reversión.** Antes del corte agotar las comparaciones autorizadas.
Verificar el respaldo y el modo de captura de 2.5.35, reinstalar la
versión anterior mediante el instalador y comprobar las siete unidades,
la captura en las cuatro salas y la revisión privada. Recargar el panel.
2.5.35 conserva los niveles por separado y pierde la protección adicional
ante entregas tardías. Volver de versión no restaura memoria borrada.

### Comprobar el modo de captura antes de promover

**Estado** `proposed` · 2026-12-15 · Nexa 2.5.31. El paquete de 2.5.30
**no es un destino de reversión**. La versión de retorno de 2.5.31 es
2.5.29. Sus ejecutables y su configuración se conservan por separado.
El cambio de puntuación y la revisión de descartes descritos arriba se
incluyen en 2.5.31. Los resultados de 2.5.30 son de laboratorio.

El 15 de diciembre, una prueba de latencia de integración en modo
`release` sustituyó el programa de captura por una compilación sin
`hardware`. Las dos copias del paquete coincidían y el ensayo de
instalación sin servicios pasó. A las 23:52:16 UTC se inició el cambio.
El daemon de audio salió cinco veces y la reversión recuperó el enlace
a 2.5.29. La unidad de audio seguía en estado fallido. Tras verificar
enlace y sumas se restableció el contador de esa unidad y se la inició.
A las 23:53:11 UTC estaban activas las siete unidades. Se comprobó el
avance de las cuatro capturas y el suscriptor de pedidos.

1. Completar las pruebas antes de la compilación final. Seguir la
   [secuencia de construcción](../../deploy/nexa/README.md#2-despliegue-atómico-y-rollback--60-s).
   Usar como origen un árbol limpio de `yo` y como destino únicamente
   la cuenta de ejecución. No ejecutar otra prueba Cargo entre la
   construcción definitiva y el empaquetado.
2. Comprobar el modo en el binario empaquetado y en el paquete recibido,
   tras validar sus sumas. En ambos, `bin/nexa-audiod --help` debe informar
   `nexa-audiod capture=linux-hardware` sin abrir el dispositivo. Verificar
   que las bibliotecas se resuelven en el servidor y que el binario de
   web no ofrece el modo de prueba. La comprobación del empaquetador
   identifica una mezcla de modos de compilación, no la salud del USB.
3. Antes de promover, completar la revisión local de los tramos que aún
   sirvan. Si hace falta volver desde 2.5.31, con el GO de producción,
   usar `/opt/nexa/deploy/install-release.sh --user rollback v2.5.29`
   como `nexa`. Verificar `current`, sus sumas y cada unidad aun si ya
   cambió el enlace. Si un fallo repetido agotó el límite de arranques,
   solo tras comprobar la versión buena y la causa, restablecer la unidad
   afectada con `systemctl --user reset-failed nexa-audiod.service` e
   iniciarla con `systemctl --user start nexa-audiod.service`. No reintentar
   en bucle ni restablecer unidades ajenas.
4. Confirmar la recepción y el avance por sala, un suscriptor de pedidos,
   el canal de voz de Brain y la política privada. Distinguir corte del
   proceso de captura, error de reconocimiento y falta de confirmación.
   Ver [contrapruebas funcionales](../research/2026-12-15-nexa-laboratorio-de-voz.md#verificación-de-la-candidata-2531).

### Comparar palabras y reconocer un inicio recortado

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.37.
Usar la ficha privada de la sala solo durante la ventana autorizada.
La comparación de palabras se calcula en el panel con las lecturas
que ya recibió. No requiere exportar ni reproducir el audio.

1. Abrir **Comparar palabras** dentro del tramo. Se necesitan dos o más
   lecturas con texto y un navegador con segmentación de palabras. Si no
   aparece, comprobar los estados de los reconocedores y las autorizaciones
   de la ficha antes de atribuirlo al micrófono.
2. Comparar primero el canal activo sin ajuste con el alternativo del mismo
   intervalo. Después contrastar los ajustes de pico y pasaaltos del activo.
   Revisar el nombre inicial, el verbo solicitado y su dirección, la
   negación y el destino. Una marca «Luego» puede corresponder a una
   mención. El guion indica que no se encontró una forma del vocabulario
   acotado. Las citas también producen coincidencias. La tabla no decide
   qué verbo se pidió ni a cuál se aplica una negación.
3. Si todas las variantes pierden «apagá», comprobar el comienzo y final
   del recorte, el nivel y la coincidencia entre canales. Una captura
   anterior que agotó el tiempo sin habla puede haber consumido 80 o 160 ms
   del pedido siguiente. En el caso acotado de LP3 se añade la marca de
   inicio recortado al ganador directo. No se recupera audio de la captura
   previa. La ausencia de marca no descarta el recorte.
4. Para comparar aperturas silenciosas y niveles sin grabar, usar
   [QD1](../../tests-v2/smoke/QUIET_LEVELS.md). Una apertura baja cubre
   quince cuadros, incluido el cruce. La señal anterior todavía puede
   influir en la inferencia. Revisar por separado el detector, los niveles
   y la actividad de voz. No extrapolar cada sondeo a los cuadros que no
   observó ni ajustar la ganancia solo por los niveles de fondo.

Los [resultados de laboratorio](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2537)
incluyen ondas con entregas consecutivas, simulaciones de reenvío y los
contrastes de motores. Ninguna de esas lecturas permite reenviar órdenes.
Sigue vigente la pausa para visitas con borrado y el límite de 24 horas.


### Detectar señal inutilizable aunque lleguen cuadros

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.38.
Mantener los permisos y la pausa para visitas. No hace falta exportar
conversaciones ni cambiar la ganancia para esta comprobación.

1. Tomar una serie con el lector de la misma versión siguiendo
   [HF3](../../tests-v2/voice_lab/VOICE_HEALTH.md). Primero comprobar
   sondeos válidos, avance, reinicios, pérdidas y recuperación por sala.
   Un extremo sin bloque de fallos deja la calidad desconocida durante
   el intervalo. No comparar el porcentaje entre dos versiones sin
   comprobar primero los denominadores.
2. En los intervalos comparables, revisar `signal_faults`. Desde los
   seis segundos consecutivos se cuentan cuadros con saturación,
   prácticamente nulos o idénticos. Los indicadores se superponen. Un
   silencio real, un silenciamiento del equipo y una falla pueden parecerse.
   Este indicador no solicita reinicios ni confirma que se entienda la voz.
3. Contrastar los cuadros marcados con los niveles de los intervalos
   autorizados y el canal alternativo, si existe. [QD1](../../tests-v2/smoke/QUIET_LEVELS.md)
   requiere 601 consultas íntegras. Si falta la cobertura privada de una
   sala, descartar la ventana. Comprobar reproducción, eco, continuación y
   continuidad del permiso. Una ausencia puede ocurrir con recepción sana.
   No completar los huecos ni confundirlos con una señal de nivel cero.
4. Si se entiende el nombre pero no se ejecuta la orden, comprobar el
   veto por voz posterior. Dos cuadros que cruzan el límite del recorte
   también cuentan. Si se piden dos porcentajes diferentes para un único
   ajuste, no corresponde despachar el último porcentaje. Verificar pedido,
   plan y comprobantes por separado, siempre con dispositivos simulados
   durante un ensayo.

Ver [comparación de 2.5.38](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2538).
Las esperas más largas, la reasignación de canales y los verificadores
alternativos de laboratorio quedan fuera de la configuración activa.

### Distinguir una suscripción tardía del silencio de un canal

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.39.

1. Antes de reiniciar, comprobar los permisos y la pausa para visitas.
   Con la revisión activa terminar el análisis local de los tramos
   pendientes por ambas rutas. El reinicio vacía la memoria cifrada.
   No copiar audio ni conversaciones para prolongar el plazo.
2. Al cambiar de versión, comprobar por separado el enlace activo, las
   unidades y los archivos de la release. La notificación del proceso
   no prueba que el receptor ya esté suscrito. No agregar un receptor de
   prueba al flujo de órdenes, ni recuperar envíos descartados.
3. Obtener una serie nueva con el sondeo pasivo de
   [salud](../../tests-v2/voice_lab/VOICE_HEALTH.md) cada segundo, en la
   versión esperada. Procesar sólo los sondeos de esa versión con
   [voice_boot](../../tests-v2/voice_lab/voice_boot.py). El ejemplo asume
   que `SERIE` es el archivo de contadores de esta prueba, fuera del repo.

```sh
PYTHONPATH=tests-v2/voice_lab python3 -B - "$SERIE" <<'PY'
import json
from pathlib import Path
import sys
import voice_boot

result = voice_boot.assess(Path(sys.argv[1]).read_bytes())
print(json.dumps(result, sort_keys=True))
raise SystemExit(0 if result["last_pair_confirmed"] else 1)
PY
```

Exigir dos sondeos consecutivos compatibles, con un receptor, Brain
conectado, cuatro capturas frescas avanzando y sin fallos nuevos.
Si el par final no se confirma, revisar el estado de suscripción, las
pérdidas, la actualidad de cada sala y la cadencia de la sonda antes de
declarar disponibilidad. El máximo de descartes incluye lo observado
al principio. No atribuir automáticamente todos los descartes a una
suscripción tardía. Los tiempos corresponden al inicio de cada sondeo.
Esta comprobación no prueba audibilidad ni aciertos de reconocimiento.

4. Si sube `near_zero`, consultar el
   [lector privado HF4](../../tests-v2/smoke/PRIVATE_FLOOR.md) de la misma
   versión, únicamente mientras se mantenga la revisión autorizada. No
   guardar la salida ni mezclarla con los registros públicos. Respetar
   la pausa. Un bloque ausente es información desconocida. Comprobar
   primero que `paired_frames` representa una fracción útil de la ventana.
   Comparar `sustained`, `peer_quiet`, `peer_raised` y `peer_strong`.
   Los fuertes están incluidos en los elevados. No sumar ventanas
   acumulativas ni equiparar sus denominadores con HF3.
5. Una señal apreciable en la otra salida amerita revisar el procesado
   diferencial del XVF3800 y las comparaciones de voz y fondo autorizadas.
   Si ambas están casi mudas, revisar la fuente común, el silencio real y
   el estado del micrófono. Ningún caso permite deducir por sí solo que
   se perdió una orden. No cambiar ganancias, conmutar el canal ni
   reiniciar un equipo por esta medición aislada.

Ver [resultados y límites de 2.5.39](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2539).

### Separar una lectura correcta de un cambio comprobado

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.40.

1. Revisar primero si se publicó un recorte íntegro y si se conservan
   nombre, verbo y destino. En una petición sin destino explícito, comprobar
   que el origen sea inequívoco. Una lectura secundaria de laboratorio
   no concede permiso. El nombre omitido en una conversación no se repone.
2. Para una orden de habitación que incluye «por favor» o «porfa»,
   comprobar que haya una sola cortesía, un imperativo completo y el
   artículo y el nombre de la propia sala. La forma inicial no admite
   pronombre unido al verbo para la escena de habitación. Se exige
   activación sin rival de al menos 0,60, inicio íntegro, plan disponible
   y las comprobaciones habituales de permisos. Una continuación no abre
   este camino. En la vía de ritmo deben concordar las dos lecturas.
3. Para «¿podés apagar la luz?» y sus variantes modales acotadas, la
   vía de ritmo exige que ambas lecturas produzcan independientemente
   la misma conmutación de luz local. No extender por similitud una
   cita, una negación, una pregunta de estado o una mención en pasado.
4. Comprobar el recibo de la lámpara y el de Cosmos por separado al
   pedir el escritorio. Apagar sólo la luz deja Cosmos como estaba.
   Registrar por separado una respuesta, un envío, un envío confirmado
   sin cambio y una transición comprobada. Nunca reenviar para verificar.
5. Si la tercera lectura conserva texto pero falta la comparación del
   detector, revisar el tiempo de la cola y de la CPU. Dentro del plazo
   de 18 s, los 100 ms finales se reservan para el envío. No ampliar el
   plazo de un pedido en vivo para rescatar esta medición.

Para reproducir el [contraste de estados y las limitaciones del
apagado literal](../research/2026-12-15-nexa-laboratorio-de-voz.md#medir-el-cambio-efectivo)
usar [la casa de prueba](../../tests-v2/voice_lab/TRANSITIONS.md).
Si aparece una acción indebida, inmovilizar la candidata y volver a
la release y configuración verificadas de 2.5.39. La revisión anterior
al reinicio debe terminar dentro de su plazo original.

### Distinguir un cambio de ritmo de una caída del canal activo

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.41.
Estas consultas requieren la revisión privada vigente, la sala
autorizada y la pausa para visitas desactivada. Nunca desactivar una
pausa para obtener datos. Las cifras son diagnósticas. No habilitan
un pedido, una promoción de modelo ni la ejecución de una acción.

1. En **Analizar conversaciones**, elegir la sala y un único tramo.
   Comprobar el tipo de captura y los estados de sus lecturas. Si se
   recibió un aviso de recorte incompleto mientras se revisaba otra
   entrada, la lectura en curso puede terminar. Una petición en vivo
   sigue teniendo prioridad. El borrado y el vencimiento invalidan el
   trabajo aunque no hubieran llegado más pedidos.
2. En **Detección de «Nexa» en el mismo recorte** comparar los picos y
   la posición de la primaria con las dos duraciones alargadas. Los
   ritmos se calculan durante la tercera lectura privada y se solicitan
   juntos. Si faltan, comprobar el plazo disponible, la duración y las
   versiones de ML, Brain y Web. La ausencia no es un cero. Las pruebas
   de pico, pasaaltos y canal alternativo conservan la comparación básica.
3. Los índices de ×1,1 y ×1,2 cuentan bloques de sus propios relojes.
   El panel estima el fin de bloque original como índice × 800 / 11 o
   índice × 800 / 12 en ms. Hay relleno al final. La prueba empieza en
   frío, sin conversación anterior ni arbitraje. Un cruce nuevo puede
   explicar una diferencia de ritmo. No demuestra por sí solo que se
   haya invocado a Nexa. Separar los casos con nombre, verbo, negación
   o sala distintos según el [contraste de palabras](#comparar-palabras-y-reconocer-un-inicio-recortado).
4. Si se observaron rachas de señal casi nula, desde el checkout de
   la misma versión, con el acceso de operación de `nexa`, consultar
   una sola vez la proyección privada HF5 del socket local. No redirigir
   la respuesta a un archivo ni pegarla en un informe compartido.

```sh
ssh -o BatchMode=yes nexa /opt/nexa/ml-venv/bin/python -IB - private-peer-voice < deploy/nexa/watch_audio.py
```

En cada sala, `opportunities` cuenta ventanas elegibles de dos segundos
a partir del cuadro 75 casi nulo del canal activo y cada 25 cuadros
posteriores de la misma racha. `assessed` cuenta las que se completaron
en plazo con permiso, fuente y modelo válidos. `speech_like` cuenta
las positivas entre las completadas. Comparar los tres contadores en
el mismo sondeo y generación. Las cifras se consolidan en bloques
completos. Puede faltar la última medida. Un campo ausente, un cero
de oportunidades y un cero con evaluaciones válidas son situaciones
distintas.

Si hubo voz probable en el otro canal, contrastar primero la continuidad
USB y el resto de los indicadores HF4, la configuración de salidas y
los pares disponibles en la ficha privada. La sonda no identifica al
hablante ni distingue una orden de la televisión. No reiniciar el
micrófono ni modificar su ganancia por el solo resultado. Una frase
parcial puede no activar la sonda. Se mantienen el tope de 24 horas,
el borrado al pausar y la pérdida de memoria al reiniciar. Antes de
un cambio de versión comprobar todas las colas de revisión y separar
los fallos terminales de los tramos todavía en espera.

Ver las [medidas y límites del ensayo](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2541)
y el [contraste sintético de HF5](../../tests-v2/voice_lab/PEER_VOICE.md).

### Rastrear un apagado después de otra respuesta

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.42.
Al pasar de 2.5.40 a esta versión se incorporan también las mediciones
de ritmos y del otro canal descritas en la sección anterior. El orden
de las observaciones importa. Una lámpara apagada antes de la prueba
tampoco demuestra que el pedido haya llegado.

1. **¿Hubo una entrega?** Contrastar el incremento de `detected`,
   `selected` y `published` en el mismo micrófono con el veredicto del
   receptor. Un descarte de etapa `provisional` con
   `primary_threshold_met` indica que ya se alcanzó el umbral principal.
   No contarlo automáticamente como una orden perdida. Si figura
   `quiet_proof_invalid` faltó una pausa válida para ese intento.
   No relajar la pausa, el umbral ni el veto para reconstruir la frase.
2. **¿Qué recibió cada lector?** Con revisión vigente y sin visitas,
   usar **Recorrer indicios de señal de esta página** en el visor privado.
   Elegir **Pedidos y audios incompletos** o **Conversaciones**.
   La guía recorre los tramos con indicios disponibles y se reinicia
   al cambiar la página. Los demás tramos siguen en la lista. Comparar
   nombre, verbo, negación y destino en la misma entrada. Verificar
   primero el canal activo sin ajustes, después la misma señal con pico
   y pasaaltos y el otro canal sin ajustes, cuando existan. El indicador
   **Rechazo de calidad** señala una o más medidas fuera de su intervalo,
   o la imposibilidad de evaluarlas. Un rechazo por probabilidad de
   ausencia de voz no demuestra silencio. Una relectura tampoco valida
   una orden que no recibió el sistema en vivo.
3. **¿Era la segunda frase?** Una continuación nativa puede traer el
   nombre literal sin otra activación acústica. Para una conmutación
   local se exige que el turno anterior haya confirmado la luz y acabado
   su respuesta. Se preservan sala, captura, suscripción, referencia al
   turno anterior, pausa final y plazo vigente. El límite inferior del
   audio de esta variante debe ser posterior al fin de la respuesta.
   Si el búfer incluye tiempo anterior, no se infiere que la persona
   interrumpió ni se adelanta ese límite. Buscar
   `confirmed_light_followup` o el motivo de rechazo. En esta vía se
   consume la oportunidad una sola vez. Una retractación terminal como
   «mejor no» tras un interruptor nombrado no debe llegar al modelo.
4. **¿Llegó a la casa?** Si una consulta de hora interrumpió el
   apagado durante la cancelación del parlante, el envío original
   autorizado puede seguir. El estado de TTS `cancelled` por sí solo
   no dice si hubo envío. Comprobar el resultado del turno y el recibo.
   Una pregunta por la misma lámpara espera ese recibo antes de consultar
   el estado disponible. Una pregunta de hora puede contestarse antes.
   `withdrawn_pending_light` identifica una prohibición explícita,
   coincidente y posterior que retiró una conmutación local **aún sin
   enviar**. No invierte un envío ni autoriza otra operación. Si ya hay
   un recibo tardío no repetir la orden automáticamente.
5. **¿Se puede seguir viendo la página?** El visor consulta de nuevo la
   revisión después de recibir los datos, antes de mostrarlos. Si cambió
   la revisión, venció el tramo o no se puede confirmar el permiso, no
   usar lo leído antes. Al pausar por visitas, dejar la pausa vigente.
   La reevaluación periódica de una vista abierta sigue siendo necesaria
   para cambios hechos desde otro dispositivo.

La comparación privada se hace en KZA con el audio cifrado durante la
ventana autorizada. No guardar transcripciones, audio, huellas de voz ni
contenidos del panel fuera de ese circuito. Los ensayos de
[cuatro salas](../../tests-v2/voice_lab/FOLLOWUP_ROOMS.md) y
[tiempos de captura](../../tests-v2/voice_lab/FOLLOWUP_PRODUCER.md)
usan dobles locales. Para volver desde esta instalación, comprobar el
manifiesto, el respaldo y las colas pendientes, y usar el instalador KZA
con la versión anterior verificada 2.5.40. La 2.5.41 intermedia no se
promovió. El reinicio pierde los recortes cifrados en memoria.

### Desfase entre las dos salidas del XVF3800

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.43.
La comparación mide cambios en el nivel de dos canales del mismo equipo.
No determina cuál conserva palabras ni mide distancia al hablante.

1. En la vista privada de la sala elegir el pedido, abrir **Comparar
   ajustes de señal** y buscar **Los dos canales al mismo tiempo**.
   Si falta **Desfase entre canales**, comprobar que haya medidas de
   ambas salidas y una versión compatible del panel y el servidor.
   Actualizar la página al cambiar la versión. Solo una solicitud
   explícita de esa revisión puede recibir `channel_timing`.
2. Si no se pudo estimar, conservar esa categoría. Se necesitan al menos
   30 cuadros de 80 ms, sin picos cercanos al máximo, variación suficiente
   y dos mitades con el mismo desfase en ambas direcciones. Un resultado
   de cero es una estimación válida a pasos de 10 ms. El signo positivo
   indica que el cambio de nivel apareció después en el canal alternativo.
3. Leer juntas las dos columnas del tramo central. Se excluyen 120 ms
   de cada borde del canal activo en ambos cálculos. La segunda columna
   desplaza únicamente la referencia temporal del alternativo. Los bloques
   de 20 ms se solapan. No sumar ambas columnas ni mezclar el recuento
   con los bloques de todo el pedido o con la cantidad de picos.
4. Revisar las palabras e indicios de cada lectura, incluso si los niveles
   se parecen. La medida no cambia el audio ni permite repetir una acción.
   Ante una pausa por visitas se retira la vista privada. No exportar ni
   copiar los contenidos del panel a informes de diagnóstico.

En una continuación confirmada de la misma lámpara se permite repetir
literalmente su sala, por ejemplo «Nexa, apagá la luz del escritorio»
en escritorio. Revisar la orden previa, la confirmación y el fin de la
respuesta. La autorización sigue siendo de un solo uso. Una pregunta
sobre el efecto, una retractación o un cambio de destino no concede ese
permiso. Para comparar los resultados ver
[el ensayo de seguimiento](../research/2026-12-15-nexa-laboratorio-de-voz.md#volver-a-nombrar-la-sala).
Si se instala esta candidata sobre 2.5.42 y hay que retirarla, verificar
el respaldo y su manifiesto, esperar la revisión privada pendiente y
usar el instalador KZA con `--user rollback v2.5.42`. Todo reinicio de
Brain descarta las muestras que queden en memoria.

### Revisar los primeros segundos de una caída de nivel

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.44.
Usar solo con revisión privada ya autorizada, sin visitas. Si se pausa
o vence la ventana, se abandona el diagnóstico. No habilitarlo desde
esta comprobación.

```sh
ssh -o BatchMode=yes nexa /opt/nexa/ml-venv/bin/python -IB - private-early-voice < deploy/nexa/watch_audio.py
```

1. Verificar que hay un bloque completo en la sala. Comparar los
   contadores de la misma consulta. El comando anterior de HF5 sigue
   midiendo desde los seis segundos. Si se inicia una nueva sesión,
   descartar las diferencias entre sesiones.
2. `early_opportunities` cuenta las primeras ventanas de dos segundos
   de cada racha que alcanzó 25 cuadros y, si se mantuvo, 50 cuadros.
   `early_assessed` cuenta las mediciones válidas en plazo y
   `early_speech_like` las que dieron indicios de voz en el otro
   canal. Se mantienen aparte las tres cifras sin el prefijo
   `early_`. Si hay oportunidades sin evaluar, no concluir que hubo
   silencio. La nueva lectura usa el mismo trabajador, sin cola.
3. Para un pedido, abrir **Recorrer indicios de señal de esta página**
   en la vista privada de la sala. Contar recortes por canal. Un recorte
   marcado en ambas cuadrículas puede contener diferencias en momentos
   distintos. Revisar por separado los picos, el contraste de voz y
   fondo, el posible desfase y las palabras de cada lectura disponible.
   **Sin estimación** y **sin datos** tienen significados distintos.
   Un desfase estimado de cero conserva la resolución de 10 ms.
4. Si aparece una marca de inicio recortado, verificar los cuadros
   anteriores retenidos. Puede haber habido voz continua o una frase
   anterior separada por una pausa. Conservar el veto de citas. Los
   resultados del segundo canal no eligen sala, ganancia ni acción.

Ver las [pruebas de duración y señal](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2544).
No se reproducen audios históricos. El retorno previsto desde este
paquete es 2.5.42 mediante el instalador de usuario, una vez terminadas
las comparaciones y verificadas la configuración y las sumas.

### Reconocer una comparación interrumpida por vencimiento

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.45.

1. Si una lectura se interrumpe, empezar por el estado de la ventana
   privada. Comprobar pausa, vigencia, cambios de sala, errores de
   persistencia y entradas que acaban de vencer. No reabrir una ventana
   pausada ni reinyectar un audio.
2. Una consulta, una anotación rechazada o una captura que no llegó a
   guardarse también pueden retirar de memoria una fila vencida. El
   consumidor cancela el trabajo pendiente al recibir ese aviso. Sólo
   otra selección vigente puede iniciar una lectura. El registro de una
   cancelación por sí solo no identifica el recorte afectado.
3. El procesador puede tardar en liberar una operación nativa después
   de cancelar su llamada. Una variante sin medición de detector puede
   conservar un texto, y una lectura descartada por calidad puede tener
   mediciones acústicas. Contar por separado estado de lectura, motivo
   y presencia de señal. Evitar reintentos manuales y cambios de plazos.
4. Antes de sustituir una release, revisar cuántas lecturas iniciales,
   comparaciones y variantes siguen pendientes. Los totales de lecturas
   terminadas y fallidas deben cubrir los recortes guardados para cada
   etapa aplicable. Repetir la comprobación inmediatamente antes de
   detener Brain. Un reinicio destruye la clave de la ventana anterior.
   Una copia de la configuración no recupera esos audios.

Reproducir los casos de caducidad en el entorno de desarrollo con
`cargo test --locked --offline -p nexa-brain --lib pipeline::review::`.
Para evaluar un cambio del orden de espera, separar el resultado por
sala y etapa. [Ensayos y límites de 2.5.45](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2545).

### Una orden admitida sin envío y una consulta durante la respuesta

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.46.

1. En el diagnóstico de la sala separar detección acústica, entrega,
   admisión, reserva del turno, intento de envío y recibo confirmado.
   Una entrega o un texto correcto por sí solos no acreditan ejecución.
   Si hay un anuncio concurrente mientras se espera el final de frase,
   comprobar `busy_recovery`. El hablante atendido conserva el turno.
   No reproducir el pedido ni solicitar otra acción para comprobarlo.
2. Si entra una pregunta durante el acuse de cancelación del parlante,
   verificar por separado qué audio se descartó y si quedó un envío
   autorizado. Una lectura explícita de recordatorios completa e
   independiente puede conservar el envío. `reminder_shadow_veto`
   identifica falta de corroboración de la consulta. Un rechazo así
   no demuestra que se haya cancelado un apagado. En cambio,
   `withdrawn_reminder_read` indica una consulta admitida y retirada.
   Revisar la respuesta neutra, la ausencia de lectura de la lista y
   el cierre de la continuación. Usar dispositivos simulados.
3. En la revisión privada sólo durante la vigencia autorizada, comparar
   el mismo recorte y sus variantes. Si hay actividad disponible,
   leer `frames`, `voiced`, `strong` y `longest` como cuadros de
   80 ms. Revisar también los niveles, el desfase entre canales, los
   cruces del detector y la integridad del inicio. Un canal más fuerte
   puede contener ruido. Una racha de voz no prueba presencia del nombre,
   intención ni autorización.
4. Un campo ausente indica que no se obtuvo un resultado verificable
   para esa variante. Comprobar prioridad del pedido en vivo, presión
   de la cola y presupuesto de la repetición. No imputar ceros, ampliar
   el plazo privado ni reactivar la escucha si hay visitas. Antes de
   detener Brain, agotar el trabajo de comparación y de señal pendiente
   y comprobar el resumen local. El cambio de proceso pierde la clave.

Repetir BT1 y CW2 con los dobles de `nexa-brain`. Para el coste de la
actividad usar [el protocolo de RPC sintética](../../tests-v2/voice_lab/TRIAL_VOICE_RPC.md)
y [las mediciones de 2.5.46](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2546).

### Apagado literal, imperativos plurales y relatos de brillo

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.47.

1. Si se informa que falló «Nexa, apagá la luz», preservar la hora
   aproximada y la sala dentro de la sesión privada. Antes de
   detener servicios comprobar muestras, vigencia, pausa de visitas
   y trabajo pendiente. No pedir que se repita una acción física.
   La clave se pierde al reiniciar y no forma parte del respaldo.
2. En la revisión privada localizar el intervalo y comparar por separado
   la detección, los cuadros de voz y el comienzo conservado en cada
   toma. Una señal silenciosa en una salida del XVF3800 puede coexistir
   con voz en la otra. Una medición de ganancia o un cruce en la
   repetición por sí solos no justifican cambiar de canal.
3. Distinguir si faltó el nombre, si se cortó o sustituyó el verbo,
   si se oyó un destino distinto y si las lecturas discreparon.
   «Nexa, apagad la luz» conserva el verbo. Se admite como interruptor
   de luz local sólo con evidencia primaria directa sin rival, un
   único destino y las demás restricciones de la vía
   `local_light_courtesy`. Verificar los permisos y el recibo. Una
   sustitución del nombre, una sala ambigua o un intento de verificación
   adicional no habilitan esta recuperación.
4. En relatos como «dejé la luz al cuarenta por ciento» comprobar la
   tilde de la última sílaba. Si se pierde, el imperativo formal y el
   relato pueden coincidir. El veto abarca el turno completo, incluso
   una segunda cláusula y una propuesta del modelo. Puede rechazar
   también «apague la luz». Los controles positivos de la regresión
   incluyen «apagá» y «apaga». Probar sólo con dobles, incluido el
   caso de una pregunta informativa que debe conservar su respuesta
   sin tocar dispositivos.
5. Contrastar las dos puertas por separado. Una llamada al modelo no
   equivale a envío. Un envío no equivale a cambio confirmado. Usar
   los tests `past_settings`, `punctuation::plural` y la
   [comparación de las casas MA1](../research/2026-12-15-nexa-laboratorio-de-voz.md#reproducción-de-las-cuatro-casas-de-ma1)
   con el estado inicial de lámpara y Cosmos explícito. Si aparecen
   regresiones, mantener el registro de casos y aplicar el mecanismo
   de rollback de KZA a la versión verificada anterior. Al volver a
   2.5.46 se pierde también el veto nuevo de relatos.

### Comparación por toma, lecturas de seguimiento y planes con dudas

**Estado** `proposed` · 16 de diciembre de 2026 UTC · Nexa 2.5.48.

1. Con visitas, pausar el diagnóstico privado. Antes de detener servicios,
   consultar en KZA los inventarios, las tres colas de trabajo y la vigencia.
   Dejar terminar las comparaciones autorizadas que sigan pendientes.
   Los reinicios borran las claves. No intentar restaurarlas ni sustituir
   muestras perdidas por conversaciones posteriores.
2. En la revisión privada distinguir pedido, toma incompleta, captura
   recuperada, seguimiento y conversación. Identificar recorte, duración,
   micrófono y, cuando esté disponible, par de canales. No deducir la
   posición de la persona sólo por el micrófono. Contrastar el nivel
   de fondo, el de voz, la cantidad de muestras al límite y cualquier
   intervalo sin señal. Comparar la actividad por cuadro y la primera
   detección del nombre con las lecturas de texto por separado.
3. Para un pedido directo, revisar canal activo sin ajuste, normalizado
   por pico y filtrado a 100 Hz, además del otro canal cuando existe.
   Los dos ajustes apuntan al 75 % del máximo y limitan la ganancia a
   cuatro veces. En seguimientos y recuperaciones sólo se reevalúa el
   canal activo, con las dos opciones de detalle activas. Falta de
   evidencia, silencio y fracaso técnico son resultados distintos.
4. Usar **Comparar con una frase conocida** sólo si la referencia se
   conoce independientemente. Incluye «Nexa, apagá la luz». No elegir
   la lectura que mejor encaje como referencia. El panel calcula en el
   navegador sustituciones, omisiones e inserciones. WER puede superar
   100 %. Una lectura sin palabras se deja sin puntuar. La selección se
   descarta al cerrar y no se usa para modificar el reconocedor.
5. Si había un pedido directo, comparar la propuesta de cada lectura
   con la casa ficticia. Los turnos recuperados y ambientales no obtienen
   rutas nuevas de ejecución. La ausencia de simulación no indica que
   una luz estuviera apagada. Para diagnosticar lo que ocurrió en vivo
   exigir evidencia del destino, la solicitud y la confirmación del estado.
   No volver a enviar un pedido histórico a la casa.
6. Ante un plan de luces con preguntas, discurso citado o modos mezclados,
   revisar también la lectura de contraste. Si el arbitraje deja la sala
   ambigua, no fijar el destino local por el pico de señal. Ejecutar las
   regresiones con dobles antes de cambiar estos criterios. Para revertir,
   conservar la versión anterior, las verificaciones del paquete y el
   registro de configuración. Recordar el riesgo de las citas en un plan
   compuesto al considerar la vuelta a 2.5.47.

[Mediciones, límites y sellos de 2.5.48](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2548).

### Verificar el inicio de la voz y los pasos de una escena con Cosmos

**Estado** `proposed` · 17 de diciembre de 2026 UTC · Nexa 2.5.49.

1. Para cada recorte autorizado, abrir **Detección de voz** en la
   revisión privada. Comparar el primer y el último bloque de 80 ms
   con puntuación de Silero de al menos 0,5. Repetir la comparación
   con el requisito adicional de nivel RMS de 0,006 de la escala
   completa. Se excluye el resto final menor que un bloque. Si no hay
   bloques positivos, distinguirlo de un análisis ausente.
2. Leer los tiempos desde el comienzo de ese recorte. El extremo
   izquierdo del intervalo está incluido y el derecho queda fuera.
   Puede haber pausas. Un positivo en el último bloque deja poco
   margen observable al final. Por sí solo no prueba pérdida de voz.
   Comparar las palabras con una referencia independiente antes de
   atribuir una mejora al nivel, al filtro o al canal.
3. Para examinar los canales sin exponer contenido, distinguir el piso
   digital de un cuadro con actividad tenue. La lectura local
   `private-soft` de `deploy/nexa/watch_audio.py` requiere el cliente
   de la cuenta de ejecución y el protocolo HF9. En el contador `soft`
   entran pares fuera del piso cuyo canal activo tiene RMS de hasta
   0,004. Del otro canal, `peer_raised` cuenta los de al menos 0,004
   y `peer_strong` los de al menos 0,012. El último es un subconjunto
   del anterior. Una generación faltante o sin cobertura no da un cero
   válido. Ningún contador determina por sí mismo un cambio de canal.
4. Si el texto del pedido de escritorio era correcto, comparar el plan
   con los estados observados y los recibos. El encendido exige observar
   las lámparas encendidas antes de iniciar Cosmos. El apagado exige
   observar la parada de Cosmos antes de apagar las lámparas. Revisar
   también los permisos de todas las hojas y si cambió la composición
   del grupo durante la espera. Una petición HTTP aceptada puede dejar
   el resultado parcial. No reenviar ni compensar automáticamente.
5. Para brillo en Home Assistant, tomar el valor nativo entero de
   0 a 255. Por ejemplo, 102 equivale a 40 %. Un porcentaje auxiliar
   aislado no confirma la acción. Cuando se pidieron brillo y color,
   exigir ambos en la misma observación de cada luz compatible.
6. Probar las variantes de la frase con los dobles de
   `room_lighting::function_grid` y los fallos de grupo con las pruebas
   de integración de `nexa-ha`. No ejecutar en la casa las acciones de
   esos ejemplos. Antes de revertir a 2.5.48, comprobar las colas
   privadas y recordar que se pierde el detalle de límites y la
   comprobación intermedia reforzada de Cosmos.

[Comparación de señales, confirmaciones y límites de 2.5.49](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2549).

### Distinguir una segunda publicación y comparar bandas por recorte

**Estado** `proposed` · Nexa 2.5.50 · 17 de diciembre de 2026 UTC.

1. En la revisión privada de la sala, localizar el tramo y comprobar la
   vigencia de la autorización. En **Comparar ajustes de señal**, abrir
   **Niveles del recorte** y **Energía por banda de frecuencia**. Leer
   activo, alternativo si existe, pico y pasaaltos de ese mismo recorte.
   Las cuatro cifras de cada variante suman 100. Una señal nula puede
   carecer del dato. El reparto no mide el volumen.
2. Comparar el RMS y el pico junto con los bloques de voz y el margen en
   los extremos. Si una variante tiene pocas muestras útiles, la energía
   relativa del ruido puede dominar toda la tabla. Contrastar también
   el nombre, la negación, el verbo y el destino en cada lectura. Una
   banda más intensa no determina por sí sola la claridad o la distancia.
   Nunca convertir una relectura de un pedido anterior en una orden.
3. Si dos salas parecen responder juntas, revisar las entregas y después
   los recibos. Dos cruces de activación pueden corresponder a una sola
   entrega. Si una primaria llega tarde desde otra sala, comprobar si
   cedió el intervalo a una secundaria ya publicada. Un nuevo episodio
   tras el silencio debe seguir siendo posible. Para reproducir el caso
   usar `secondary_commit::` de `room_pipeline`, con las fuentes de
   prueba. Distinguir la repetición de la voz de los envíos previstos
   para varias lámparas de un mismo grupo.
4. Si una pregunta pide dos luces en orden, comprobar el texto completo
   de ambas lecturas, la modalidad, los dos destinos y los permisos de
   las hojas. El ensayo `voice_admission::modal_pair::` de `e2e` usa
   sólo servicios simulados. Una diferencia de destino, una negación o
   una segunda cláusula incompleta debe impedir el envío por esta vía.
5. Si se sospecha una diferencia de reloj, seguir
   [PR9](../../tests-v2/voice_lab/CAPTURE_CLOCKS.md) en el servidor con
   la cuenta de ejecución. Usar sólo la lectura de contadores. Conservar
   el número de relecturas y el mayor desfase observado junto al ajuste.
   Una serie inválida se repite completa. La deriva estimada no permite
   asignar una habitación.
6. Antes de revertir la versión, verificar los pendientes de todas las
   comparaciones y la copia de seguridad. El reinicio vacía el archivo
   cifrado en memoria. Para volver con el instalador KZA, usar
   `--user rollback v2.5.49` y volver a verificar los servicios y la
   captura. En esa versión se pierde la protección de publicación tardía,
   la nueva forma de pedir dos luces y la distribución por bandas.

### Explicar un pedido incompleto y el nivel de ambos canales

**Estado** `proposed` · Nexa 2.5.51 · 17 de diciembre de 2026 UTC.

Si Nexa contesta que no puede confirmar el cambio, mirar el recibo de la
orden y el estado de la luz antes de interpretar la respuesta. En esta
versión, «No puedo confirmar ese cambio» puede sustituir una afirmación
del modelo que no estaba respaldada por la ejecución. Una primera frase
ya emitida no se puede retirar. La protección es lingüística y parcial.

1. En **Casa**, distinguir el nombre oído, el verbo, el destino y el
   estado final de cada dispositivo. Si el texto dice «pagá la luz» o
   sólo hay un adjetivo, puede haber una aclaración o un descarte. Una
   factura también es una interpretación posible. Nunca unir fragmentos,
   convertir el adjetivo en una orden, relanzar un pedido anterior o
   utilizar una conversación para autorizar una acción.
2. Si la respuesta se corta, comprobar el fin de generación y el recibo
   de reproducción. Un cierre por límite de longitud o filtro, una
   desconexión o una cancelación pueden dejar fuera del próximo turno el
   intercambio completo. No concluir que el parlante emitió sonido sólo
   porque hay una respuesta generada. Para ensayos locales usar las
   pruebas `off_request::unbacked` y `room_lighting::stream_end` con
   dobles, sin acceso a los dispositivos.
3. Si no hubo captura del pedido, comprobar primero la revisión privada y
   la pausa para visitas. No habilitar nada a partir de una lectura fallida.
   Con la revisión autorizada, desde el checkout exacto de esta versión
   consultar un bloque cerrado de cada sala con el cliente de ejecución.

```sh
ssh -o BatchMode=yes nexa /opt/nexa/ml-venv/bin/python -IB - private-raw-pairs < deploy/nexa/watch_audio.py
```

El modo incluye los contadores anteriores. Si sólo interesa la voz ante
señal tenue, usar `private-soft-voice` en su lugar. Los modos son
excluyentes. Esperar al cierre de otro minuto y verificar el reloj del
bloque antes de acumular lecturas. Un bloque ausente, incompleto o
repetido no cuenta como silencio.

| Indicio privado | Cómo interpretarlo |
| --- | --- |
| `raw_live_zero` y `raw_live_unit` | Cuadros de 80 ms enteros a cero y cuadros de magnitud máxima uno, respectivamente. Son categorías disjuntas. |
| `raw_both_floor` | Ambos canales entre −1 y 1 durante todo el cuadro. |
| `raw_mismatch` | Diferencias entre la clasificación S16 de entrada y la anterior del canal activo. Revisar el recorrido de conversión. |
| `raw_during_floor_raised` o `raw_during_floor_strong` | Subbloques de 20 ms con energía en el otro canal al quitar la componente continua, durante piso del activo. Hay cuatro por cuadro. |
| `soft_opportunities`, `soft_assessed` y `soft_speech_like` | Oportunidades, evaluaciones y actividad de voz en el otro canal durante señal tenue. Calcular cada proporción con su propio denominador. |

Si hay recortes vigentes, [AC9 y AC10](../../tests-v2/voice_lab/ACOUSTIC_ONLY.md)
permiten compararlos de a uno en la vista privada. El lector
`deploy/nexa/acoustic_counts.py` requiere el cliente local autenticado
y la conexión viva del panel. Llamar a `collect(api, ws)` desde ese
cliente. Pedir la vista exclusiva `acoustic_only` sólo con el protocolo
completo. Descartar todo ante caducidad, relevo de sesión, cambio de
inventario o repetición de una entrega. Informar sólo los conteos finales.
No registrar las respuestas, el canal de control ni las credenciales.

Una ventaja en nivel puede ser ruido o una diferencia de ganancia.
Si el resultado pasa a `indeterminate` al acotar el redondeo, no hay
una preferencia robusta. Si aparece `clipped`, revisar la cercanía al
límite digital. En ambos casos, mantener la configuración hasta contar
con mediciones de voz comparable. Los recuentos por sí solos no eligen
canal, sala, firmware ni ganancia.

Antes de revertir, verificar el inventario y los pendientes de revisión,
la copia y el estado de la versión anterior. El reinicio vacía la memoria
cifrada. Usar `/opt/nexa/deploy/install-release.sh --user rollback v2.5.50`
con la cuenta de ejecución y verificar de nuevo los servicios y las cuatro
salas. Se pierden los contrastes nuevos y las salvaguardas de respuesta.

### Cuando el pedido termina antes de la frase

**Estado** `proposed` · 2026-12-15 · Nexa 2.5.25. Una cita, una negación
o una corrección puede quedar fuera del recorte que recibió el reconocedor.
El servicio de audio comprueba el comienzo y vigila los 24 bloques siguientes
al cierre en la misma captura. Solo guarda el veredicto durante unos segundos.
La observación transcurre en paralelo con el reconocimiento. Antes de una
acción local o de una propuesta de acción del modelo se requiere evidencia
de silencio válido de ese mismo pedido. Una consulta local de hora o estado
no espera esa comprobación. El silencio por sí solo nunca autoriza nada.

| Motivo | Qué revisar |
| --- | --- |
| `speech_continued` | La voz siguió después del final detectado. Revisar pausas y segmentación. |
| `speech_tail_unavailable` | No se pudo probar el silencio. Comprobar pérdida de tramas, ceros digitales, reproducción local, cierre de captura y conexión con audio. |
| `speech_tail_expired` | Venció el pedido o el permiso de seguimiento. No volver a enviar el pedido. |
| `stale_voice_stream` | Cambió la suscripción mientras se esperaba la evidencia. Revisar reconexiones. |

El margen suma hasta 1920 ms de observación acústica desde el cierre,
además del tiempo de segmentación. Una pausa aún mayor puede dejar
información fuera y una segunda persona puede vetar una orden válida.
No deducir seguridad absoluta de los ensayos. Ver
[medición y límites](../research/2026-12-15-nexa-laboratorio-de-voz.md#continuación-y-pérdidas-de-audio).
Para retirar el cambio, comprobar el cierre de las lecturas privadas y
usar `deploy/install-release.sh --user rollback v2.5.24` desde la
instalación verificada de Nexa. Esa versión carece de este resguardo.
Mantener el bloqueo de ensayo durante la revisión de una regresión de
acciones, comprobar el manifiesto de destino y relevar de nuevo las cuatro
salas. No reutilizar ningún audio anterior para comprobar acciones.

### Cancelaciones y pedidos de aclaración

**Estado** `proposed` · 2026-12-15 · Nexa 2.5.26. Una explicación
meteorológica opcional solo puede omitirse si cierra el pedido de luz.
«Nexa, apagá la luz del living, hace frío» conserva la orden. Una
rectificación posterior, por ejemplo «perdón, cancelá», ya no se descarta
junto con la explicación. Confirmar ambos casos con el servidor simulado
de `voice_admission::cancel_guard`, nunca contra dispositivos reales.

El control de continuación también cubre preguntas de aclaración de sala,
avisos por fragmentos débiles y fragmentos nominales breves del hogar que
podrían iniciar una cita. Si aparece más voz o falta la observación, el
turno se descarta antes de responder. La comprobación hecha solo para
responder no autoriza una propuesta del modelo. Una consulta como
«¿qué es la luz?» o «¿cómo está la luz del escritorio?» puede seguir su
camino habitual sin esa espera. Una frase corta ambigua todavía puede
quedar en silencio si no hay evidencia suficiente.

Al comparar candidatos, distinguir una respuesta a una frase de control
de una acción sobre un dispositivo. Conservar ambos indicadores. Ver el
[ensayo de continuaciones](../research/2026-12-15-nexa-laboratorio-de-voz.md#cancelaciones-y-continuaciones).
Si hay una regresión, completar primero las comparaciones privadas y
verificar el respaldo. Desde `/opt/nexa` usar
`deploy/install-release.sh --user rollback v2.5.25`. Esa versión puede
omitir una cancelación posterior a una explicación meteorológica. Usar
el modo de ensayo al investigar ese supuesto.

### Ensayo de voz sin ejecución

**Estado** `proposed` · 2026-12-15 · Nexa v2. En 2.5.24 se propone
observar pedidos de prueba con la captura de la instalación y sin encender
dispositivos. Un interruptor fijo al arrancar evita que un cambio de
consentimiento, una pausa o un fallo del archivo reactive la ejecución.
Sustituir un único cliente de Home Assistant dejaría abiertas otras vías
de salida, como temporizadores o respuestas habladas.

1. Como operador de Nexa, avisar a los habitantes. Esperar que terminen
   las lecturas privadas útiles y guardar una copia comprobada de la
   configuración y de las unidades. Para un ensayo temporal como usuario
   `nexa`, comprobar que la orden de arranque efectiva sea la del paquete.
   En una extensión propia y reversible de `nexa-brain.service`, mantener
   esa misma orden con `--voice-evaluation-only` agregado al final.
   Aplicar la actualización de unidades de usuario y reiniciar Brain
   mediante el procedimiento de KZA. El argumento solo puede activar
   el bloqueo. Una versión antigua que no lo reconozca rechazará el
   arranque. No se necesita modificar ni duplicar `/etc/nexa`.
   En una instalación ya configurada para ensayos también sirve
   `voice_evaluation_only = true` bajo `[audio]`. Por defecto está
   desactivado y la clave se omite.
2. Comprobar la versión de Brain, la conexión con audio y el aviso
   **Ensayo de voz activo** en la revisión de Casa o Acceso. Verificar
   además que el estado administrativo de la revisión tenga
   `voice_evaluation_only` explícitamente a `true`. Si el dato falta, está
   desactualizado o hay procesos de versiones distintas, suspender el
   ensayo. Nunca probar una acción para averiguar si está bloqueada.
3. El bloqueo comprende los pedidos de voz de todas las salas. Ocurre
   antes del enrutador y del modelo conversacional. Los controles
   manuales, las tareas ya programadas y la interrupción acústica de una
   reproducción son independientes. La prueba no requiere ningún cambio
   en Home Assistant.
4. Únicamente con consentimiento vigente y sin visitas, anotar sala,
   hora, cantidad de pedidos y pausas esperadas. Separarlos al menos
   12 segundos. Para cada intento buscar primero la actividad acústica,
   la publicación y el turno con `admitted=false` y motivo
   `voice_evaluation_only`. Los descartes previos al turno, incluidos
   duplicados o audio vencido, pueden no producir ese evento.
5. Solo un intento archivado en la ventana privada permite la lectura
   inicial del ensayo. En la vista privada se distingue pendiente, con
   texto, vacía, fallida, vencida, cancelada u omitida por falta de
   capacidad. Borrar un pedido retira su fila y cancela las lecturas
   iniciales pendientes en esa ventana. Las alternativas de las filas
   vigentes pueden continuar al quedar libre el sistema. Una conversación
   sin intento cercano puede orientar la búsqueda de un nombre perdido.
   Un pedido anunciado que falta en ambos registros también cuenta como
   omisión. La ausencia de respuesta hablada es esperada durante el ensayo.
6. Al aparecer visitas, pausar y borrar audios. El bloqueo de ejecución
   sigue activo aun en pausa. Para salir del ensayo confirmar que la tanda
   terminó, agotar las comparaciones útiles y avisar antes de reactivar
   la voz. Quitar solo la extensión del ensayo tras verificar su huella.
   Restaurar la configuración compatible comprobando cambios intermedios.
   Recargar las unidades de usuario, reiniciar Brain y verificar el estado
   desactivado. Para volver a 2.5.23 quitar primero tanto el argumento
   como la clave nueva si se usaron,
   usar `deploy/install-release.sh --user rollback v2.5.23` desde la
   instalación y comprobar el manifiesto, servicios y panel. El respaldo
   no contiene los pedidos de la ventana efímera.

Pruebas reproducibles en `nexa-brain/tests/e2e/voice_evaluation.rs`,
`pipeline::review::tests`, `routes::voices::private::tests` y
`frontend/tests/privateReview.test.ts`. Los resultados del panel representan
una interpretación con gramática y casa simulada. Este modo no acredita
admisión normal, ejecución de una acción ni audibilidad en un parlante.

### Separar voz tenue, competencia entre salas y cierre del turno

Estado propuesto para 2.5.52, 17 de diciembre de 2026 UTC. La
[comparación de laboratorio](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2552)
distingue simulación, pruebas nativas y observación del servidor. El
cambio no baja los umbrales de activación. No admite conversaciones
como vía de despacho.

1. Antes de intervenir, comprobar la vigencia del consentimiento, la
   pausa de visitas y la disponibilidad del inventario privado. Registrar
   únicamente totales. Desglosar pedidos, seguimientos, tomas incompletas
   y conversaciones. Las lecturas de revisión pendientes, interrumpidas,
   sin texto o rechazadas por calidad no prueban que un micrófono estuviera
   en silencio. Una comparación de relleno después del turno tampoco es
   otro pedido. El programador puede reanudar la revisión al vencer una
   reserva de voz sin esperar el siguiente período completo. La voz en
   directo conserva prioridad.
2. Mirar la edad de trama y los contadores al principio y al final del
   intervalo. Separar un fallo de frescura de un rechazo de arranque por
   muy bajo nivel. Con PCM idéntico se comprueba también la cola de
   captura. Si llegó contenido distinto, una fracción de cuadro o una
   discontinuidad, se descarta la sospecha anterior antes de usar una
   respuesta del DSP. No se renueva el plazo de 250 ms de dicha respuesta.
   No reiniciar el bus USB por una sola lectura de nivel.
3. Para ver las rachas que alternan entre piso y señal tenue, usar el
   lector de esta versión de `deploy/nexa/watch_audio.py` con el modo
   único `private-mixed-voice` y el entorno de ejecución local de Nexa.
   En [HF16](../../tests-v2/voice_lab/PEER_EDGE.md) el primer cuadro de
   la banda nueva cierra los 25 anteriores. No se lo cuenta dos veces.
   Comparar `mixed_opportunities`, `mixed_assessed` y `mixed_speech_like`.
   Una oportunidad sin evaluación queda sin resultado.
4. Para estudiar una discrepancia, el cliente local de confianza puede
   invocar `private_coverage(connect, reset_pairs=True)` en la cuenta de
   ejecución. Usar el lector íntegro de esta versión y el socket privado
   de audio. Es una opción de la función, sin argumento de línea de
   comandos. No combinar modos ni reenviar los campos al panel. Un
   retorno 1 invalida la consulta y un 3 indica que faltan salas. No
   completar con datos de una consulta anterior.
5. [HF18](../../tests-v2/voice_lab/VOICE_PAIRS.md) distingue ventanas de
   actividad sostenida, breve, sin pico y sin lectura válida. Separar
   las cuatro bandas. El activo conserva el contexto del detector. Para
   comparar con igual estado inicial, usar el subconjunto
   [HF20](../../tests-v2/voice_lab/PEER_RESET.md). En cada banda y fila
   calcular `peer_known − both` y `active − both` entre parejas con
   `known`. Son positivos de un solo canal. No sumarlos a los de HF18.
   La banda mixta queda fuera de HF20. La revisión se pierde si la
   concesión deja de ser válida mientras se consulta su estado. No
   prolongar el permiso ni cambiar de entrada a partir de esos totales.
6. Si se entendió el texto pero no se resolvió la habitación, revisar
   las señales de ambigüedad. Cuando otra sala ya reúne dos cuadros
   de voz capaces de disputar la ventaja al cierre, el origen puede
   dejar de ser inequívoco. No se otorga la orden al competidor ni se
   vuelve a publicar. Un pedido sin destino que requiere aclaración
   no debe ejecutar la acción. Comprobar por separado la dirección
   del pedido, el destinatario, los desacuerdos entre lecturas, el
   estado de la cola de voz y los recibos de la casa. Una respuesta de
   estado retirada o contradictoria no debe revelar el estado.
7. En 2.5.52 una lectura como «Nexa, a apagar el escritorio» puede
   producir una aclaración local. Es un fragmento ambiguo. No utilizar
   el verbo de una lectura y el destino de otra. En seguimiento puede
   quedar en silencio con el código `unverified_light_followup`.
   La aclaración no demuestra una orden enviada. Verificar el recibo
   y los efectos de cada paso antes de atribuir un cambio a Nexa.
   Para reproducir el caso sin dispositivos, ejecutar las pruebas
   `room_lighting::off_request::unbacked::desk` con la casa simulada.

Antes de instalar o volver, verificar los contrastes aún útiles, la
cola privada, el respaldo de configuración y la versión anterior. El
reinicio destruye la clave y las tomas de la ventana. Si hay una
regresión, volver con la cuenta de ejecución y el instalador KZA mediante
`/opt/nexa/deploy/install-release.sh --user rollback v2.5.51`. Revalidar
la captura de hardware, la única suscripción de órdenes y la edad en
cada una de las cuatro salas. El retorno elimina los contrastes nuevos
y las correcciones de arbitraje y lenguaje. No probar la reversión
con acciones físicas.

### Evaluar la coincidencia de una frase sin activar la casa

La candidata 2.5.53 quedó en laboratorio el 19 de diciembre de 2026 UTC.
Al preparar su paquete se mantuvo 2.5.52 en el servidor. Consultar siempre
el destino real de `current` y la huella del manifiesto. Una etiqueta de Git,
un directorio de pruebas o una pantalla de desarrollo no confirman qué
versión está respondiendo.

1. Antes de cualquier reinicio, comprobar la pausa para visitas, el estado
   de persistencia de la preferencia, el modo de ensayo y la vigencia de
   cada muestra en la revisión privada. Si cambió la revisión o el número
   de tomas durante la consulta, repetir el recuento sin unir páginas de
   dos ventanas. No recuperar claves ni copiar el audio para alargar el plazo.
2. Comparar la lectura original, la segunda con ajuste y la tercera de
   Whisper large-v3 en CPU. Para ver el efecto de la ganancia de pico,
   el filtro de 100 Hz y el otro canal, exigir el mismo intervalo y
   distinguir datos pendientes, descartados y completos. Una lectura de
   seguimiento no demuestra que el pedido anterior haya sido admitido.
3. Si la versión en servicio admite la sonda y está instalada con los
   pesos locales verificados, abrir **Frase completa · Comparación local**
   sólo en el panel privado. Es una comparación del recorte con cuatro
   expresiones de encendido y apagado de luz o escritorio. La banda es un
   límite inferior de puntaje. Una abstención, una ausencia de lectura
   y una coincidencia son resultados distintos. La ausencia puede deberse
   al tipo de toma, la duración, el plazo o el motor. Nunca usar el
   resultado para emitir una orden ni llenar las palabras que faltan.
4. Si hay un inicio recortado, contrastar el disparo y la publicación.
   Una sala que perdió la elección puede no tener la segunda observación.
   Al llegar al máximo con medio cuadro puede faltar la comparación
   estéreo del final. No deducir que ese canal estuvo mudo.
5. Verificar los recibos sólo contra la casa simulada. No confundir el
   pedido de una luz del escritorio con el del grupo y Cosmos. Un rechazo
   o una aclaración tampoco autoriza a convertir el turno siguiente en
   una orden de otra clase. Consultar los
   [resultados y límites](../research/2026-12-15-nexa-laboratorio-de-voz.md#mediciones-de-la-candidata-2553).

En un ensayo de instalación aislado, conservar el paquete previo,
verificar ambos `SHA256SUMS` y probar el regreso a `v2.5.52` con
`install-release.sh`. Mantener Home Assistant y los conectores físicos
fuera del ensayo. La reversión de una versión no restaura la ventana
cifrada perdida al detener el proceso.

### Recuperación del proceso de voz

Si el cerebro se detiene, comprobar el estado de la unidad y el contador de
reinicios antes de tocar el socket. El proceso comprueba la propiedad y la
exclusión mutua al recuperar un socket huérfano. Un fallo breve al aceptar
clientes tiene reintentos acotados. Una avería persistente o un fin inesperado
del servidor debe quedar visible como fallo para que systemd lo recupere.
No eliminar el socket manualmente mientras pueda existir otro propietario.

Solo se inicia el relevo de la preferencia privada con señal de cierre,
ambos trabajos terminados correctamente y dentro de dos segundos. Si la
escritura ya empezó, se espera con el bloqueo tomado. El supervisor limita
la parada completa. Si el proceso muere justo después de publicar el
marcador mediante renombrado, el arranque puede verlo igual que en un cierre
normal. Después de cualquier caída comprobar el modo de revisión. Para
visitas, pausar y verificar la confirmación antes de continuar. El marcador
no contiene las grabaciones y el reinicio destruye la ventana.

## Cuando HA deniega el acceso

| Señal | Comportamiento y siguiente comprobación |
| --- | --- |
| 403 en la lectura completa | Se frenan las acciones y las reconexiones activas. La lectura completa programada detecta la recuperación. El responsable de HA debe revisar el origen del tráfico y los bloqueos que correspondan. |
| 403 en un servicio aislado | Revisar el permiso de ese servicio o entidad. El rechazo aislado no invalida el catálogo completo. |
| 401 | Se bloquea el uso de la credencial rechazada. Si una lectura completa posterior vuelve a rechazarla, `credentials_paused` suspende los intentos de ese cliente. Revisar la credencial en su ámbito y coordinar una recarga autorizada. |
| Error transitorio o datos vencidos | El panel muestra el último estado mientras sea válido. Al vencer la observación pausa los controles. Para consultas por voz se exige una observación vigente de la entidad autorizada. |

Para saber si el servicio está activo, usar `systemctl is-active ha-core.service`
en su servidor. Para comprobar la integración, buscar una lectura completa
nueva de Nexa. Una consulta anónima a `/api/` por loopback puede contar como
fallo de autenticación y bloquear a todos los clientes de esa dirección.
No sondear la API con credenciales improvisadas ni ejecutar bucles de prueba.
Correlacionar horario, dirección de origen y cliente en los registros autorizados.
Una dirección local puede ser compartida por varios procesos. Un nombre de
cliente HTTP no identifica por sí solo al responsable. Un bloqueo observado en
HA se trata en ese sistema, con autorización separada.

Una denegación global invalida las órdenes que esperaban y detiene los efectos
pendientes de una escena, aunque el acceso vuelva antes de liberarse el dispositivo.
Los efectos ya enviados pueden haberse producido. Una actualización posterior
no vuelve a emitir la orden.

### Distinguir una pérdida de voz de una denegación de HA

Desde el checkout de KZA, consultar el último estado que recibió el cerebro
de Nexa. La sonda sólo usa `BrainControlService/GetHealth` por el socket
local. No inicia sesión en HA, solicita nuevos estados ni repite órdenes.

```bash
bash deploy/nexa/watch-audiod-arch.sh --home-health --once
bash deploy/nexa/watch-audiod-arch.sh --home-health --samples 13 --interval 10
```

Sin `--samples`, `--home-health` toma una sola muestra. La primera es
inmediata y cada línea JSON tiene `v=home-health-v2`.
`ms` mide el tiempo desde el inicio de la sonda y `brain_ms` la antigüedad del
proceso. Si esta última retrocede, separar los intervalos. Varias muestras
pueden corresponder a una misma lectura de HA. Usar `consecutive_failures`
para conocer la racha de errores de actualización, sin sumar sus valores.

- `ha=forbidden`, `unauthorized` o `credentials_paused` producen
  `access_denied=true`. Revisar el rechazo antes de ajustar la captura.
- `voice_stream=offline` o `connecting` indica que falta la conexión de voz
  aunque `ha=ok`. Verificar audiod y la suscripción de Brain.
- `healthy=true` requiere Brain sano, flujo de voz conectado, `ha=ok` y cero
  fallos consecutivos, sin señales de pérdida de continuidad desde la lectura
  válida anterior. Comprobar también la disponibilidad del destino en
  Casa. La sonda no mide audibilidad, activaciones ni acciones físicas.
- `cause=payload` indica una respuesta incompatible o incompleta.
  `brain_rpc` indica un fallo al consultar el socket. No inferir que HA
  rechazó credenciales a partir de estos errores.

Brain conserva los contadores `stream_losses` y `subscribe_failures`. La
primera lectura válida establece la referencia (`continuity=initial`).
Si aumentan los contadores aparece `loss`, aun cuando el flujo ya se haya
recuperado. Si la antigüedad del proceso o un contador retrocede aparece
`reset` y la comparación vuelve a empezar desde esa lectura. El máximo
de un contador produce `saturated`. En los demás casos figura `stable`.
La sonda marca degradación por pérdida, reinicio detectado o saturación.
Una lectura inválida no borra la última referencia válida.

Una serie sana sólo describe lo observado. Un rechazo transitorio de HA
que se resuelve antes de la siguiente lectura puede pasar inadvertido. Lo
mismo ocurre con reinicios sin retroceso visible de tiempos o contadores.
Las pérdidas corresponden al flujo entre servicios y no identifican por sí
solas un micrófono ni cuántos pedidos se perdieron.

El código de salida es 0 si todas las muestras están sanas, 3 si se leyó
algún estado pero hubo degradación o datos incompletos, 1 si no se obtuvo
ningún estado y 2 para argumentos inválidos. Un fallo de SSH puede producir
su propio código. Conservar estas líneas separadas de las muestras de audio
de `--samples` y verificar una lectura completa nueva después de recuperarse.

## Interpretar los recibos

| Estado | Qué significa |
| --- | --- |
| En curso | La orden ya tiene identificador. Usar **Consultar recibo** y esperar. |
| Confirmado por Home Assistant | HA informó un estado posterior al envío, compatible con el pedido en todos los dispositivos. No acredita una medición física independiente. Para la luz o el aire predeterminado, Nexa indica el resultado y la sala si el destino es único. |
| Orden enviada | HA aceptó la solicitud. Venció la espera o faltó evidencia del efecto. Nexa responde «Mandé la orden». |
| Incompleta | Abrir **Resultado por dispositivo**. Los pasos restantes se omiten tras el primer fallo. Comprobar qué cambió antes de actuar. |
| Falló | Revisar el motivo para distinguir una orden que nunca salió de un rechazo de HA. |
| Sin confirmar o recibo ausente | Consultar por el mismo identificador y revisar el estado real. Un recibo ausente no prueba que la orden haya fallado. |

Si el dispositivo ya estaba en el estado pedido, una observación nueva puede
confirmar que sigue así. El recibo no atribuye la causa de un cambio a Nexa.

En la respuesta hablada, «Luz apagada en el escritorio» identifica el
dispositivo confirmado aunque la orden haya entrado por otra sala. Se usa el
destino autorizado, sin leer en voz alta nombres libres de dispositivos. Si
la habitación es ambigua o no hay una descripción segura, se conserva «Listo».
Al indicar grados se distingue el ajuste del aire de la lectura ambiente.
«Escena confirmada» requiere confirmación de todos sus efectos.
Si un recibo figura como confirmado pero su entidad u operación difiere del
pedido, está vacío de efectos o alguno no está confirmado, la voz responde
«No pude confirmar la orden». Revisar el detalle antes de repetirla.

Si se pierde la respuesta al envío, Casa consulta por identificador y realiza
hasta tres consultas automáticas adicionales. Las consultas no repiten la
acción. Tras agotar las consultas con resultado incierto o ausente, **Ya revisé
el dispositivo** habilita emitir una orden nueva en esa vista. El botón conserva
el resultado original y no envía una acción. Una orden en curso mantiene el
bloqueo de su tarjeta.

El proceso de brain conserva hasta 1.024 recibos terminados en memoria. La
consulta de diagnóstico devuelve hasta 128. La conversación conserva hasta 128
turnos admitidos y la vista solicita 50. El resultado de la acción y el de
reproducción son independientes. No hay garantía de deduplicación después de un
reinicio o del vencimiento por capacidad. La revisión manual pertenece a la vista.

## Comprobar luces, climatización y escenas

Usar las frases de **Casa** en la tarjeta correspondiente. Se generan a partir
de destinos autorizados y se validan con el enrutador antes de mostrarse. Los
nombres y capacidades concretos dependen de la instalación.

- «Nexa, ¿está encendida la luz del living?» y «Nexa, ¿qué temperatura hay en el
  living?» consultan datos recientes sin pedir una modificación.
- «Nexa, poné la luz del living al 40%» requiere un grupo o una luz regulable.
- «Nexa, encendé la luz del escritorio en tres mil kelvin» requiere soporte de
  temperatura de color. Se puede combinar con brillo, por ejemplo «dos mil
  setecientos kelvin al 40%». Verificar los límites de cada lámpara en Casa.
- «Nexa, prendé el aire del living en frío» y «Nexa, poné el aire del living a
  veintidós grados» requieren modos y valores admitidos por el equipo.
  Si Home Assistant omite `target_temp_step`, Nexa admite grados enteros.
  Ante «veintidós coma cinco grados» explica el límite sin redondear ni
  enviar la orden. Si el equipo informa un paso de 0,5 °C, puede usarlo.
- Para una escena con nombre repetido, indicar la sala o usar la frase general
  ofrecida en Casa. Para escenas de mañana, usar «matutina». La palabra
  «mañana» conserva el significado de tiempo futuro.

### Distinguir un ajuste local de una confirmación sin recibo

**Estado** `proposed` · 24 de diciembre de 2026 UTC · candidata posterior a 2.5.86.

Si se oye una confirmación pero la lámpara no cambia, buscar el recibo del
mismo turno. La respuesta del modelo, el fin de la reproducción y el estado
actual de la luz por sí solos no demuestran que se haya ejecutado la orden.

1. Revisar la activación y la captura completa, incluido el final. Si hubo
   habla durante la respuesta anterior, comprobar el inicio retenido del
   nuevo pedido. Una pausa corta, el cierre del parlante o el fin del período
   de espera no recuperan por sí solos una sílaba perdida. Distinguir una
   continuación recortada de una nueva activación completa.
2. Para «Nexa, dejame la luz al 40%», comprobar que se oyó un nivel absoluto
   y que el verbo, la luz y el valor corresponden al mismo pedido. También
   puede haber una pausa tras el nombre. «Un 40% más baja» expresa un cambio
   relativo. No interpretarlo como un nivel final del 40%.
3. Para «Nexa, poné la luz de acá de color amarillo», verificar el origen
   inequívoco, una única luz local autorizada y la capacidad de color RGB.
   «De acá» y «de aquí» remiten a la sala de origen. No elegir otra sala
   si falta esa luz, si se nombraron dos destinos o si hubo una retractación.
   El amarillo solicitado corresponde a `[255, 255, 0]`.
4. En estas vías directas se exige una activación primaria sin competencia
   de al menos 0,60 y sin marca de inicio perdido. Un fragmento de conversación,
   una coincidencia en el segundo canal o una sugerencia del modelo no
   conceden ese permiso.
5. Ante una confirmación breve de un ajuste sin recibo, como «Listo» o
   «Quedó al 40%», buscar el aviso «No puedo confirmar ese cambio» en la voz
   y en el panel. La afirmación sin respaldo queda fuera del historial
   del siguiente turno. Puede haberse oído una explicación anterior al
   aviso. Probar también una negativa y una cita de ejemplo. El filtro
   reconoce formas concretas y puede omitir otras paráfrasis.

Para comprobar la ruta sin tocar la casa, usar las pruebas con servicios
simulados desde el checkout de desarrollo.

```bash
cargo test --locked --offline -p nexa-brain --test e2e -- '::truth::adjustment::' '::brightness_leave::' '::color_here::' --test-threads=1
```

Si aparece un cambio indebido, suspender la promoción. Si ya se instaló
sobre 2.5.86, verificar el respaldo, el estado y la caducidad de las
comparaciones privadas antes de revertir con el instalador de usuario a
`v2.5.86`. Un reinicio de Brain elimina las muestras de memoria. No reenviar
el pedido para confirmar un efecto ni ampliar su plazo de conservación.

## Validación operativa con autorización

1. Antes de promover, completar la revisión independiente y el
   [procedimiento de despliegue](../architecture/DEPLOYMENT.md). Publicar,
   instalar, reiniciar o revertir en producción requiere GO explícito. Conservar
   el rollback anterior y mantener fuera de la release el estado y los secretos.
2. Con acceso restablecido por el responsable de HA, verificar una lectura
   completa nueva y la desaparición del aviso, sin repetir órdenes anteriores.
3. Con autorización para las pruebas físicas, anotar el estado inicial. Desde
   cada sala, consultar una luz por voz y verificar destinatario y salida de voz.
   Luego probar por separado voz y panel para encendido, apagado, intensidad,
   modo y consigna de clima y una escena revisada. Comparar cada recibo con el
   cambio observado y volver al estado inicial acordado.
4. Registrar por sala el total de intentos, activaciones, turnos admitidos,
   respuestas audibles, efectos observados, errores, duplicados y tiempo de
   respuesta. Detener la prueba ante un destino incorrecto o una duplicación.
   Simular cortes, credenciales rechazadas y respuestas perdidas solo en pruebas
   aisladas. No provocar bloqueos reales para validar el manejo de errores.
