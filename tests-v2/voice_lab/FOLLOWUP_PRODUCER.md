# OF5-P · Marcas de una segunda intervención tras una respuesta

Estado propuesto. Ensayo de productor para audiod
`afa2d1ce26723f7778f6ddc84dabd721c67386b6` frente a las condiciones
de Brain `b8beb2f0243477c332b4904f91cf97f7910fe20b` y
`cf741513a732b507fb17a668282eb1c24831e11f` en
`followup.rs` y `command_tail.rs`. Solo se comparan hechos del
transporte. No se inyectan textos ni órdenes en Brain, no se llama a
Home Assistant y no hay grabación, reconocimiento ni reproducción reales.

## Contraste

Cada caso levanta su propio socket Unix temporal, una habitación, el
servicio real de Audio, una suscripción ordinaria y `RoomPipeline`.
Se usa la revisión inicial 0 o, antes de abrir la sala, se simula en
memoria el ciclo completo de sellado y reanudación hasta la revisión 2.
No se editan épocas en la publicación. El detector registra una única
activación. Voz y fondo proceden de niveles conocidos. No hay modelo
secundario. Se compara cada mensaje recibido, incluidos los bytes de la
segunda intervención. No se imprimen IDs, tiempos absolutos ni señales.

El primer comando y la comprobación de su cola Quiet son preparación
acelerada. Se envía audio a la zona simulada por el mismo RPC que usa la
síntesis, se comprueba que está hablando y se entregan tres cuadros de
fondo. Se cierra la reproducción y se toma como origen la recepción
exitosa en el cliente. La finalización del RPC es una aproximación a
`LightTurn::complete` tras una respuesta confirmada. La medición no
comprueba que dicho permiso esté abierto en Brain.

Luego se contrastan estas condiciones independientes.

* Separación temprana de dos cuadros de fondo y tardía de catorce
  (160 y 1120 ms de tiempo de señal). Quince cuadros consecutivos
  con VAD alto sin segundo disparo y ocho de silencio de cierre.
  Cada cuadro tiene 1280 muestras a 16 kHz. La captura incluye como
  máximo cuatro cuadros de prefijo y excluye el silencio final.
* Se consultan por UDS las 24 observaciones adicionales necesarias
  para Quiet. Se compara la identidad del padre, época, sala, tipo,
  calidad de la fuente, ausencia de corte, puntaje, marcas temporales
  y edad en la entrega y al resolver la cola. Una consulta con época
  equivocada debe devolver estado desconocido. Se exige una única
  entrega del padre y una de la continuación, sin descartes.
* El ensayo acelerado prueba la geometría y los campos del contrato.
  Una barrera después de los dos primeros cuadros de fondo separa las
  colas y garantiza que los siguientes proceden de otro lote. Sus
  tiempos de pared no equivalen a la duración de la señal.
* En el ensayo temporizado, cada cuadro tras el recibo se envía al
  extremo exclusivo de su intervalo de 80 ms, con plazos absolutos.
  Informar el inicio nominal de voz por separado del envío del primer
  cuadro completo y del instante que registra el productor al abrir el
  segmento. Rechazar la corrida si un envío pierde un período.
* Control sin prueba de reloj. Una sola inferencia del doble, en el
  último cuadro de cierre ya descartado del PCM entregado, tarda más de
  dos segundos. La publicación puede seguir disponible y Quiet puede
  comprobarse. La marca conservadora debe valer cero. No cambiar el
  reloj del equipo ni reescribir una marca del mensaje.

## Criterios de interpretación

La continuación temprana no debe demostrar un inicio estrictamente
posterior al recibo. Para la tardía se exige en la simulación una
cota distinta de cero, posterior al recibo y no posterior a la captura.
Con revisión 0 la primera candidata de Brain rechazaba el vocativo incluso
con una cota posterior. La segunda conserva la revisión inicial de audiod
si coincide con la del padre. El control de tiempo debe quedar fuera de ambas.
El límite después del recibo es estricto de ocho segundos en los dos
relojes y la cola no extiende la edad de captura de diez segundos.
También rigen la ventana y las demás reglas de Brain. Este ensayo
comprueba solo condiciones necesarias sobre el mensaje y sus relojes.

La fuente sintética usa el anillo SPSC. No reproduce la cola de ALSA.
`hw/alsa.rs` solicita un búfer de 320 ms y obtiene el tiempo negociado.
Si fueran 320 ms, el margen antes de cada lectura sería 401 ms por
el cuadro adicional y el redondeo. Si falta la medida, usa cero.
`AmbientClock::mark` toma el mínimo entre su observación y esa cota de
fuente y excluye lo ya en cola. La simulación carece de este adelanto
adicional. Una cota positiva aquí no acredita la de un dispositivo real.

## Reproducción

Desde la raíz del proyecto, sin hardware ni acceso a servicios instalados,
el primer comando incluye las dos pruebas lentas y el control rápido.
El segundo contrasta el resto del archivo sin repetir pruebas ignoradas.

```sh
cargo test --locked --offline -p nexa-audiod --test command_tail followup_producer:: -- --include-ignored --nocapture --test-threads=1
cargo test --locked --offline -p nexa-audiod --test command_tail
cargo clippy --locked --offline -p nexa-audiod --test command_tail -- -D warnings
```

Se esperan seis filas `nexa.of5p.v1`, tres aceleradas, dos temporizadas y
una con demora intencional. `bound_ms` es el adelanto o atraso firmado
respecto al recibo, nulo cuando la cota del mensaje es cero.
`transport_checks` resume la compatibilidad de las marcas y de la cola
con la segunda candidata. `first_candidate_checks` agrega el requisito
de revisión positiva que tenía la primera. Ambos campos derivan de los
mismos datos y ninguna proyección comprueba la aceptación de un pedido
en Brain. Se parametriza la ventana de audiod en 30 s, como el valor
declarado en `config/nexa/nexa.toml` de esta revisión. El productor no
conoce la ventana reducida de Brain ni sabe si la acción previa se confirmó.
