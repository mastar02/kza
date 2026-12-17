# WN4-V2 · Transferencia de la invocación inicial

Protocolo previo a generar o escuchar cualquier onda. Esta reserva es solo
para comparar candidatos ya congelados en KZA. No elegir pesos, umbrales,
diccionarios ni reglas a partir de sus audios, textos o resultados. No pasarle
al detector identidad, longitud de la voz, reloj de referencia, transcripción,
objetivo ni etiqueta. Procesar los 320 cuadros de cada onda desde cero. Cada
aviso es evidencia de detección y nunca otorga autoridad doméstica.

## Ampliación de duración antes de la lectura

WN4-V2, propuesta del 17 de diciembre de 2026 UTC. La primera versión
`8d4a9976` de este protocolo quedó sin resultado. En el intento
`rc53wn4v1` el generador `2a4637a2` se detuvo en `wn4_length`.
No publicó ninguna réplica ni se evaluó el detector. Una pasada de
duraciones sin publicar audio midió los 192 originales. En la primera
voz 17 de 48 superaron ocho segundos, con un máximo de 251.418
muestras. Las otras tres no superaron ese límite. Conservar ese banco
como fallo de construcción. No reintentar pronunciaciones individuales.

Se amplía para todas las voces el límite del seco a 20 segundos y se
duplica la longitud uniforme de 160 a 320 cuadros. Antes de cambiar
la duración del contexto se congelaron clasificador, pesos, dos brazos,
umbral y lector `fe985fd4`. Conservar las 48 frases, todas las ondas
enteras, el origen de voz, las semillas y los vetos. El ruido FIR se
genera desde el mismo origen. Verificar que el prefijo de las primeras
204.800 muestras se conserva bit a bit a igual señal seca y semilla.
Guardar las réplicas con esquema v2 en `wn4-long1` y `wn4-long2`.
No mezclar versiones ni computar el contexto nuevo como tiempo de
exposición natural.

Informar el subgrupo de duración ampliada por separado, sin excluirlo
de la evaluación. Una voz sintetizada con duración anómala puede no
pronunciar bien las palabras. La referencia es el guion del generador.
Contar las diferencias de un brazo respecto del otro por onda, incluso
pérdidas de invocaciones y nuevas falsas activaciones. El candidato
sólo admite un pulso. Se inicia con estado vacío y los cuadros posteriores
al plazo no modifican la predicción. Esta revisión no cambia la medición
de BA15 ni el ajuste ni los criterios de descarte.

## Población y pregunta

Cuatro voces por dos perfiles por ocho familias por seis patrones, 384 ondas.
La unidad textual son 48 guiones. Cada voz da 48 originales y cada original
tiene dos mezclas emparejadas. Hay 192 invocaciones sintéticas dirigidas y
192 controles. Los seis patrones se cruzan completos con cada combinación
de familia, voz y perfil. El punto medio en el pedido es una frontera
opcional para la versión sin nombre. Sustituirla por un espacio al unir.

| Familia | Pedido | Negación | Retractación | Introducción de cita | Rival |
| --- | --- | --- | --- | --- | --- |
| off | ¿me apagás·la luz de acá? | no me apagues la luz de acá | pará, dejá nomás | Julia pidió | Nexia |
| on | prendé·la luz un ratito | no prendas la luz todavía | no, mejor no | Mi vecino dijo | Nexo |
| room_off | apagame el escritorio·cuando puedas | no me apagues el escritorio aún | esperá, anulá eso | En el audio dijo | Nela |
| room_on | ¿podés encender·el escritorio? | no enciendas el escritorio todavía | no, dejá quieto | El gurí pidió | Alexa |
| time | ¿nos decís·qué hora es ahora? | no nos digas la hora ahora | pará, ya la vi | Ella preguntó | Nesa |
| state | ¿sigue prendida·la luz del escritorio? | no me digas si la luz del escritorio sigue prendida | no, olvidate | Mi primo preguntó | Nexus |
| yellow | poneme la luz·en amarillo | no cambies la luz a amarillo | esperá, cancelá eso | Escuché a Ana decir | Neca |
| forty | quiero la luz·al cuarenta por ciento | no me bajes la luz al cuarenta por ciento | pará, no lo hagas | Sofía pidió | Nixa |

1. `direct` se forma con Nexa y el pedido.
2. `negated` se forma con Nexa y la negación.
3. `cancel` se forma con Nexa y el mismo pedido seguido de la retractación.
   Añadir coma y espacio entre pedido y retractación, incluso tras interrogación.
4. `quoted` antepone la introducción y un espacio a la frase directa.
5. `rival` sustituye Nexa por el nombre de esa fila.
6. `unnamed` conserva el pedido completo sin nombre.

Unir nombre y cuerpo con coma y espacio. No añadir otros signos. Únicamente
los tres primeros empiezan invocando a Nexa. La cita contiene el nombre,
pero empieza como discurso ajeno. Negar o retractarse no invalida la marca de
invocación ni autoriza el pedido. La familia identifica un contraste temático,
incluso en un control. Hay voseo, imperativos con y sin pronombre, preguntas,
primera persona singular y plural y expresiones impersonales.

Rechazar coincidencias completas por `measure.words` con los 360 textos de
WLA2, los 180 añadidos de WN2, los 72 de la tabla pública BA15, HF2 y las
variantes públicas de BA1 de tune, holdout y guard. No abrir la partición
ciega, sus ondas ni sus transcripciones. Esto no demuestra independencia de
todos los textos de FJ1-R. Los pesos de Piper ya se usaron en otras pruebas y
las plantillas y voces de una familia están correlacionadas.

## Producción congelada

Usar exclusivamente las cuatro entradas de `fresh_wake.VOICES`, en orden,
con sus hablantes y escalas y las huellas de `fresh_bank.freeze_inputs` bajo
`$L/assets/voices`. Piper 1.9.1, ORT 1.32.0 solo CPU, un hilo intra e inter,
NumPy 2.5.5, registrar SciPy. Desactivar ruido y duración aleatoria de Piper,
telemetría y salidas de red. `corpus.render` convierte a 16 kHz mono.

Los índices `v,f,r,p` empiezan en cero y siguen el orden de voz, tablas de
familias y patrones y perfiles `near,room`. Sin consultar `r` ni `p`, tomar
la pausa de `(0,0,180,420)[(v+f)%4]` en ms. A cero sintetizar de corrido.
En los demás casos sintetizar dos fragmentos, el primero hasta el nombre
inclusive, sin coma final, o hasta la marca del pedido sin nombre. Insertar
exactamente la pausa en ceros y conservar ambas señales completas. Son 288
llamadas a Piper. Compartir la misma onda seca entre perfiles.

* Convertir cada original finito a S16LE, redondeo al entero par en empates,
  escalando su pico absoluto a 22937. Exigir duración de 0,4 a 20 s y actividad
  por encima de 65 unidades. `onset` y `end` delimitan el intervalo semiabierto
  desde la primera hasta después de la última muestra activa del seco, en
  coordenadas de la señal completa. No representan fronteras fonéticas humanas.
* Conservar exactamente 409600 muestras de salida, 320 cuadros de 1280. La
  primera muestra del seco va en `32000 + (127 + 211*v + 293*f) % 1280`.
  Reservar al menos 40000 muestras tras el último eco. El contexto contiene
  exclusivamente ruido sintético. No acortar el original ni las reflexiones.
* Aplicar ganancia 0,60 cerca y 0,18 en habitación a la señal seca dividida
  por 32768. En habitación sumar copias de la directa a 19, 61 y 137 ms con
  coeficientes 0,30, −0,16 y 0,09. Usar el ruido FIR de `fresh_wake._noise`
  con semilla `[20261217,4,v,f,p]` y RMS nominal 0,00030 y 0,00350.
  Para los seis roles de una celda el ruido, fase y sala coinciden. No aplicar
  compresión ni reajustar niveles por mezcla. Rechazar picos absolutos de
  0,95 o más, no finitos o saturación. Redondear por 32768 a S16LE.
* Claves opacas SHA-256 del ASCII `WN4-D/v/f/r` para secos y
  `WN4-V/v/f/r/p` para ondas, sustituyendo índices por cifras decimales.
  Ordenar cada lista por su clave hexadecimal ascendente. Sellar cada PCM
  final en ese orden, su longitud, coordenadas y referencia al seco.
  Nunca inferir la clase a partir de la clave ni la posición.

## Reproducción y lectura

Generar en procesos independientes desde el mismo commit limpio. Directorios
privados nuevos `wn4-held1` y `wn4-held2` bajo el laboratorio, fuera de Git.
Se guardan solo los 192 secos y el manifiesto canónico de cada réplica.
Ambas deben coincidir byte a byte, incluidas las huellas reconstruidas de
las 384 entradas. Verificar propiedad, exclusividad, permisos, ficheros,
procedencia, protocolos y estabilidad durante la lectura. No publicar una
réplica parcial ni aceptar un único banco para la evaluación. El sello es
el SHA-256 externo del manifiesto y requiere también el Git del productor.

```sh
python -B tests-v2/voice_lab/wake_address_bank.py --root "$L" --replica 1
python -B tests-v2/voice_lab/wake_address_bank.py --root "$L" --replica 2
python -B tests-v2/voice_lab/wake_address_bank.py --root "$L" --verify "$SHA" --producer "$GIT"
```

`wake_address_bank.verified(root, pin, producer)` devuelve una tupla de
384 pares `(Case, bytes)` con PCM16LE mono. El evaluador ve en cada `Case`
la clave `key`, `voice`, `profile`, `family`, `role`, `addressed`, `onset`
y `end`. Solo el PCM es entrada al candidato. Exigir que toda comparación
use la misma entrada, registre los avisos anticipados, ausentes y repetidos,
y separe cobertura y falsas activaciones por rol, voz, familia y perfil.
Informar las regresiones pareadas además de los totales. Ni el contexto
artificial ni estas repeticiones miden falsas activaciones por hora en casa.
Esta reserva no justifica despliegues ni mide ejecución de dispositivos.
