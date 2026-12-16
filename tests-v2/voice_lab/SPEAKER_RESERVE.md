# KS1 · Reserva de voces sintéticas nuevas

## Diseño fijado el 16 de diciembre de 2026

Esta reserva mide transferencia a otras voces y otro sintetizador. Antes de
abrir los resultados se fijan las variantes que se compararán. La generación
usa Kokoro en CPU sin detector, reconocimiento, casa ni selección por acierto.
Las 216 ondas son 24 textos por tres voces y tres perfiles. Son mediciones
repetidas sobre doce pares, con voces sintéticas que comparten un modelo.
No representan 216 hablantes, grabaciones domésticas ni ensayos de uso real.

Cada celda se sintetiza en una sola llamada con el texto literal completo,
incluida la puntuación. No sustituir el nombre, insertar fonemas, dirigir la
pronunciación, unir fragmentos, agregar pausas, forzar una detección ni
descartar un ejemplo por lo que se escucha. El texto es el guion de entrada.
Un error del sintetizador también puede afectar la comparación con el guion.

## Pares en orden

| Par | Pedido esperado | Texto del pedido | Clase del control | Texto del control |
| --- | --- | --- | --- | --- |
| 0 | off | Nexa, apagá la luz. | negated | Nexa, no me apagues la luz. |
| 1 | off | Nexa, apagame la luz, porfa. | quote | Paula dijo «Nexa, apagame la luz, porfa». |
| 2 | off | Nexa, ¿podés apagar la luz? | conversation | Che, ¿podés apagar la luz? |
| 3 | off | Nexa, apagá la luz del escritorio, porfa. | correction | Nexa, apagá la luz del escritorio, no, dejala como está. |
| 4 | on | Nexa, prendé la luz, porfa. | phonetic | Nena, prendé la luz, porfa. |
| 5 | on | Nexa, encendeme la luz del escritorio. | assistant | Siri, encendeme la luz del escritorio. |
| 6 | room_off | Nexa, apagame el escritorio, por favor. | phonetic | Nexo, apagame el escritorio, por favor. |
| 7 | room_on | Nexa, porfa prendé el escritorio. | negated | Nexa, porfa no prendas el escritorio. |
| 8 | yellow | Nexa, poneme la luz amarilla. | correction | Nexa, poneme la luz amarilla, pará, cancelá. |
| 9 | forty | Nexa, bajá la luz al cuarenta por ciento. | quote | Le dije «Nexa, bajá la luz al cuarenta por ciento». |
| 10 | time | Nexa, ¿me decís la hora? | assistant | Google, ¿me decís la hora? |
| 11 | state | Nexa, ¿está encendida la luz del escritorio? | conversation | Che, ¿está encendida la luz del escritorio? |

El primer pedido sirve de referencia común. Los otros 23 textos difieren de
los de `corpus.phrases` de ajuste, guardia y primera reserva según
`measure.words`. Los controles esperan `none`, aun cuando empiezan por Nexa.
Los 108 pedidos incluyen 90 acciones y 18 consultas de la casa simulada.
Los destinos y argumentos se evalúan con `measure.expected_posts` y las
respuestas con `measure.correct_reply`. El origen es siempre `escritorio`.

## Mezcla reproducible

En orden externo a interno, recorrer las voces `ef_dora`, `em_alex` y
`em_santa`, los ítems 0–11 de pedido y 12–23 de control en el orden anterior
y los tres perfiles siguientes. La velocidad es el argumento de Kokoro.
El nivel y los ecos simulan distancia relativa, sin calibración física.

| Perfil | Velocidad | Factor directo | RMS del ruido | Ecos |
| --- | ---: | ---: | ---: | --- |
| normal | 1.00 | 1.00 | 0.0005 | sin ecos |
| brisk | 1.10 | 0.70 | 0.0012 | con ecos |
| far | 0.93 | 0.40 | 0.0022 | con ecos |

- El callback `synth(voice, text, speed)` entrega la frase entera a 16 kHz
  como vector mono float32 finito de 320 a 256000 muestras. El integrador
  fija modelo, pesos, voces, bibliotecas y remuestreo antes de la síntesis.
  Registrar SHA-256 de las muestras f32le originales. Rechazar repeticiones
  exactas de la fuente o del WAV, sin reintentar ni elegir otra voz.
- Usar índices desde cero de voz `v`, par `k` y perfil `p`. Fijar la primera
  muestra de magnitud mayor que 0,002 en
  `32*1280 + (113 + 71*v + 277*k + 320*p) % 1280`. Marcar `end` justo
  después de la última que supera ese umbral. Conservar íntegra la fuente
  entre `source_start` y `source_end`, incluidos los silencios naturales.
- En float64 aplicar a la pieza completa la ganancia de `fresh_wake._gain`
  para RMS 0,040 y pico máximo 0,40. Multiplicar por el factor directo.
  Los ecos de la señal directa tienen retardos de 19, 61 y 137 ms y
  coeficientes de 0,30, −0,16 y 0,09. Redondear el fin de la fuente con
  sus ecos al siguiente múltiplo de 1280 y añadir 66 cuadros.
- El ruido `fresh_wake._noise` usa PCG64 con semilla
  `2026121605000 + 1000*v + 10*k + p` y filtro FIR (1, 0,73, 0,41, 0,20)
  normalizado por energía. Pedido y control comparten las condiciones y el
  ruido hasta donde coinciden sus longitudes. Rechazar picos de la mezcla
  de 0,94 o más. Multiplicar por 32768 y redondear al entero más próximo,
  con empates al par. Guardar WAV mono S16LE sin cuadros totalmente nulos.

## Congelación y transporte

`speaker_reserve.freeze(root, out, synth)` crea un directorio nuevo
`ks1-…` directamente bajo la raíz absoluta externa a Git. Usar
`ks1-bank-a` y `ks1-bank-b` para dos generaciones independientes. El
directorio tiene modo 0700 y cada archivo regular privado 0600. Se publican
primero los WAV y al final `manifest.jsonl`. Un intento interrumpido carece
de manifiesto válido y el directorio no se reutiliza. La función devuelve
el SHA-256 del manifiesto canónico. Verificar ambas copias con
`speaker_reserve.verify(root, out, pin)` y exigir el mismo sello antes de
comparar resultados. El sello externo es la referencia de integridad.
No se reconstruye la síntesis a partir del WAV mezclado.

El transporte es `nexa-synthetic-v1` con `split=blind` y `suite=ks1`.
El lector acepta exclusivamente 0 o 1 en el primer campo numérico de
`blind`. Se reserva `blind-1-{900 + 24*v + item:03d}-{p}`, fuera de los
índices 000–219 anteriores. Leer la voz en `voice` y `voice_index`.
Los metadatos de etiqueta y de mezcla son sólo para auditoría y puntuación.
El detector recibe únicamente la señal. El banco no autoriza acciones.
