# HF2 · Contraste de despertares con frases nuevas

## Prerregistro de generación

Propuesta sobre `dae5931f`, antes de producir las señales. Comparar el
suplemento de [HF1](HYBRID_WAKE.md) con P12 sin ajustar ningún parámetro ni
entrenar de nuevo. Sólo se usan textos escritos para este ensayo y voces
Piper públicas ya disponibles. No se abre ningún banco de audio ni reserva.
Las voces ya participaron en otros estudios y el conjunto no es ciego.
Ningún resultado concede permiso de actuación.

### Inventario

Cruzar 32 textos, cuatro voces y cuatro perfiles. El orden exterior es voz,
luego texto y luego perfil, los tres desde cero. Las claves van de
`hf2-0-00-0` a `hf2-3-31-3`. Se generan 512 WAV por fuera de Git.

| Índice | Voz | Escala de duración base |
| ---: | --- | ---: |
| 0 | es_ES-mls_9972-low | 1,05 |
| 1 | es_ES-mls_10246-low | 0,92 |
| 2 | es_ES-carlfm-x_low | 1,00 |
| 3 | es_ES-davefx-medium | 1,05 |

Los textos 00–11 son pedidos. Los textos 12–23 reemplazan únicamente la
primera palabra por el rival de la misma fila. Se incluyen vocativos
inventados por su dificultad fonética. El tono, la ambigüedad de algunos
nombres y el español peninsular de las voces limitan la interpretación.

| Índice | Intención | Pedido literal | Rival |
| ---: | --- | --- | --- |
| 00 | off | Nexa, apagá el velador de la cómoda. | Nexo |
| 01 | off | Nexa apagame las luces junto al sillón. | Néxar |
| 02 | off | Nexa, apagá la luz del parrillero. | Alexa |
| 03 | off | Nexa, ¿me apagás el foco del alero? | Nexaí |
| 04 | on | Nexa, prendé el aplique de la barra. | Nexas |
| 05 | on | Nexa prendeme la luz del rincón. | Nesa |
| 06 | on | Nexa, encendé las luces de la pérgola. | Nexia |
| 07 | on | Nexa, ¿me prendés el farol de la vereda? | Neca |
| 08 | time | Nexa, ¿qué hora va siendo? | Nexus |
| 09 | temperature | Nexa, ¿cuántos grados hay en el comedor? | Anexa |
| 10 | state | Nexa, ¿quedó prendida la lámpara del fondo? | Neza |
| 11 | state | Nexa, ¿cómo está la luz de la mesita? | Nixa |

Los demás controles se fijan en este orden. Las barras separan los tres
fragmentos de síntesis en las menciones. No se pronuncian.

| Índice | Texto |
| ---: | --- |
| 24 | Nexa, no me prendas el foco del alero, que el gurí duerme. |
| 25 | Nexa, no apagues el velador de la cómoda, ¿ta? |
| 26 | Nexa, dijimos que la luz de la pérgola queda como está. |
| 27 | Nexa, ese pedido de prender el farol ya lo cancelé. |
| 28 | En la etiqueta decía / Nexa / con letra chiquita. |
| 29 | El gurí escribió / Nexa / en la tapa del cuaderno. |
| 30 | Ayer ensayamos la frase / Nexa / apagá la luz del parrillero. |
| 31 | Recién leí el ejemplo / Nexa / prendeme la luz del rincón. |

### Síntesis y mezcla

Usar hablante cero, ambas escalas de ruido de Piper en cero y
`corpus.render` a 16 kHz. Multiplicar la duración base por el factor de la
tabla y redondear a seis decimales. Los valores RMS nominales son fracciones
de escala completa. Los tres últimos perfiles añaden al objetivo copias a
19, 61 y 137 ms con coeficientes 0,30, −0,16 y 0,09 respectivamente.

| Perfil | Factor | RMS objetivo | RMS ruido | Condición |
| --- | ---: | ---: | ---: | --- |
| brisk | 0,91 | 0,043 | 0,00065 | Frase rápida sin reflexión |
| quiet_room | 1,08 | 0,012 | 0,0022 | Voz baja con ruido y reflejos |
| pause_echo | 1,00 | 0,024 | 0,0013 | Pausa tras el primer nombre o rival |
| tv_mix | 0,96 | 0,026 | 0,0018 | Segunda voz con inicio anterior |

Para cada fila llamar primero al sintetizador del objetivo. Salvo menciones,
sintetizar la frase entera excepto en `pause_echo`, que usa el primer vocativo
sin coma y luego el resto por separado. Para cada mención sintetizar siempre
prefijo, nombre y resto por separado, en orden. Conservar todas las muestras
incluidos los silencios internos. Sólo en `pause_echo` insertar tras el nombre
o rival 200, 360, 520 o 680 ms de ceros según `(voz + par) % 4`.
El par vale el índice de texto menos 12 en 12–23 y el propio índice en los
demás. Calcular la ganancia sobre todos los fragmentos originales juntos
excluyendo sólo los ceros insertados, con pico directo limitado a 0,65.

En `tv_mix` llamar después a la voz siguiente en rotación, con su duración
base, para «Quedan diez minutos y la visita busca el empate antes de los
descuentos.». Alinear su inicio a 400 ms antes del objetivo. Exigir voz
superpuesta por encima de 0,002 en ambas fuentes limpias al menos una vez.
Conservar el fondo entero, a RMS 0,009 y pico máximo 0,20, sin reflexiones.

Situar la primera muestra de magnitud superior a 0,002 del objetivo limpio
a `32 × 1280 + fase`, con `fase = (113 + 71 × voz + 43 × par + 320 × perfil)
% 1280`. Tras la última fuente o reflexión añadir al menos 40 bloques y
redondear la longitud hacia arriba al múltiplo de 1280. Mezclar ruido normal
NumPy PCG64 con semilla `[20261216, 2, voz, par, perfil]` y filtro FIR
`[1, 0.73, 0.41, 0.20]` dividido por su norma euclídea. El inicio del ruido
es idéntico entre pedido y rival. Hacer toda la mezcla en float64, limitar
el pico final a 0,94 mediante una sola atenuación global si hiciera falta
y cuantizar una vez por redondeo al par a S16 little-endian.

### Interfaz e interpretación

`fresh_wake.grid()` recorre la grilla. `render(case, synth)` recibe un
sintetizador externo `synth(voice, text, length_scale)` que devuelve un
vector mono float32 o float64. Devuelve metadatos JSON y bytes PCM sin
cabecera, en ese orden. No accede a archivos. El lanzador sella voces,
configuraciones, fuentes, versiones, manifiesto y WAV antes de comparar.
Verificar orden y huellas idénticos en ambos brazos.

`onset` y `end` son los límites en muestras del objetivo limpio usando la
marca de 0,002, con inicio incluido y fin excluido. `named` indica sólo nombre
inicial. Los 192 pedidos `request` llevan la intención de la tabla. Los
192 rivales `phonetic`, 64 controles `named_nonorder` y 64 casos `mention`
llevan `intent=none`. Para rivales no hay intervalo de nombre. En el habla
inicial corrida sólo se conoce su inicio. En las menciones y los vocativos
«Nexa» aislados se conoce también `name_end` por la síntesis separada.

Informar por perfil, voz e ID cuándo el primer cierre coincide o precede al
inicio del habla, cae antes del nombre, durante su segmento o después. Un
cierre en una mención puede corresponder al sonido real del nombre. No se
cuenta como pedido recuperado ni como prueba de invocación. No confundir
la alineación del fragmento limpio con el instante de reconocimiento.
Reportar por separado aciertos adicionales, pérdidas y cruces nuevos en
controles. Cualquier regresión, cruce nuevo sin invocación o anticipación
nueva impide concluir mejora. Sin ganancia oportuna tampoco hay mejora.
No cambiar el corte ni abrir otras reservas en función de los resultados.
