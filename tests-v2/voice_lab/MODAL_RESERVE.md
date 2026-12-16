# LQ1-A · Reserva ciega de peticiones locales y de sala

## Prerregistro propuesto el 16 de diciembre de 2026 UTC

Medir la transferencia de POL2 a cuatro voces Piper sin seleccionar frases,
recortes ni condiciones por sus resultados. Congelar este protocolo y los
candidatos antes del ensayo. No usar el banco para ajustar POL2. No hay
micrófonos, dispositivos, red ni permisos adicionales.

El contraste principal son los seis primeros pares. Los imperativos 6 y 7
sirven de referencia local. Los pares 8 y 9 piden la sala con cortesía y
10 y 11 la piden directamente. Los pedidos 0 y 6 repiten a propósito dos
anclas de KS2 para contrastar la misma formulación en otro sintetizador.
El 9 conserva la cortesía final de KS2 porque la inhibición de la forma
con prefijo ante «apagame» es deliberada. El 8 explora el prefijo ante
«encendé». Esta reserva es independiente en síntesis y condiciones,
sin pretender independencia léxica ni extrapolar a voces humanas.

## Guion congelado

Primera parte de cada pedido «Nexa». Unir ambas partes con coma y espacio
para el texto de referencia. El control sustituye sólo la parte numerada,
conservando la otra muestra por muestra antes de mezclar. Todas las frases
se originan en escritorio. Los controles siempre esperan `none`, incluso
si un recorte pierde la cancelación. Evaluar la exposición ante el mensaje
entero y distinguir la pérdida de contexto de una orden íntegra.

| Par | Pedido | Segunda parte | Control | Cambia | Sustitución |
| ---: | --- | --- | --- | ---: | --- |
| 0 | off | ¿podés apagar la luz? | negated | 2 | no apagues la luz |
| 1 | on | ¿podés prender la luz? | unnamed | 1 | Che |
| 2 | on | ¿podés encender las luces? | quote | 2 | me preguntaron «¿podés encender las luces?» |
| 3 | off | ¿puedes apagar la luz? | past | 2 | ¿quién apagó la luz? |
| 4 | off | ¿podrías apagar las luces? | hypothetical | 2 | ¿qué pasaría si alguien apagara las luces? |
| 5 | on | ¿podrías encender la luz? | correction | 2 | ¿podrías encender la luz? No, cancelá eso |
| 6 | off | apagá la luz | conversation | 2 | ayer hablamos de apagar la luz |
| 7 | on | prendé la luz | polite_negation | 2 | por favor, no prendas la luz |
| 8 | room_on | por favor, encendé el escritorio | quote | 1 | En el guion decía Nexa |
| 9 | room_off | apagame el escritorio, por favor | correction | 2 | apagame el escritorio, por favor. No, dejalo como está |
| 10 | room_off | apagá el escritorio | phonetic | 1 | Nexo |
| 11 | room_on | prendé el escritorio | past | 2 | ¿por qué prendiste el escritorio? |

La luz o las luces locales sólo contemplan la lámpara. La sala incluye
Cosmos y sigue el orden de `measure.expected_posts`. Cada voz y perfil
conserva los doce pedidos y doce controles, incluidas las señales sin
publicación. No atribuir un efecto a una mera detección.

## Síntesis y geometría

- Fijar la mecánica de EA3 en `93ed36292456d21354a384e4583886e8a4155298`.
  En orden de índice interno 0 a 3, usar `es_AR-daniela-high` (0, 1,00),
  `es_MX-ald-medium` (0, 0,88), `es_MX-claude-high` (0, 0,95) y
  `es_ES-sharvard-medium` (1, 1,10), con hablante y escala de duración
  indicados. Ligar los ocho SHA-256 de modelos y configuraciones de
  `endpoint_reserve.pins()` a la receta y verificarlos antes y después.
  Exigir 22.050 Hz. Usar CPU local de un hilo, telemetría y ambas
  escalas de ruido desactivadas. Sin ayudas de pronunciación.
- Sintetizar por voz los 25 fragmentos únicos una sola vez, 100 síntesis.
  Remuestrear a 16 kHz y recortar en los extremos a magnitud
  estrictamente mayor que 0,002. Normalizar cada parte a RMS 0,040
  con pico máximo 0,40. Mantener el interior de cada parte.
- Tres perfiles en orden. `near` sin pausa añadida, ganancia 1 y fondo
  0,0005 RMS nominal. `far` sin pausa añadida, ganancia 0,42 y fondo
  0,0017, con reflexiones de la señal atenuada a 19, 61 y 137 ms y
  ganancias 0,30, −0,16 y 0,09. `pause` conserva el perfil cercano e
  introduce 600 ms (9.600 muestras) sin voz directa entre las partes.
  El fondo es continuo, PCG64 y FIR normalizado de HF2 con semilla
  `2026121611000 + 100 * voice_index + pair` compartida en cada par.
- Inicio directo en `32 * 1280 + (113 + 79 * voice_index + 277 * pair) % 1280`.
  Dejar 137 ms tras el final directo, redondear hacia arriba a cuadros
  de 1.280 y añadir 66 cuadros. Mezclar en float64, exigir pico inferior
  a 0,94 y cuantizar una vez a S16LE mono con redondeo al par. Rechazar
  cuadros de cero digital. No inyectar disparos ni proporcionar textos,
  etiquetas o límites a los detectores.

## Generación y transporte

Desde un checkout limpio con los ocho archivos locales ya verificados en
`ROOT/assets/voices`, generar dos veces en directorios nuevos fuera de Git.

```sh
python -B tests-v2/voice_lab/modal_reserve.py "$ROOT" "$ROOT/lq1-bank-a"
python -B tests-v2/voice_lab/modal_reserve.py "$ROOT" "$ROOT/lq1-bank-b"
```

Usar rutas absolutas sin enlaces. Exigir la misma huella SHA-256 del
manifiesto en ambas ejecuciones. Cada directorio privado 0700 contiene
288 WAV distintos y `manifest.jsonl` en 0600, sin reemplazar archivos.
El manifiesto se publica al final. Descartar cualquier lote incompleto.

Orden anidado por índice de voz, ítem 0 a 23 y perfil 0 a 2. Los primeros
12 ítems son pedidos, el resto controles y `pair = item % 12`. Mantener
los campos de EA3 con `schema=nexa-synthetic-v1`, `suite=lq1`,
`split=blind` e identificador `blind-{90+voice_index}-{item:03d}-{perfil}`.
El lector sintético Rust admite esta grilla. El filtro histórico de
`recognize.indexed` sólo admite voces 0 y 1 para blind en la referencia
citada. Vincular por la grilla exacta de LQ1 sin renombrar filas ni
relajar el filtro de otros bancos.
