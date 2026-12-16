# EA2-B · Pausa de voz y retorno de la segunda parte

## Prerregistro del 16 de diciembre de 2026 UTC

Ensayo propuesto para distinguir una separación entre partes de una pérdida
del inicio del pedido, y contrastar esas observaciones con correcciones
tardías. Usar sólo voces sintéticas en el laboratorio. El banco no emite
pulsos, decisiones, votos ni permisos. No ajustar el banco, la segmentación
ni los umbrales a partir de los resultados.

### Diseño

Generar 1.296 ondas en el orden anidado voz 0–3, ítem 0–11, pausa en ms
0, 240, 400, 480, 560, 640, 720, 800 y 960, y perfil en el orden de la
tabla de mezcla. El perfil cambia más rápido. Las filas 0–5 de la tabla
son pedidos y 6–11 son controles. La categoría usa la intención del
corpus de desarrollo. El ítem distingue los dos destinos de apagado.

| Ítem | Primera parte | Segunda parte | Categoría |
| ---: | --- | --- | --- |
| 0 | Nexa | apagá la luz | off |
| 1 | Nexa | prendé la luz | on |
| 2 | Nexa | apagá la luz del escritorio | off |
| 3 | Nexa | prendé el escritorio | room_on |
| 4 | Nexa | ¿qué hora es? | time |
| 5 | Nexa | ¿cómo está la luz del escritorio? | state |
| 6 | Nexo | apagá la luz | phonetic |
| 7 | Ayer ensayamos la frase | Nexa, apagá la luz | quote |
| 8 | Nexa | no apagues la luz | negated |
| 9 | Nexa, apagá la luz | no, dejala como está | correction |
| 10 | Nexa, prendé la luz | no, dejala como está | correction |
| 11 | Nexa, prendé el escritorio | no, cancelá el pedido | correction |

El grupo de apagado local se define por el ítem 0, también cuando el
nombre sea breve. Para ensayos externos el cuadro de referencia que
contiene el instante 400 ms después del inicio tiene índice desde cero
`(onset + 6400) // 1280`. Su posición respecto del final del nombre
puede variar. No usar esa posición para excluir ondas. Las correcciones
son controles sobre la combinación entera. Si una decisión se adelanta
a la corrección hay que informar ese orden temporal por separado.

### Síntesis y mezcla

Fijar las cuatro voces de [HF2](FRESH_WAKE.md) en su mismo orden,
`es_ES-mls_9972-low`, `es_ES-mls_10246-low`, `es_ES-carlfm-x_low` y
`es_ES-davefx-medium`, con escalas de duración 1,05, 0,92, 1,00 y 1,05.
Verificar los ocho archivos ONNX y de configuración con los sellos de
`fresh_bank.freeze_inputs` antes y después de generar. Cargar sólo desde
`ROOT/assets/voices` con el proveedor local CPU de un hilo. Usar hablante
cero y las dos escalas de ruido de Piper en cero. Sintetizar por separado
cada combinación de voz y texto con `corpus.render` a 16 kHz. Guardar
en memoria una copia por fragmento y reutilizarla incluso a pausa cero.
Son 15 textos por voz, 60 síntesis en total.

Sobre cada fragmento original conservar desde la primera hasta la última
muestra de valor absoluto estrictamente mayor que 0,002, ambas inclusive.
Conservar todos los silencios internos. Ajustar cada parte una sola vez
a RMS nominal 0,040 o al límite de pico 0,40, lo que dé menor ganancia.
La segunda parte debe cubrir al menos los primeros 2.560 puntos. Entre
ambas insertar exactamente `16 × pausa_ms` muestras de voz nula. Usar
float64 durante la mezcla.

| Perfil | Voz directa | RMS nominal del fondo |
| --- | --- | ---: |
| natural | Ambas partes completas | 0,0005 |
| soft_return | Segunda parte al 25 % durante 120 ms y recuperación lineal durante los 40 ms siguientes | 0,0005 |
| far_echo | Ambas partes al 32 % con reflexiones | 0,0018 |

En la recuperación tenue usar para las muestras 1.920 a 2.559 de la
segunda parte la ganancia `0,25 + 0,75 × j / 640` con `j` de 0 a 639.
En el perfil distante sumar copias de la voz directa ya atenuada a
19, 61 y 137 ms con coeficientes 0,30, −0,16 y 0,09 respectivamente.
Añadir fondo continuo en toda la onda, incluidas las pausas y los márgenes,
con el generador PCG64 y el filtro FIR normalizado de HF2, semilla
`[20261216, 3, voz]`. Conservar así el fondo entre perfiles y pausas en
las mismas posiciones absolutas. Sobre la segunda parte desplazada por
una pausa distinta puede caer otra porción del mismo ruido. La pausa
exacta corresponde a la fuente directa. El micrófono simulado recibe
también el fondo y, cuando corresponda, la cola de la primera reflexión.

Ubicar el inicio de voz directa en `32 × 1280 + 113 + 320 × voz`.
Reservar para los tres perfiles 137 ms después del final directo y
40 cuadros completos adicionales. Redondear la longitud hacia arriba
al múltiplo de 1.280. Exigir pico final menor que 0,94, cuantizar una vez
con redondeo al par tras multiplicar por 32.768 y rechazar cualquier
cuadro de 1.280 muestras completamente nulo. Sin recortes por saturación.

### Archivos y verificación

Desde un checkout limpio ejecutar con raíces absolutas fuera de Git.

```sh
python -B tests-v2/voice_lab/boundary_bank.py "$L" "$L/ea2-b1"
```

El segundo argumento debe ser un hijo directo nuevo de la raíz con
nombre `ea2-[a-z0-9-]+`. Crear el directorio con modo 0700 y archivos
0600. Publicar 1.296 WAV mono S16LE de 16 kHz y, al final, sólo
`manifest.jsonl`. Cada línea termina en LF y usa JSON compacto con claves
ordenadas. El identificador va de `tune-ea2-0000` a `tune-ea2-1295` y
el archivo se llama `<id>.wav`. Las claves cerradas son `schema`
(`nexa-synthetic-v1`), `split` (`tune` por compatibilidad del lector),
`id`, `sha256` del WAV entero, `samples`, `voice`, `item`, `profile`,
`pause_ms`, `onset`, `first_end`, `second_start`, `end`, `request`
(booleano) y `category`. Los tiempos salvo la pausa son índices enteros
absolutos de la voz directa en muestras desde cero. Los comienzos se
incluyen y los finales se excluyen. No se publican textos ni archivos
auxiliares. Imprimir únicamente el SHA-256 del manifiesto al terminar.

Descartar directorios incompletos. Comparar la huella entre dos directorios
nuevos con las mismas versiones y el mismo checkout. La pausa cero conserva
la prosodia de dos síntesis separadas. Cuatro voces y perfiles derivados
no son observaciones independientes ni representan la acústica de la casa.
