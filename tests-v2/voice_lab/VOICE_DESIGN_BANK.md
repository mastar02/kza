# VD54-D · Banco sintético pareado

La unidad de la [matriz](VOICE_DESIGN_MATRIX.md) es una combinación de
guion y descripción vocal ficticia. Las 120 combinaciones se sintetizan
en dos recorridos con la misma semilla. Cada intento válido alimenta las
dos [mezclas](VOICE_DESIGN_MIX.md). Las 480 posiciones son dependientes.
El recorrido inverso mide estabilidad. Se conservan las dos salidas y
todos los fallos sin elegir por transcripción.

## Crear una vez y verificar

Usar la raíz absoluta y canónica `L` del laboratorio fuera de Git, privada
del usuario (directorios 0700, archivos 0600). `F` y `R` son los SHA-256
externos de los índices de VD54-B, registrados al cerrar por separado
`vd54-native-forward` y `vd54-native-reverse`. No obtenerlos del material
que se quiere validar. Usar el mismo entorno Python y NumPy en cada paso.

```sh
set -eu
umask 077
B=$(python -B tests-v2/voice_lab/voice_design_bank.py "$L" --forward "$F" --reverse "$R")
printf '%s\n' "$B"
python -B tests-v2/voice_lab/voice_design_bank.py "$L" --forward "$F" --reverse "$R" --verify "$B"
```

Guardar `B` aparte antes de consumir el banco. La CLI escribe sólo el
SHA-256 de `vd54-bank/index.json` en caso de éxito. El primer comando crea
el directorio completo sin reemplazar uno existente. Verificar y cargar
son operaciones de sólo lectura. Ambas vuelven a comprobar los dos
registros nativos completos antes de mezclar, reconstruyen el índice y
cada WAV y exigen igualdad de bytes. Se comprueban inventario, permisos,
identidad y marcas de cambio antes y después de leer. Un fallo de
integridad invalida el banco completo. No usar una carpeta sin pin externo.

## Contrato de lectura

`build(root, forward, reverse, verify=None)` recibe un `Path` y devuelve el
pin. Pasar el pin en `verify` exige un banco existente. El índice vincula
ambos pines, las recetas nativas, la matriz, las fuentes del banco y de la
mezcla, Python y NumPy. Cada fila registra sólo el identificador sintético,
el recorrido y las marcas. El WAV mono PCM16LE a 16 kHz sigue la forma
`{order}-{id}-{profile}.wav`. Se conservan los códigos exactos de VD54-C.

`load(root, forward, reverse, pin)` devuelve 480 tuplas
`(case, order, profile, samples, marks)`, primero `forward` y luego
`reverse`. En ambos, los casos siguen el orden canónico de la matriz y
cada caso aporta `near` y luego `far`. Sólo `status=ok` tiene WAV y
`samples` float32 S16/32768. El resto conserva `samples=None`.
Las marcas de cada posición incluyen `native_status`, `stop`, `raw_samples`
y `raw_sha256`. Un éxito agrega las marcas de VD54-C, `wav` y `sha256`
del archivo entero. Los intervalos en muestras son semiabiertos. Reservar
las referencias para puntuar, fuera de las entradas del detector o lector.

## Recuentos y límites

- `counts.status` reparte las 480 posiciones entre `ok`, los fallos nativos
  `silent` y `truncated` y los fallos de mezcla `vd54_no_activity`,
  `vd54_no_baseband` y `vd54_saturation`. Otros errores abortan el proceso.
  `tail_shortened` cuenta salidas con cola reducida. En un fallo la marca
  vale `null`.
- `native_diverged` cuenta casos entre 120 con cambio de huella nativa,
  estado nativo o fin de generación. Los tiempos quedan ligados al pin
  de cada recorrido y se excluyen de esa comparación.
- En `counts.pairs`, `both`, `one` y `neither` reparten los 240 pares de
  caso y perfil según tengan dos, una o ninguna salida. `status_changed`
  cuenta cambios de estado final. `pcm_diverged` cuenta cambios de
  `pcm_sha256` sólo entre `both`. Cada posición lleva las tres marcas de
  diferencia. Sin dos ondas comparables, `pcm_diverged` vale `null`.

Como en el [diseño previo](VOICE_DESIGN.md), este material sintético no
acredita un acento, la identidad de una persona ni resultados en la casa.
No se abre el generador ni se ejecutan lectores, acciones o servicios.
