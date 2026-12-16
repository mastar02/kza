# SC1-I · Los mismos recortes de voz para otro reconocedor

## Contrato del experimento

`spanish_inputs.load(root, split)` recibe un `pathlib.Path` absoluto,
canónico y externo a Git con los archivos sellados de [SI1](SOLO_ISLAND.md).
Acepta exclusivamente `tune`, `guard` y `holdout`. Devuelve en memoria
`(cases, cuts, pins)` o interrumpe el lote completo con `experiment.Invalid`.

- `cases` es el manifiesto original que devuelve `solo_island_inputs.load`.
- `cuts` recorre exactamente las mismas claves y el mismo orden. Cada valor
  es una tupla de todos los recortes de voz de esa onda, incluso una tupla
  vacía. El ordinal dentro de cada tupla identifica el recorte. Se conservan
  los intervalos sucesivos por separado, incluidos los de nombre ausente,
  tardío, prefijo corto o cruce anterior al inicio de voz.
- Cada `Cut` es inmutable y tiene `start`, `end` y `pcm`. Las posiciones son
  muestras de la onda original a 16 kHz, desde cero, con el final excluido.
  El PCM son `2 * (end - start)` bytes mono S16LE. El lector evita remuestreo,
  conversión a flotante, relleno, normalización y unión de intervalos.
- `pins` contiene sólo los tres campos de huellas descritos a continuación.

## Procedencia y repetición

SI1 verifica el manifiesto, cada WAV, la caché de inferencia y las
capturas históricas. Las lecturas históricas de las ramas habitual y H90
intervienen en la comprobación de procedencia de SI1. La selección de
intervalos depende del segmentador acústico de SI1. SC1-I prescinde del
texto y de los resultados de reconocimiento de esos intervalos. No abre
archivos generados por la transcripción de SI1 ni ejecuta Turbo.

1. `files` vincula cada nombre relativo POSIX del inventario de entrada de
   SI1 con el SHA-256 de su contenido. Son los WAV y doce archivos de
   procedencia por banco. Las rutas históricas de los listados se comparan
   como datos. Sólo se abren los nombres fijados bajo la raíz indicada.
2. `segments_sha256` sella la regeneración exacta de `segments.jsonl`
   mediante `solo_island.segments` y `solo_island.encoded`. Se verifican
   la grilla, los cierres, las posiciones y la huella fija de cada banco
   publicada en el informe SI1 de SHA-256
   `c5e5b0ab8c9a1103816624acf9603a0eaeac7f3f8990559c7369a9ce56b6457a`.
3. `sequence_sha256` sella una segunda secuencia JSONL. Una línea por
   onda contiene `id` y `clips`. La lista ordenada conserva los vacíos.
   Cada elemento contiene `start`, `end` y `pcm_s16le_sha256`, calculado
   sobre los bytes exactos del recorte. Se usan claves ordenadas, JSON
   compacto con separadores coma y dos puntos, UTF-8 y LF tras cada línea.
   Todas las huellas se expresan en hexadecimal minúsculo.

La repetición debe comparar el diccionario completo y mantener los mismos
ordinales. Los archivos de entrada deben permanecer inmóviles durante el
ensayo. Se comprueban enlaces, huellas e identidades de archivos antes y
después del recorrido. Para la extracción se abre cada WAV relativo al
descriptor del banco sin seguir enlaces finales, se verifica el archivo
abierto antes y después de leer y se comprueba la huella de los mismos
bytes que se recortan. Sólo se acepta la cabecera RIFF PCM canónica de
44 bytes de estos bancos. Se rechaza un cambio de inodo durante la carga
incluso si conserva los bytes. Las verificaciones por ruta heredadas de
SI1 presuponen un laboratorio local controlado, sin escritores concurrentes.

Este módulo no hace inferencia, selección por resultado, publicación
de audio, cambios de permisos ni decisiones domésticas. Las huellas y
límites se restringen a este banco sintético.

## Comprobación local con datos inventados

Desde `tests-v2/voice_lab` en el entorno de pruebas de Nexa.

```sh
python -B -m pytest -q -p no:cacheprovider test_spanish_inputs.py test_solo_island_inputs.py test_solo_island_score.py
```
