# SI1 · Islas acústicas en ondas sintéticas individuales

## Alcance del cargador

`solo_island_inputs.load(root: Path, split: str)` abre un único banco histórico.
Admite `tune` (348 ondas), `guard` (576) y `holdout` (280). Los tres ya se
habían analizado. La raíz debe ser absoluta, canónica y externa a Git.
La función devuelve `(cases, runs, decisions)` en memoria.

- `cases[id]` es la fila original del manifiesto, validada contra el corpus.
- `runs["cur"]` y `runs["h90"]` contienen `.events[id]` y `.reads[id, índice]`
  con las dos lecturas Turbo por publicación histórica. Un índice empieza en
  cero dentro de cada onda y modo. Los recortes pueden diferir entre modos.
- `decisions[id]` conserva, en orden, cada `Decision` de
  [la segmentación existente](SPEECH_ISLANDS.md), incluso si falta el cruce
  del detector o se lo veta. Una onda sin decisiones devuelve `[]`. Cada
  llamada a `speech_islands.segment` empieza con un flujo nuevo. El inicio y
  fin de un corte son límites en cuadros de 1280 muestras, con fin excluido.
  Las coordenadas de los recortes históricos están en muestras.

## Procedencia e integridad

Para el banco `S` y cada modo `M` se leen únicamente las siguientes rutas
relativas a la raíz.

| Fuentes | Ancla de SHA-256 |
| --- | --- |
| `S/manifest.jsonl` y los WAV enumerados | `rebind_reads.BANKS[S]` y el manifiesto |
| `rc33repair1/M-S/input.pins` | `light_losses_inputs.INPUT[M-S]` |
| `rc26rb1/M-S/{reads.jsonl,rebind.json}` y `rc25pre2-M-S/capture.jsonl` | Índice anterior, en orden lecturas, captura y revinculación |
| `rc24b-cache-S/inference.json` | `guard_pressure.CACHES[S]` |
| `rc24b-cache-S/{native.jsonl,native.jsonl.cache.json}` | `solo_island_inputs.NATIVE[S]` |

Los nombres absolutos en los dos índices solo sirven para verificar los
sufijos y una raíz común. El cargador construye las rutas desde la raíz
indicada. Comprueba archivos regulares sin enlaces, huellas e identidad
antes y después de la carga. Comprueba también el orden de ondas y lecturas,
el contenido de la carpeta del banco y los contratos de [LL1](LIGHT_LOSSES.md)
para lecturas y revinculaciones. Quedan fuera los recibos e informes de Brain.

La caché nativa es anterior a las dos capturas. Se valida su escritura, su
clave de modelos, su huella interna y los bits de tiempo de su propia traza.
La ausencia histórica de `command_tail` se representa como desconocida solo
en una copia temporal para el validador de estructura. Se toleran diferencias
de huella de caché y tiempo entre ejecuciones. La correspondencia se prueba
con el SHA-256 del WAV, del PCM mono float32 little-endian completo y de cada
cuadro, más la posición inequívoca de cada recorte en la onda.

Por cuadro deben coincidir la cabeza primaria, el banco ordinario en `cur`
y la combinación del banco y P12 en `h90` y en la escritura nativa. El VAD
proviene de los bits de la caché verificada y el RMS se calcula del PCM.
El segmentador aplica la regla ya registrada, sin etiquetas, límites del
manifiesto, texto ni decisiones de Brain. Las lecturas históricas se refieren
solo a sus recortes originales. Un nuevo corte requiere una medición de ASR
propia. Esta etapa carece de efectos externos y de facultades de admisión.

## Pruebas locales

Desde `tests-v2/voice_lab`, con señales ficticias y sin modelos, se ejecuta

```sh
python -B -m pytest -p no:cacheprovider -q test_solo_island_inputs.py test_speech_islands.py
```

Una entrada inválida produce `experiment.Invalid` con un código fijo.
El cargador no escribe resultados ni imprime rutas, etiquetas o lecturas.
