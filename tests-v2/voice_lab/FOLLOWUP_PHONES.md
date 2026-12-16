# OF8-P · Fonemas y controles sintéticos de OF6

Protocolo de laboratorio propuesto el 16 de diciembre de 2026, basado
en `4e3c759e`. OF6 ya se observó. Se investiga si el vocativo contiguo
al verbo altera la secuencia que Piper envía al sintetizador. Ningún
resultado acredita cómo lo percibe una persona. VQ2 midió duraciones y
entradas de las partes de EA2 en otras voces. Se reutilizan su observador
de ONNX y el render de `corpus.py`. Este estudio exige reconstruir los WAV
de OF6, localiza cambios fonéticos y prepara controles pareados. No
reconoce órdenes, puntúa ASR, accede a datos reales ni habilita acciones.

## Fuentes y controles

- Verificar la grilla completa de 348 WAV de ajuste y su manifiesto
  `c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da`.
  Leer sólo los tres pares de pesos y configuración de `tune` fijados
  en `name_controls.voice_hashes()`. No abrir reservas.
- Seleccionar `followup_audio.KEYS` en ese orden, voces 0, 1 y 2,
  perfil 0 cercano y frases 0, 1, 18 y 56. Usar Piper con las mismas
  opciones que `corpus.generate`, hablante 0, escalas de duración 1,
  0,88 y 1,1 respectivamente y ambos ruidos a cero. Rechazar el ensayo si
  un solo original difiere en metadatos, mezcla o bytes de WAV.
- Para cada fuente con vocativo, generar cuatro posiciones en orden fijo.
  `original` conserva la frase completa. `body` quita literalmente
  «Nexa, ». `split240` concatena el render íntegro de «Nexa», 3.840 ceros
  a 16 kHz y el render del cuerpo, con los márgenes de cada parte.
  `period` sustituye únicamente la coma por un punto y vuelve a sintetizar.
  El contraste de puntuación exige medir si se conservan los fonemas.
  Preservar la negación. En la fuente sin nombre repetir la onda y el texto
  intactos en las cuatro posiciones con `applicable=false`. Conservar
  también las posiciones idénticas en el inventario de 48.
- Reusar la ganancia efectiva y la semilla de cada original. Normalizar
  el ruido con la desviación estándar calculada sobre la duración original
  y prolongar la misma secuencia cuando haga falta. Esto evita que cambie
  el fondo común por variar la longitud. Conservar el inicio y el mínimo
  de 66 cuadros posteriores de 80 ms, sin truncar las partes. Registrar
  saturación incluso en controles. Nunca ajustar niveles o pausas tras
  observar resultados.

## Mediciones y límites

Registrar las secuencias por bloque, los identificadores declarados y
efectivos, escalas, símbolos sin mapa o sin identificadores, marcas de
acento y pausa, duración y márgenes. Comparar por voz el apagado con el
encendido y la negación, el nombre y cuerpo aislados, la versión con
punto y el apagado ya sin nombre. Separar los signos de puntuación y
acento del contraste segmental. Anotar la unión de las dos vocales sólo
si los segmentos externos de las dos partes se conservan exactamente.
Si los cambios exceden esa frontera, abstenerse de localizar la diferencia.
Una frontera no prueba silencio acústico y una secuencia de identificadores
no certifica la pronunciación. No elegir una variante por su resultado.

## Reproducción

En un checkout limpio de Linux, con `$L` fuera de Git y los paquetes de
síntesis de ajuste, ejecutar en CPU.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=tests-v2/voice_lab/followup_phones.py
out="$L/of8-phones-rc43of8p1"
python -B "$p" "$L" "$out"
python -B "$p" "$L" "$out" --verify "$seal"
```

`seal` es el SHA-256 de `report.json` impreso por la primera ejecución.
La segunda exige reproducir el informe y cada WAV mediante síntesis.
`load_verified(root, out, seal)` verifica el sello, la procedencia, el
inventario y todos los WAV sin importar Piper ni regenerarlos. Devuelve
la lista de filas y el informe con `source.git` y `manifest`, el SHA-256
de `bank/manifest.jsonl`. Cada fila canónica contiene exactamente `id`,
`source`, `condition`, `item`, `voice` entero, `text`, `applicable`,
`samples`, `onset`, `end` y `sha256` del WAV. El ID concatena la
clave de OF6, un guion y la condición. El archivo es `bank/<id>.wav`,
mono a 16 kHz S16. El intervalo [onset, end) incluye los márgenes de
render. En `split240` el texto de referencia es el de la fuente.
