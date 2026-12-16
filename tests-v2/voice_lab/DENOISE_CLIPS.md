# DN1 · Atenuación espectral conservadora en los mismos recortes

## Protocolo previo al ensayo

La pregunta es si una única reducción de ruido preserva mejor el nombre
inicial y el verbo «apagá». El ensayo sólo mide reconocimiento local en
recortes sintéticos. Los bancos se usaron antes. La reserva ciega queda
intacta. Ninguna lectura pasa a Brain, a una cuenta de servicio o a la casa.

### Inventario y comparación

Congelar los 977 recortes de [PHASE_REPEAT](PHASE_REPEAT.md#inventario-cerrado)
con los cuatro SHA-256 de `phase_repeat_inputs.PINS` vigentes en
`78376047b5b6e1f0c0d042030e10df9d21000851`. En orden, son 112 de
`tune`, 185 de `guard`, 152 de `holdout` y 528 de `controls`. Validar
cada manifiesto, grilla, recorte, primera lectura, fuente y modelo antes
de inferir y al cierre. Rechazar faltantes, repeticiones, cambios de
orden, mezclas de bancos, números no finitos y claves JSON repetidas.

Usar como referencia principal la primera lectura neutra fijada en el
archivo H90 o `plain`. Medir también una lectura neutra nueva de los
mismos bytes para controlar la deriva. Ejecutar una vez por recorte
`neutral` y `dn1`. En los índices pares de cada conjunto comienza
`neutral`, en los impares comienza `dn1`. Un proceso, una carga local
de Turbo FP16 en GPU 0, dos hilos CPU, español, haz 5, opciones `plain`
de PHASE_REPEAT y los mismos dos calentamientos de ceros. Registrar los
dos órdenes y la discrepancia entre archivo y neutro actual. No cambiar
el filtro según el resultado de un banco.

### Único tratamiento

- Entrada mono 16 kHz F32LE que proviene exactamente de S16 dividido
  por 32768. Rechazar ceros negativos y muestras ajenas a la grilla.
  Calcular en unidades S16 con NumPy en precisión doble.
- Ventana de 512 muestras con salto de 256. Extender por simetría
  incluyendo el borde, 256 muestras a la izquierda y
  `256 + (-N mod 256)` a la derecha. Aplicar
  `sin(pi * (j + 0,5) / 512)` tanto en análisis como en síntesis.
- FFT real por cuadro. Para cada frecuencia estimar el piso de potencia
  con el elemento de índice `(m - 1) // 5` de las potencias ordenadas
  de los `m` cuadros con al menos una muestra distinta de cero. Usar
  piso cero si hay menos de cinco. Excluir silencios digitales evita
  confundir relleno con el piso del entorno.
- Para potencia P y piso Q, ganancia
  `sqrt(max(0,25, 1 - 0,75 * Q / max(P, 1e-20)))`.
  Suavizar una vez entre frecuencias adyacentes con pesos
  `[1, 2, 1] / 4` y replicar los extremos. Conservar la fase.
  La ganancia espectral queda entre 0,5 y 1. El piso usa el recorte
  completo, así que el coste medido corresponde a trabajo diferido.
- Invertir la FFT, aplicar la ventana, sumar solapes y dividir por
  la suma de ventanas al cuadrado. Quitar sólo la extensión interna.
  Redondear una vez al par y saturar a S16, contabilizando desbordes
  previos y extremos finales. Devolver exactamente N muestras F32LE
  en las mismas posiciones. Omitir normalización, estiramiento,
  relleno de contexto, VAD y selección de fragmentos.
- Validar con ganancia unidad, silencio, impulsos en ambos extremos,
  ambas polaridades, ruido determinista y longitudes fuera de grilla.
  La unidad debe reproducir bit a bit la entrada. Es una calibración
  de CPU, ajena a la comparación de motores.

### Medidas y criterio

Publicar cada conjunto por separado. Comparar DN1 con ambas referencias
y el neutro nuevo con el archivo. Usar `measure.words`, distancia de
edición y las observaciones y vetos de `time_origin_score`. Contar por
separado ganancias, pérdidas y saldo. Incluir denominadores y los
cambios por recorte para poder distinguir los dos sentidos de un saldo.

- Resultado primario en los pedidos cuya única forma verbal del léxico de
  encendido y apagado es `apaga`. Exigir `nexa` como primera palabra y la
  secuencia verbal exacta. Registrar aciertos sobre recibidos y sobre todos
  los pedidos de ese grupo. Desglosar también apagados, encendidos y todos
  los pedidos. Sólo cuenta el primer recorte entregado de cada pedido.
- Medir WER en pedidos recibidos y con omisiones completas, texto exacto
  normalizado, nombre, verbo, primera palabra tras el nombre, dirección y
  negaciones. Separar cortes y recortes adicionales, negativos con y sin
  nombre, controles positivos, rivales, prefijos dañados y contexto.
  No asignar texto completo a un prefijo dañado. Informar WER de controles
  sólo sobre referencias íntegras.
- Conservar todos los vetos de TIME_ORIGIN por fila, incluidos direcciones
  opuestas, pérdida de negaciones o correcciones, falsos nombres y órdenes
  añadidas en controles. Añadir veto por nuevo encendido o apagado dirigido
  opuesto en controles, por ganar una negación en un pedido antes correcto
  en ese aspecto y por toda saturación necesaria en DN1.
- Justificar otra medición sólo si DN1 aumenta estrictamente los aciertos
  primarios frente a **ambas** referencias en tune y holdout, sin empeorar
  WER de pedidos en ningún banco ni incurrir en vetos en ninguna fila
  frente a ninguna referencia. Informar los aciertos primarios ganados en
  común y perdidos frente a cualquiera. Un conjunto vacío o sin mejora
  demostrable en el criterio primario no habilita otra medición.
- Registrar huellas de entradas y salidas, coste de preparación,
  decodificación, total y CPU p50, p95 y p99, máximos de memoria observados,
  carga y calentamiento. Verificar en CPU a partir del SHA-256 externo de
  `run.json`, reconstruyendo los dos PCM, unión, métricas y resúmenes.
  La verificación conserva las inferencias y tiempos registrados. No
  acredita su origen por sí sola ni vuelve a ejecutar la GPU.

Las tasas son descriptivas. Las voces sintéticas se repiten y los pedidos
omitidos por captura no se pueden recuperar en esta etapa. El resultado
no autoriza despliegues, permisos ni conclusiones sobre acciones reales.

## Reproducir en Linux

El protocolo se fijó en `08961f50b3f86319ddab1f522075f038a727ebdb`.
Ejecutar con la cuenta de desarrollo en el checkout limpio de la candidata
y el entorno local de PHASE_REPEAT. Usar el mismo commit y entorno para
verificar. Se comparan las versiones de Python, NumPy, SoundFile, psutil,
Faster Whisper y CTranslate2, la arquitectura, los pesos de Turbo y las
huellas de las fuentes. El paquete de salida debe ser nuevo, independiente
de los insumos y externo a Git.

En Bash, con `L` apuntando al directorio local de bancos y modelos
sintéticos, preparar los parámetros del único proceso de medición.

```bash
umask 077
OUT="$L/dn1"
TUNE_SHA=01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c
GUARD_SHA=6b5e44be361a52c330707f33fcb55324a970bd8f8eec889715f8d4626a537bf7
HOLDOUT_SHA=f513f5973a49a53df23c7b532a327d426ce553ed8db82ef7074dd68b43a519dc
PLAIN_SHA=86322556d02f3aa3192a16180c94d884c42e3c66dd51be52ad6f528c837c3a62
DN1=(
  tests-v2/voice_lab/denoise_clips.py "$OUT"
  --assets "$L/assets"
  --tune "$L/tune" "$L/h90-native-tune/run.json" "$TUNE_SHA"
  --guard "$L/guard" "$L/h90-native-guard/run.json" "$GUARD_SHA"
  --holdout "$L/holdout" "$L/h90-native-holdout/run.json" "$HOLDOUT_SHA"
  --controls "$L/ctc-controls" "$L/rc24cn-plain/run.json" "$PLAIN_SHA"
)
CUDA_VISIBLE_DEVICES=0 python -B "${DN1[@]}"
```

Esperar `complete` con código 0 y conservar la huella de `run.json`
por separado. Una falla tras reservar el destino publica sólo el estado
de error con su etapa. No mezclar los archivos de dos ejecuciones.

```bash
RUN_SHA=$(sha256sum "$OUT/run.json" | cut -c1-64)
printf '%s\n' "$RUN_SHA"
python -B "${DN1[@]}" --verify "$RUN_SHA"
```

Para auditoría posterior usar la huella guardada originalmente. El modo
`--verify` exige los cuatro bancos y los mismos modelos locales. Reconstruye
ambas señales, los cambios y los totales sin cargar el decoder, consultar
la GPU ni escribir en el lote. Devuelve `verified` con código 0 si coinciden.
Los tiempos y las lecturas son observaciones archivadas, ligadas a la
huella externa. La verificación no demuestra que el proceso GPU volvería
a emitir esos textos.

## Interpretar la salida

En `run.json`, `criterion.failures` enumera los vetos o condiciones
incumplidas. Cada entrada de `splits` refiere a su JSONL, con una fila por
recorte, dos huellas F32LE y S16LE por perfil y sin muestras de audio.

- `apaga` presenta los aciertos conjuntos sobre recibidos y sobre todos.
  `gained_against_both` y `lost_against_either` comparan las mismas filas.
  `asr` usa los denominadores de pedidos de H90. En `controls` se informa
  `intact_controls` con el WER de prefijos íntegros.
- `against.archive` y `against.neutral` comparan DN1 con cada base.
  `against.drift` compara los dos neutros. Los grupos de diagnóstico
  se solapan. Cada indicador incluye el denominador aplicable, los
  aciertos de cada lectura, los cambios en ambos sentidos y el saldo.
  `blocked_rows` cuenta filas, una misma fila puede tener varios motivos.
- `timing` excluye huellas, cálculos de niveles y validación. Incluye
  preparación del PCM, inferencia, su suma y tiempo CPU del proceso.
  La memoria GPU es el máximo observado en este proceso al muestrear
  cada diez recortes desde el primero. El máximo de RSS cubre el proceso.

Pruebas independientes con bancos y decoder simulados, sólo en CPU.

```bash
python -B -m pytest -q -p no:cacheprovider tests-v2/voice_lab/test_denoise_clips*.py
ruff check --no-cache tests-v2/voice_lab/{denoise_clips,test_denoise_clips}*.py
ruff format --check --no-cache tests-v2/voice_lab/{denoise_clips,test_denoise_clips}*.py
```
