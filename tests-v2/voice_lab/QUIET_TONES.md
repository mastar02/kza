# QD5 · Conversión de amplitud y cruces en tonos débiles

## Prerregistro experimental del 16 de diciembre de 2026

Base de lectura `09379f3e9a92739dda4e21a52772a0c520356b2f`. Sólo en laboratorio,
sin audio doméstico, cambios al servicio, acciones ni decisiones de despliegue.

En `crates/nexa-audiod/src/hw/alsa.rs` la muestra S16 `n` llega como
`x = f32(n / 32768)`. Para mel, `hw/onnx/wake.rs` trunca hacia cero
`f32(clamp(x, -1, 1) * 32767)`. En el dominio S16 esto da `n - signo(n)`,
incluida la desaparición de ±1. QF1 midió la reducción de nivel. QD2 a QD4
estudiaron memoria y paridad usando esa misma conversión. El contraste nuevo
pregunta si la distorsión de un tono, incluidos los armónicos que se pliegan
por encima de 8 kHz, puede causar cruces primarios tempranos en una historia
débil. Un efecto espectral por sí solo no alcanza. Un testigo fijo será la
amplitud pico a 7 kHz en el primer bloque de 3 kHz, fase cero, nivel 22 estable.

## Entradas y tamaño

Una onda mono de 88 cuadros de 1.280 muestras, 16 kHz, por tratamiento.
Grilla cartesiana en el orden siguiente, con la fase variando más rápido.

- Frecuencia en Hz, 50, 100, 200, 375, 733, 1000, 1475, 1800, 2200, 2700,
  3000, 3413, 4100, 5100, 6000, 7050.
- Nivel nominal RMS S16 del tono sin modular, 1, 3, 12, 22, 90, 130.
- Perfiles `steady` y `modulated`.
- Fase inicial `k π/8`, k de 0 a 3.

Para índice i desde cero usar seno de
`2π ((f i) mod 16000) / 16000 + k π/8`, amplitud `nivel × sqrt(2)`.
En el segundo perfil multiplicar por `0,15 + 0,85 sin²(π (i mod 7040) / 7040)`.
Evaluar en f64, redondear una vez al entero más próximo con empates al par,
sin recorte ni renormalización. Se conservan niveles y fases que terminen
coincidiendo por cuantización. Contar también las huellas de onda distintas.

Sumar silencio digital y los primeros 88 cuadros de los cuatro fondos QF1
`white`, `filtered`, `mains`, `pulsed` a cada nivel 1, 12, 90 y 130, con sus
semillas y escala originales. Son 768 tonos y 17 controles. Por pasada se
procesan 69.080 cuadros distintos por posición, 207.240 pasos de frente
acústico y 172.700 bloques Silero de 512. Una sola CPU lógica de inferencia,
sin ajuste del detector ni elección posterior de frecuencias.

## Intervención y paridad

Las tres rutas conservan exactamente la misma entrada `x`, los límites de
cuadro, el historial y los pesos. Sólo varía la entrada de mel.

- A usa el truncamiento real en f32. Comprobar el dominio S16 entero y la
  identidad binaria de cada tensor de la ruta habitual de `wake_contrast.Stream`.
- B usa `n` exacto en f32.
- C usa `n × sqrt(sum(A²) / sum(n²))` con sumas por cuadro, cálculo f64 y
  redondeo final f32. Si el denominador es cero usar ganancia cero. El
  solapamiento de 480 muestras lleva su ganancia original. C controla energía
  sin el truncamiento muestra a muestra. La ganancia variable de C puede
  modular un borde, de ahí la comparación separada del perfil estable.

Cada onda y brazo arranca de cero, sin prólogos ni colas extra. Rotar A/B/C
una posición por onda. Conservar el relleno inicial del detector y las mismas
sesiones CPU ORT 1.24.3 y pesos de QD4. Observar la primaria con ventana 16
y P12 con 12, umbrales inclusivos 0,40 y 0,90 en f32. El cruce de P12 es
sólo diagnóstico. Verificar las huellas de pesos antes y después.

Calcular una vez por onda el RMS de `x` con suma f64 y resultado f32, y el
Silero de captura fijado en `mic_masks_signal.MODEL`, con el mismo estado,
64 de contexto y máximo de bloques completos por cuadro. Conservar las 256
muestras pendientes en cuadros impares. `low15` requiere 15 cuadros contiguos
hasta el actual inclusive, cada uno con RMS ≤ 0,004 y VAD < 0,20 en f32.
`low26` extiende la ventana como diagnóstico de memoria. Tras los 32 cuadros
de calentamiento de PC2 se requieren otros 15 para `warm_low15`, por tanto
su primer índice posible es 47 al numerar desde 1. Se supone inactividad y
continuidad perfectas para estas máscaras. No se simulan permisos, ocupación,
arbitraje, apertura, NoSpeech, detección de palabras ni encaminamiento.

## Criterio de lectura y descarte

Registrar por onda, brazo y cabeza los altos, flancos y primer alto desde el
inicio y con cada máscara, además de si **el primer alto absoluto** ya cumplía
cada máscara. Un segundo cruce no sustituye al primero. Comparar presencias,
altos exclusivos y cambios de primer índice por pares A/B, A/C y B/C sobre
las mismas ondas. Desglosar al menos por frecuencia, nivel y perfil, con los
controles separados, incluso si todas las cuentas de cruces son cero.

El testigo principal es un tono cuyo **primer** alto primario A cumple
`warm_low15`, sin ningún alto primario B ni C en la onda completa ni alto
P12 en A. Para considerar reproducida la hipótesis sintética exigir testigos
en dos frecuencias diferentes como mínimo y representación de ambos perfiles.
Esto descarta atribuir al truncamiento un cambio compartido con el control
de energía. Informar también los testigos con sólo `low15`. Si no se alcanza
el criterio, rechazar la explicación en esta matriz aunque cambien los
puntajes o se observen armónicos.

Cualquier onda antes negativa con alto nuevo en B o C para cualquiera de las
cabezas bloquea la propuesta de investigar un reemplazo. Repetir con huella
idéntica de mediciones antes de seguir. Aun con resultado favorable, faltaría
contrastar pedidos y controles independientes y aperturas nativas en sombra.
No se estima la frecuencia de fallos reales, la eficacia en una habitación,
ni la sensibilidad al habla. Ningún resultado habilita una acción.

## Reproducción y lectura

Ejecutar en Bash dos veces desde el mismo árbol limpio. Usar el Python de
laboratorio en `PY` y el directorio externo de activos en `L`. Se validan
los cinco pesos ya instalados. No se abre ningún banco de voz.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$L/rc38-ort124/site"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=tests-v2/voice_lab/quiet_tones.py
for trial in 1 2; do
    output="$L/rc38qd5r$trial.json"
    args=(--assets "$L/assets" --report "$output")
    nice -n 10 "$PY" -B "$runner" "${args[@]}"
    pin=$(sha256sum "$output" | cut -d' ' -f1)
    nice -n 10 "$PY" -B "$runner" "${args[@]}" --verify "$pin"
done
cmp "$L/rc38qd5r1.json" "$L/rc38qd5r2.json"
```

Cada salida se crea de forma exclusiva. Guardar los SHA256 externos y
cotejarlos con los impresos. La verificación posterior requiere el mismo
checkout, pesos, intérprete, arquitectura, NumPy y el sello original.
Regenera las señales y la puntuación completa sin ONNX. La identidad de
la biblioteca ORT queda respaldada por el sello de ejecución original.
Repetir el motor implica volver a ejecutar el generador con otro destino.

En `rows` quedan los parámetros sintéticos, huellas, `trace` y `events`.
Las trazas son hexadecimal f32 little endian. Silero incluye los 88 cuadros.
Las cabezas omiten sus primeros 15 y 11 cuadros sin estimación. La posición
de cada observación se conserva al verificar. No se guarda PCM ni vectores.

- `overall` y `groups` agrupan ondas y cuadros. `eligible` es el número de
  posiciones de señal en la máscara, incluidas las anteriores al primer
  puntaje. `any_high` cuenta ondas con al menos un alto dentro de la máscara.
  `first_qualified` cuenta ondas cuyo primer alto absoluto estaba dentro.
  `rises` respeta el estado del cuadro anterior incluso fuera de la máscara.
- En `AB`, `AC` y `BC` el lado izquierdo se escribe primero. `left_only`
  y `right_only` cuentan ondas. El sufijo `_frames` distingue cuadros.
  Los adelantos exigen que ambos tengan algún alto dentro de la máscara.
- `criterion.synthetic_pattern` comprueba la hipótesis con los testigos
  registrados. `blocked_by_new_crossing` sólo vigila nuevas ondas altas.
  La ausencia de ambos indicadores también es un resultado negativo.
