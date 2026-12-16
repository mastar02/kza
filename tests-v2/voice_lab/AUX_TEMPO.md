# SV2-A · Cohere Transcribe Nano en la verificación secundaria de KS2 y LQ1

Prerregistro propuesto el 16 de diciembre de 2026, sobre
`c9b9d852e45a7fed345415747fad21b42d1b1fe4`. Ensayo exploratorio local y
exclusivamente sintético. Ambos bancos ya se usaron. La mejora marginal de
SV1 y sus exposiciones adicionales impiden inferir que un cambio de motor
sea seguro para el hogar. Este ensayo no evalúa una reserva ciega, no envía
decisiones y no permite promover un modelo ni alterar permisos.

## Pregunta e insumos cerrados

Medir si Nano cambia la cobertura y el tiempo de la segunda lectura sobre
los mismos intervalos de las vías `cur` y `h90`. La evaluación de decisiones y
controles en casas simuladas se registra por separado. Ninguna etiqueta ni
texto de referencia interviene en la inferencia o en la elección del corte.

| Banco | Captura y SHA-256 de output.pins | Lector y SHA-256 de report.json |
|---|---|---|
| KS2 | `rc40ks2a1` · `11e24c357d2ffe004cdafb4014b1005612e0f57fe4841c26e81ac47ba0f1c3ac` | `ks2-rc40ks2r1` · `dcbadb83651327620f83da06ef3cb5ba26398a0e7203885023289b4e2ac4fec7` |
| LQ1 | `rc40lq1b1` · `c8073123fe1f306e6862765298b903278681e407fd0f9b37370289a1372b95ba` | `lq1-rc40lq1r1` · `cea5a5258866357d85b4b14b0f2e548cdf10d28209773ac64689a79833ad2b02` |

Usar los contratos congelados de TR1 y LQ1-C. Verificar el banco completo,
cachés, geometría y cada entrega de ambas columnas antes de decodificar.
Exigir la implementación de Nano usada por SI3-R y el sello de SM1R
`rc37sm1rerun1/nano/report.json`
`2dfcfa61a5edf07e403957c4321aa86ed23e275e526170bfd2752a53b227a085`.
Cotejar el paquete adaptado, su módulo nativo y envoltorio, entorno,
pesos int8 y tokens. Sherpa 2.0.4 en Linux, CPU, dos hilos, español,
greedy, puntuación e ITN del adaptador SM1R. Sin GPU, vocabulario auxiliar,
pistas ni cambios de modelo. Un proceso aislado por banco y un flujo nuevo
por intervalo. Calentar con uno y tres segundos de ceros. Un error nativo
en cualquier etapa, incluido el calentamiento, invalida la publicación.

## Intervención y límites

1. Recorrer las entregas en orden de manifiesto, dentro de cada onda
   `cur` y luego `h90`, dentro de cada vía en orden de publicación. Solo se
   decodifican los recortes de tipo 5. Compartir una observación únicamente
   si coinciden onda, inicio, fin y huella de PCM f32le. No combinar ondas
   ni computar como nueva inferencia una observación compartida.
2. Usar el PCM S16LE a 16 kHz de la onda verificada, convertido sin pérdida
   a float32 y cortado en [inicio, fin) sin relleno adicional. Como en SV1,
   se comparan cadenas completas. Parakeet histórico agrega 320 ms a cada
   extremo. Nano usa la preparación de SI3-R. La diferencia incluye el
   preprocesamiento y no aísla solo el efecto de los pesos.
3. Sustituir únicamente `shadow` en el evento y la fila de tipo 5. Preservar
   todos los recortes, ausencias, lecturas y relecturas de Turbo, valores
   de confianza, marcas, decisiones de captura y tiempos originales,
   incluido `shadow_ms` para la simulación. Conservar también las cadenas
   vacías devueltas sin fallo. No filtrar por tiempo o concordancia.
4. Por vía informar coberturas por onda y recorte, ausencias, vacíos,
   discrepancias, cambios y coincidencias exactas con Parakeet. Medir
   p50, p95, p99, máximo, cuentas de al menos 1.800 ms y tiempo CPU. La
   referencia usa `shadow_ms` histórico. El tiempo observado de Nano incluye
   crear el flujo y decodificar. Los tiempos se registran por fuera del
   simulador. No son observaciones contemporáneas ni latencias de servicio.
5. Una diferencia ajena al campo permitido, una entrada sin vínculo, mezcla de
   bancos, error de decoder, deriva de código de lectura o cambio de huella
   invalida el resultado. Regenerar las columnas y los agregados offline con
   un sello externo sin construir el modelo. Al repetir la inferencia comparar
   ambas columnas completas y sus huellas de orden e intervalos. No elegir la
   mejor repetición. Cualquier pérdida o nueva exposición en los controles,
   incluso con mejores totales, requiere descartar la sustitución.

## Reproducción y archivo

Prerregistro en `af1a90cc95c9d01062b18c2dab07e3374d79c2e1`. En Linux como
`yo`, usar el entorno local ya verificado de SI3-R y el checkout limpio con
los adaptadores originales de KS2 y LQ1. Las huellas de `hw/onnx/mod.rs`,
`hw/onnx/wake.rs` y `wake_bank.rs` forman parte de ambas cachés. Un cambio
posterior en cualquiera de ellos impide reutilizarlas desde esa revisión.

```sh
umask 077
L=/home/yo/.local/state/nexa-reliability-20261215
RUN=tests-v2/voice_lab/aux_tempo.py
for suite in ks2 lq1
do
    OUT="$L/sv2-$suite-rc40sv2r1"
    seal=$(CUDA_VISIBLE_DEVICES='' nice -n 10 python -B "$RUN" "$L" "$OUT" --suite "$suite") || exit 1
    printf '%s %s\n' "$suite" "$seal"
    python -B "$RUN" "$L" "$OUT" --suite "$suite" --verify "$seal" || exit 1
done
```

Conservar ambos sellos externos. Para una réplica usar `rc40sv2r2` en
directorios nuevos. El programa instala atómicamente solo `cur.jsonl`,
`h90.jsonl` y `report.json` tras verificar también el diagnóstico nativo
y volver a cotejar las fuentes. Al reabrir no se importa Sherpa ni se
requiere volver a cargar pesos. Se necesitan los insumos sellados y el
informe de SM1R. Un commit nuevo que solo integre un puntuador conserva
el Git firmado del productor si las dependencias del lector son idénticas.

`aux_tempo.load_verified(root, out, suite, seal)` acepta objetos `Path`,
el nombre `ks2` o `lq1` y el SHA-256 hexadecimal de `report.json`. Devuelve
el manifiesto por ID, los eventos proyectados por vía, los bytes de sus
dos columnas y el informe. El simulador consume esos mismos bytes. El
informe codificado con `hybrid_run.encode` contiene el origen en `baseline`,
las huellas de salida en `files` y el Git productor en `source.git`.
Para cada inferencia única `measurements` guarda una terna de huella,
tiempo de pared y CPU en ms. La huella vincula identidad, ordinal,
onda, extremos, PCM y texto. No se vuelcan textos en el informe.

En `arms` una medición compartida se atribuye a cada vía que la utiliza.
Para consumo global usar `unique_tempo` y `unique_timing`, sin sumar las
vías. `unique_pairs` conserva el significado de EA13 e incluye también
los intervalos sin intervención. `interval_order_sha256` incluye la
hipótesis y el orden y excluye tiempos. Cero lecturas en una vía da
cuentas cero y percentiles nulos. Las duraciones históricas de Parakeet
tienen resolución entera en ms. Una lectura no vacía no acredita acierto.
