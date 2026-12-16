# OF10-R · Lecturas del ensayo de duración

Complemento del [protocolo OF10](FOLLOWUP_STRETCH.md). Diagnóstico
exploratorio con síntesis de ajuste, sin activación ni control de dispositivos.

## Criterio antes de inferir

Conservar las 12 fuentes y cuatro condiciones en el orden de OF10.
Aplicar a cada onda el único intervalo
`[max(0, onset−5120), min(samples, end+5120))` en muestras de 16 kHz.
El informe conserva los tamaños de onda, de señal entre marcas y de
intervalo. Los reconocedores reciben solo la señal. Usar los adaptadores
y las dos pasadas de [OF8-R](FOLLOWUP_PRONUNCIATION.md). La segunda
lectura de Turbo antepone 5.120 ceros y desplaza la señal hacia la
derecha, como en `boundary_reads.decode`.

El cruce `primary` mantiene ocho filas para `named_off`, voces 0 y 1
por Turbo sin relleno, Nano, Cohere y Canary. Cada fila muestra acierto
de texto completo de `original`, `verb`, `lamp` y `both`. Se exige
`verb` exacto y `lamp` inexacto en las ocho. Mostrar el recuento por
pasada y la reproducción de los ocho fallos de partida por separado.
Solo considerar el patrón reproducido si falla la base, se cumplen las
ocho comparaciones en ambos órdenes y no hay deriva de palabras en esas
tres condiciones. `both`, la voz 2 y Turbo con relleno quedan visibles
como controles. Ninguna decisión por mayoría.

Usar `measure.words` y cada referencia completa como en OF8-R.
Conservar nombre, verbo, texto exacto, cuerpo, pérdida o inserción de
«no», vacíos y pérdida de «no» con verbo. Distinguir «luz» y el sentido
léxico del verbo mediante la lista cerrada `followup_aux_score.ACTIONS`.
`apaga`, `apagar` y `apagues` indican apagado, el resto encendido.
Informar presencia del sentido previsto y del opuesto por separado,
incluso si aparecen ambos. El sentido del verbo en «no prendas» es
encendido y la negación se mide aparte. Estas señales no establecen
intención. `slots` muestra cada voz, orden y lector. `metrics` conserva
diferencias pareadas frente al original por fórmula y brazo, incluidas
las cuatro variantes sin nombre y todas las negaciones. Los tres pares
de cada contraste comparten las entradas entre lectores.

## CLI

Ejecutar en Bash desde la misma revisión limpia con OF10 integrado.
`L` es la raíz externa absoluta. `STRETCH` es la carpeta del banco
y `STRETCH_SHA` el SHA-256 externo de su `report.json`. Las carpetas
de salida tienen que ser nuevas al generar.

```bash
set -eu
p=tests-v2/voice_lab/followup_stretch_reads.py
run=rc43of10r1
args=(--stretch "$STRETCH" "$STRETCH_SHA")
cross=()
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for engine in turbo nano cohere canary
do
    out="$L/of10-reads-$engine-$run"
    unset PYTHONPATH
    export CUDA_VISIBLE_DEVICES=''
    if test "$engine" = turbo
    then
        export CUDA_VISIBLE_DEVICES=0
    elif test "$engine" = nano
    then
        export PYTHONPATH="$L/asr37-native/runtime"
    fi
    seal=$(nice -n 10 python -B "$p" "$L" "$out" "${args[@]}" --engine "$engine")
    printf '%s %s\n' "$engine" "$seal"
    python -B "$p" "$L" "$out" "${args[@]}" --engine "$engine" --verify "$seal"
    cross+=("--$engine" "$out" "$seal")
done
out="$L/of10-cross-$run"
seal=$(python -B "$p" "$L" "$out" "${args[@]}" "${cross[@]}")
python -B "$p" "$L" "$out" "${args[@]}" "${cross[@]}" --verify "$seal"
```

Guardar los sellos impresos por separado. La verificación y el cruce
reconstruyen los informes desde las columnas y el banco sellados, sin
invocar reconocedores ni el sintetizador. Mantener fuera de Git tanto
las ondas como los informes y las columnas de texto sintético.
