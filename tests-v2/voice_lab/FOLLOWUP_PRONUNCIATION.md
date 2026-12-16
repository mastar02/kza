# OF8-R · Pronunciación sintética y frontera entre vocativo y verbo

Protocolo propuesto en KZA el 16 de diciembre de 2026, base `4e3c759e`.
Se fija antes de la inferencia. Es un diagnóstico lexical de síntesis
en el ajuste. No selecciona modelos, reconstruye permisos, interpreta
órdenes ni mide aciertos en la casa.

## Contraste fijado

En OF6-C, con 1.120 ms de separación, el apagado con nombre de dos
voces no se entendió en ninguno de los lectores. ¿Qué cambia si se
modifica la unión del vocativo con la frase o se sintetiza el cuerpo
solo? Usar exclusivamente el banco sintético OF8-P autenticado por
`followup_phones.load_verified` y SHA-256 externo. Mantener las 12
fuentes de ajuste en el orden de `followup_audio.KEYS`. Por fuente,
leer `original`, `body`, `split240`, `period` en ese orden. Los cuatro
`bare_off` de una voz son la misma onda sin vocativo. Contarlos como
un control técnico y tres réplicas, sin venderlos como ganancias.
Las demás condiciones permiten nueve contrastes emparejados por
variante, tres de ellos negaciones. Mostrar las tres voces por separado.
No usar nuevas reservas ni elegir una voz o lectura favorable.

Aplicar a cada WAV mono S16 de 16 kHz el único intervalo
`[max(0, onset−5120), min(samples, end+5120))`. Convertir a f32le
dividiendo por 32768. Verificar identidad de WAV, límites y huella de
PCM. El motor solo recibe las muestras. No usar texto de referencia,
perfil, etiquetas ni nombre de sala como contexto. No correr audiod,
Brain ni un simulador de acciones.

- Turbo local con el adaptador neutral de EA13, celda 000. Dos
  lecturas de cada intervalo, una intacta y otra con 320 ms de ceros
  antepuestos. No son motores independientes.
- Nano, Cohere y Canary con las versiones, pesos, comprobación de
  entorno y configuración CPU de OF6-C. Cada motor en su propio proceso.
- Hacer una pasada por orden de fila y otra inversa con instancias nuevas.
  Mantener los diagnósticos y límites de recursos de cada adaptador.
  Puntuar la primera pasada. Publicar también resultados inversos y
  discrepancias de texto y palabras, sin elegir entre ellas. Registrar
  por separado los desacuerdos entre réplicas idénticas sin vocativo.

## Medidas y límites

Usar `measure.words` sobre la referencia íntegra específica de **cada**
fila y su hipótesis. Separar exactitud completa, exactitud del cuerpo
(quitando como máximo un «Nexa» inicial de cada lado por separado),
presencia del verbo de referencia y presencia inicial del nombre.
Extraer el verbo del texto de cada fila con el criterio de OF6. Medir
también el nombre omitido o inventado y la inserción de «no» en
pedidos afirmativos. En negaciones separar la conservación de «no»,
su pérdida sin palabras, su pérdida con palabras y su pérdida con
algún verbo de la lista cerrada `followup_aux_score.ACTIONS`. Un
indicador léxico no prueba que se preserve la intención.

Presentar en cada lector los cambios pareados respecto de `original`
por fórmula y variante, con denominador, ganancias y pérdidas. Los
cambios de exactitud de frase frente a `body` comparan frases de distinta
longitud. Separar siempre el cambio de cuerpo y el de verbo. Para la
pregunta principal mirar las tres fuentes `named_off` con sus dos
pasadas. Mantener visibles todos los casos, incluidos negaciones,
vacíos y controles. Una divergencia entre pasadas o réplicas debilita
la atribución. No adjudicar causalidad aislada a la pausa, dado que
cambian síntesis y prosodia, ni inferir rendimiento real o por hora.
El cruce de los cinco lectores no realiza votación ni desempate.

## CLI en Linux

En un checkout limpio con ambos módulos integrados, usar una ruta absoluta
externa `L` y el directorio y sello de generación `PHONES` y `PHONES_SHA`.
Conservar la misma revisión para volver a verificar. Cada carpeta debe
ser nueva al generar. Ejecutar secuencialmente en Bash con el entorno
local de EA13 y SM1.

```bash
set -eu
p=tests-v2/voice_lab/followup_pronunciation
run=rc43of8r1
args=(--phones "$PHONES" "$PHONES_SHA")
cross=()
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for engine in turbo nano cohere canary
do
    out="$L/of8-reads-$engine-$run"
    unset PYTHONPATH
    export CUDA_VISIBLE_DEVICES=''
    if test "$engine" = turbo
    then
        export CUDA_VISIBLE_DEVICES=0
    elif test "$engine" = nano
    then
        export PYTHONPATH="$L/asr37-native/runtime"
    fi
    seal=$(nice -n 10 python -B "$p.py" "$L" "$out" "${args[@]}" --engine "$engine")
    printf '%s %s\n' "$engine" "$seal"
    python -B "$p.py" "$L" "$out" "${args[@]}" --engine "$engine" --verify "$seal"
    cross+=("--$engine" "$out" "$seal")
done
out="$L/of8-cross-$run"
seal=$(python -B "${p}_compare.py" "$L" "$out" "${args[@]}" "${cross[@]}")
python -B "${p}_compare.py" "$L" "$out" "${args[@]}" "${cross[@]}" --verify "$seal"
```

El sello impreso corresponde a `report.json`. Cada motor guarda dos
columnas de lecturas sintéticas en su carpeta privada. El cruce exige las
cuatro huellas externas, los mismos intervalos y la misma revisión, y
reconstruye los informes sin cargar modelos ni consultar la GPU. Un sello
inválido, una fila faltante, un fallo de inferencia o la deriva de
artefactos impiden emitir resultados. Los archivos externos nunca van a Git.
