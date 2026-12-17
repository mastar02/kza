# WN12-R · Comparar la cronología de eventos con ambos clasificadores

Usar las dos extracciones sintéticas de ajuste y las dos de transferencia
de [WN8](WAKE_ENCODER.md). La arquitectura y los descartes están fijados
en [WN12-M](WAKE_EVENTS_MODEL.md). El ajuste y la transferencia son
procesos separados. Nunca reemplazar una réplica fallida por la otra.

## Procedimiento local

En el productor de ajuste `b33069a0f03ee72cfd07ad0ad754c6c3c0173aca`, usar la CPU de WN8
con dos hilos, el directorio privado del laboratorio `L` y el código de
`tests-v2/voice_lab` en `PYTHONPATH`. Sin red ni GPU.

```bash
set -eu
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
train_events() {
  python -BsuP -m wake_events_fit "$L" --cache \
    b698457bbea6e45707a795344fe89167a0bf212153790569b072fa9debcd238c \
    acb6c1ffc461ed253b13c4e30355ec8fa707924272f5e2a11dea41456d45e924 "$@"
}
first=$(train_events --replica 1)
second=$(train_events --replica 2)
test "$first" = "$second"
train_events --verify "$first" --producer b33069a0f03ee72cfd07ad0ad754c6c3c0173aca
```

Verificar antes los dos recibos originales con el productor de WN8-R
`9225250ad7dcb0a291011d001f3b2a0dd6f9ed50`. En la revisión limpia que incluye
este ejecutor y con el mismo entorno, obtener dos informes sellados
y reconstruir ambos. Los índices y pesos aceptados están fijados por
huella en el ejecutor. No admite archivos de pesos arbitrarios.

```bash
direct=$(python -BsuP -m wake_events_run "$L" --replica 1)
inverse=$(python -BsuP -m wake_events_run "$L" --replica 2)
python -BsuP -m wake_events_run "$L" --verify "$direct" "$inverse"
```

## Interpretación

En cada caso, leer sin alterar los recibos de WN8. Volver a contrastar
el SHA de las matrices leídas, los metadatos de las ondas y el orden de
los cierres. Reutilizar sólo los valores de referencia de WN5 que están
sellados en la comparación anterior y en el inventario del banco. Cada
lectura de WN12 recibe únicamente su matriz. En `science.journey_rows`
el nombre histórico `wn6` representa el candidato de ese archivo, es
decir WN12. Los campos `vs_wn5` y `vs_wn8` de `summary` desglosan los
cambios y las pérdidas de apagados por índice de cada banco.

El coste `classifier_ms` mide la clasificación a partir de la matriz
disponible, incluida la normalización y la suma CTC. No incluye codificar
Turbo ni transferir datos. Se coteja la identidad de todo el contenido
excepto el número de réplica, los percentiles y el máximo residente,
que sí deben satisfacer el contrato numérico. Un resultado distinto
entre sentidos añade un veto. Ningún resultado concede permiso de uso
en la casa y los controles siguen siendo señales sintetizadas conocidas.
