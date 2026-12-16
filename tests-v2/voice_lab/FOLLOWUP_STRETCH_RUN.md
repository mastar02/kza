# Ejecución del contraste de duración OF10

El [protocolo](FOLLOWUP_STRETCH.md) se registró antes de generar los
brazos. Usar la revisión integrada del productor y lector para cada
paso. En el entorno CPU de OF8 deben estar disponibles los directorios
externos `$L/of8-phones-rc43of8p1` y `$L/of9-duration-rc43of9a3`.
Los sellos originales se verifican antes de usar los archivos. El banco
usa exclusivamente el conjunto sintético de ajuste.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=tests-v2/voice_lab/followup_stretch.py
STRETCH="$L/of10-stretch-run1"
STRETCH_SHA=$(python -B "$p" "$L" "$STRETCH") &&
  python -B "$p" "$L" "$STRETCH" --verify "$STRETCH_SHA"
```

El segundo proceso regenera las señales y exige igualdad de bytes.
Las etapas de lectura pueden verificar la firma del informe, la identidad
de cada toma, longitud, ruido circundante y procedencia con
`load_verified` sin volver a generar las señales. Una alteración o
falta de insumos invalida el ensayo. No se escribe el modelo instrumentado.
