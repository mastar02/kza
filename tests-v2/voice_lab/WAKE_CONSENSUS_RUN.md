# WN11-R · Reconstrucción del acuerdo sobre las dos pasadas

Comparación sintética de [WN11-S](WAKE_CONSENSUS_SCORE.md). Usar el
entorno de CPU de [WN9](WAKE_LITERAL_TRANSFER.md) y la misma revisión
limpia para crear y verificar. `L` debe ser una ruta absoluta al laboratorio
privado fuera de Git. Primero verificar los recibos originales de WN8 y
WN9 con sus productores. Los cuatro SHA-256 de las pruebas y los dos índices
F16 de transferencia quedan fijados en el ejecutor.

```bash
wn11() {
  CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -B \
    tests-v2/voice_lab/wake_consensus_run.py "$L" \
    --wn8 8d9e33363f7b08d8ada9f5cd32ddbf3b71b57088fcc17bf400ef28bee7f0d2a4 \
           98f31d77e44384ba06947d5c4f75620c852aa338aca66f0caef3c14bdc4bfe69 \
    --wn9 0c2eea2dd189cc92645adc38bc89c2a401a4bdda70c4159ca0b75934e3745c43 \
           826199c60217e108a0647452a9f6f38c3041a377e62abedaa030b5eac68d6071 "$@"
}
digest=$(wn11) && wn11 --verify "$digest"
```

- Usar las propuestas originales de WN8. Comprobar los dos índices
  sellados contra los 2.567 recortes y el inventario. La verificación
  previa de WN8 respalda los bytes F16 y el entorno histórico. Aquí
  sólo se releen sus índices, sin ejecutar Turbo ni abrir sus pesos.
- Reconstruir WN9 en ambos órdenes desde sus matrices CTC selladas y las
  copias ya ajustadas WN5 y WN6, incluyendo las comprobaciones originales
  de entradas, parámetros, comparativas y masas. WN6 y WN8 usan ambos
  la clave histórica `wn6` en FJ1, cada uno en su propia serie.
  Cotejar WN5 entre las dos series por cada onda y cruzar por banco y
  posición original, incluso tras una o varias ventanas ausentes.
- Exigir identidad de decisiones y del informe completo de WN11-S en las
  dos pasadas. Las diferencias de tiempo o memoria de los experimentos
  anteriores se validan en sus propios recibos y quedan fuera del cruce.

Se publica una vez `wn11-consensus.json` en la raíz privada. La verificación
repite el cálculo y compara todos los bytes con el archivo sellado. Ambas
invocaciones devuelven su SHA-256. `before` recoge los veredictos previos,
`after` contiene la puntuación completa, `summary_sha256` cubre su forma
canónica y `decisions_sha256` permite separar cambios de propuesta.
`discard` y `blockers` superiores son los de la hipótesis principal.
Poder reconstruir un descarte sigue siendo una verificación válida.
El ensayo no autoriza acciones, cambios de servicio ni despliegue.
