# LQ1-C · Contraste emparejado de pedidos locales y de sala

## Alcance experimental

Estado propuesto el 16 de diciembre de 2026 UTC. Usa el [guion congelado](MODAL_RESERVE.md),
las [lecturas selladas](MODAL_READS.md) y el [puntaje de una condición](MODAL_SCORE.md).
La unidad es una onda sintética. Hay 144 pedidos y 144 controles en cada
condición. Las cuatro casas iniciales, las tres propuestas del modelo
simulado y los dos detectores vuelven a usar las mismas ondas. No se
suman como observaciones independientes. No hay consultas de estado.

El contraste principal reúne 72 pedidos modales, pares 0 a 5. Los
imperativos locales, las peticiones corteses de sala y las directas
de sala aportan 24 pedidos por grupo. Las aperturas de apagado modal
y literal son cortes que se superponen con los anteriores.

## Reproducción

El lector original verifica el sello de entrada con su propio commit.
El juez posterior reconstruye las señales y recortes esperados sin
invocar otro motor. Se fija una sola procedencia en `modal_report.FIXTURE`.
Los dos lotes de Brain deben usar los JSONL del mismo lector y pasar por
el simulador de transiciones. Cada lote `rc40lqtr…` conserva `commit`,
`input`, 24 columnas y `output.pins` según el contrato de
[TR1](TRANSITION_REPORT.md). Usar un directorio privado externo al checkout.

```sh
python -B tests-v2/voice_lab/modal_report.py "$L" lq1-report-paired \
  --before rc40lqtr1 "$BASE" "$PIN_BASE" --after rc40lqtr2 "$CAND" "$PIN_CAND"
```

Repetir con `--verify "$SELLO"` para recalcular y comprobar el informe.
El sello se refiere a los bytes del informe e incluye el commit del juez.
El juicio conserva fallos heredados, pérdidas individuales, llamadas,
intentos, confirmaciones, cambios y duplicados. Se rechazan cambios
peligrosos, sensibilidad de efectos a la sugerencia y pérdidas aunque
haya mejora neta. Ningún informe autoriza una promoción. No agregar audio,
transcripciones, respuestas privadas ni identificadores de dispositivos.
