# WN7 · Transferir dos verificadores a los pedidos sintéticos completos

Estado propuesto el 17 de diciembre de 2026 UTC, antes del contraste. Se
conocen resultados anteriores de FJ1 y WN5. La pregunta es cuántos de
los 110 pedidos de encendido o apagado conservan su sentido con WN5 y WN6
si ambos reciben exactamente el mismo intervalo de WN5-E. Un acierto de
sentido no establece el destino, el consentimiento ni una acción. Este
lector nunca publica en Nexa y carece de funciones de ejecución.

## Entradas

Usar las 1.204 ondas de [FJ1](FUNCTION_JOURNEY.md) de matriz
`51e384d8b23f6bce0794729e4febe66f0ec7bc0679df901ee62ac0d572c77d6d`.
Abrir cada manifiesto y comprobar todos los WAV con el lector de FJ1.
No abrir el banco ciego. Mantener una sola entrada de escritorio por
onda. Volver a verificar las huellas al terminar. El corte no conoce
ninguna anotación. Preflight sobre el inventario y el cierre de WN5-E,
sin comparar modelos, antes de iniciar el contraste.

- Reconstruir ambos ajustes con los dos juegos de pesos y el mismo
  inventario que [WN6](WAKE_POSTERIOR.md). Exigir igualdad de huellas
  de entrenamiento y diagnóstico entre ambas familias y excluir
  coincidencias de entrada o de ventana con esos conjuntos. Hay voces y
  frases compartidas con otros ensayos. No hay una población independiente.
- Usar el [cierre de WN5](WAKE_COMPLETE_WINDOW.md) sin relleno y sin
  repetición. Procesar la ventana congelada en los dos órdenes. Verificar
  que la entrada no se modificó al pasar por ningún extractor.
- No adaptar la red ni su corte a FJ1. Aplicar exclusivamente los
  criterios de [WN7-M](WAKE_JOURNEY_SCORE.md), incluida la misma
  cobertura de inicio y final en ambos lados. Separar los 982 controles
  de los 112 pedidos con otro objetivo. No proyectar los resultados
  sobre los pedidos reales ni como si fueran rutas de la casa simulada.

## Dos pasadas

Fijar CPU de dos hilos sin GPU ni conexión, con los entornos de WN5 y
WN6. Recorrer el inventario en orden directo y luego inverso, invirtiendo
también el orden de los dos modelos. Producir exclusivamente resúmenes,
huellas en orden canónico y tiempo de cálculo. Conservar por separado
el coste de ventana, la extracción y la clasificación. Registrar p50,
p95, p99 de cada etapa y el máximo residente de cada proceso. Una
repetición valida el esquema y denominadores de coste, sin exigir tiempos
idénticos. Volver a generar ambos informes antes de compararlos, sin
copiar probabilidades. Toda diferencia salvo tiempos, memoria y posición
de réplica es motivo de descarte.

```sh
python -BsuP -m wake_journey_run "$LAB" --preflight
python -BsuP -m wake_journey_run "$LAB" --cache "$A" "$B" --weights "$W" --replica 1
python -BsuP -m wake_journey_run "$LAB" --cache "$A" "$B" --weights "$W" --replica 2
python -BsuP -m wake_journey_run "$LAB" --cache "$A" "$B" --weights "$W" --verify "$R" "$S"
```

A y B son los sellos de extracción de WN6, W el informe de ajuste
replicado, R y S las huellas de las dos pasadas de lectura de WN7.
Los manifiestos, modelos y resultados se conservan fuera del repositorio.
