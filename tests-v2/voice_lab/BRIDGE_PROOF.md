# Conservación de la captura habitual al añadir P12

Comparación de tres salidas nativas de `synthetic_capture` por banco
`tune`, `guard` o `holdout`. Las tres deben usar `CACHE_READ` de la misma
caché H90 y la misma configuración de captura. Ver [INFERENCE_CACHE.md](INFERENCE_CACHE.md).
Preparar las seis huellas SHA-256 a partir del inventario confiable del ensayo.
Cada informe auxiliar es `<captura>.cache.json`. Desde un checkout limpio,
con una carpeta de salida nueva fuera de Git, ejecutar por banco.

```sh
python tests-v2/voice_lab/bridge_proof.py "$BANK" "$OUT_NEW" \
  --current "$CUR" "$CUR_SHA" "$CUR_SIDECAR_SHA" \
  --h90 "$H90" "$H90_SHA" "$H90_SIDECAR_SHA" \
  --subordinate "$SUB" "$SUB_SHA" "$SUB_SIDECAR_SHA" \
  --causal "$CASES" "$CASES_SHA"
```

La última opción es prescindible. Vincula `cases.jsonl` de la predicción de
`causal_cover.py` por huella externa, IDs y huellas exactas de los eventos
originales. Usa `audit.conditional`. Los aciertos del simulador quedan fuera
del criterio. La huella externa debe provenir de una corrida conocida, por
ejemplo `fafb1a48` o `9557746b`. El archivo de casos aislado no certifica
el commit de su productor.

Se exigen ondas sintéticas registradas, orden completo, políticas y clave
común de motores. H90 agrega la sonda inmediata de umbral 0,90. La tercera
corrida identifica `policy.probe_subordinate=true`. Su traza debe ser igual
a la habitual, incluso en la columna de tiempo de la grabación común.
Parakeet se ejecuta en cada pasada. Se exige igualdad exacta de todos los
campos de cada recorte, incluido `shadow`, salvo `shadow_ms`. Se preserva
el orden, aun ante dos recortes que sólo difieren en una palabra.

Sólo se atribuye un aporte a una entrada habitual inactiva. Debe haber una
única detección, selección y publicación secundaria íntegra en H90 y en la
candidata, verificadas sin competencia, con la misma puntuación, cola quieta
y 24 cuadros posteriores completos. Se comprueban la espera de 3 a 10
cuadros y el primer cruce de la sonda. Cualquier cruce habitual, aun posterior,
se señala para revisión retrospectiva. Este chequeo no se aplica en vivo.

- Salida 0 con `state=complete` significa que la comparación no halló una
  violación. Revisar también `prediction_only`, previsiones sin aporte nativo.
- Salida 3 con `state=blocked` conserva el detalle por entrada. Se bloquean
  cambios en la vía habitual, intentos nuevos descartados, dobles publicaciones,
  aportes sin justificar y aportes ajenos a la predicción si se suministró.
- Salida 2 indica evidencia inválida o destino no disponible. Se descartan
  resultados parciales.

`run.json` contiene las huellas y los totales. `cases.jsonl` separa recortes
conservados, aportes y alertas por ID, sin texto ni audio. Los aportes en
controles merecen revisión independiente de admisión. La evidencia cubre la
captura. No se abren lecturas de ASR ni recibos, no se evalúan permisos ni
efectos y no se mide latencia real. La clave de inferencia cubre Silero, las
cabezas de activación, sus auxiliares, adaptadores y ONNX Runtime. El informe
declara Parakeet activo sin acreditar la identidad de sus pesos.
