# Cobertura adicional de P12 sin sustituir disparos

## Prerregistro del 15 de diciembre de 2026

**Hipótesis propuesta, sólo para síntesis.** Medir cuánto aportaría P12
si se le concede exclusivamente un WAV en el que ni la primaria ni el
banco habitual llegaron al umbral. Es una recombinación retrospectiva por
entrada de dos corridas de una sala simulada. Usa el futuro completo del
WAV para descartar competencia. No implementa una espera de 640 ms ni
estima el rendimiento de esa espera, la latencia o la seguridad en la casa.

Fijar estas reglas antes de consultar resultados nuevos. Usar `tune` para
explorar la hipótesis y `guard` y `holdout` para regresión. Mantener todos
los casos y los dos informes de origen por separado.

1. Validar las dos referencias y las lecturas enlazadas según
   [REBIND_READS.md](REBIND_READS.md), con las mismas ondas, modelos comunes
   y configuración. Cotejar los recibos de la misma casa simulada con
   concurrencia 1, sin sugerencias. No volver a ejecutar modelos ni generar
   nuevos recibos. Los SHA-256 externos de los enlaces y de los recibos son
   entradas obligatorias.
2. Comprobar las trazas cuadro por cuadro. La primaria debe coincidir.
   La secundaria H90 inmediata conserva el valor del banco o lo supera con
   un valor de al menos 0,90. En un WAV con banco siempre inferior a 0,55,
   cada cruce H90 de 0,90 identifica inequívocamente P12. Usar los umbrales
   binarios de 32 bits de la captura. Las horas de cómputo no intervienen.
3. Conservar íntegramente la entrada habitual si **cualquier** cuadro
   alcanza el umbral primario 0,40 o del banco 0,55. Esto incluye cruces
   simultáneos y posteriores, aun después del recorte y aun sin publicación.
   Conservarla también ante cualquier detección, selección, veto, descarte,
   señal de ausencia de voz, captura incompleta o publicación habitual.
4. Incorporar la entrada H90 sólo si tuvo exactamente una detección,
   selección y publicación, sin guardias ni fallos, de tipo secundario 5,
   sin competencia ni comienzo cortado y con cola `quiet` incluso para
   consultas. Verificar que el primer cruce P12 pertenece al intervalo de
   espera de 3 a 10 cuadros anterior al disparo, tras los 24 de prefijo.
   Exigir la puntuación máxima correspondiente dentro de esa espera. Ante
   evidencia insuficiente conservar la entrada habitual. Nunca modificar
   un recorte, su puntuación, las palabras, la ruta o el recibo.
5. Seleccionar exclusivamente mediante trazas, contadores y metadatos de
   captura. Sólo después de fijar todas las elecciones consultar etiquetas,
   aciertos, textos y desenlaces para puntuar. Informar por entrada y por
   banco las omisiones, exclusiones, publicaciones adicionales, aciertos en
   acciones y consultas, admisiones negativas, efectos indebidos y duplicados
   de cada fuente y del derivado. Conservar errores de ambas fuentes aunque
   la política los excluya.

Una ganancia de aciertos en ajuste y reserva sin regresiones respecto de
la ruta habitual, sin nuevas admisiones negativas ni efectos indebidos o
duplicados justificaría probar una política causal en laboratorio. La ausencia
de pérdidas en el derivado es una propiedad de su selección. No demuestra
que una cola o un verificador compartidos puedan preservarla en tiempo real.

## Reproducción sin inferencia

Ejecutar una vez por `BANK` (`tune`, `guard` y `holdout`), con un `OUT_NEW`
distinto y aún inexistente fuera del repositorio y de las entradas. Usar un
checkout limpio, las referencias nativas completas y los enlaces generados
en `a1c68d389b4ca88cd550414863d20b4e7083493b`. Verificar las seis huellas
por método contra el inventario de la corrida original. Conservar por separado
los SHA-256 de `rebind.json` y de los recibos para los argumentos `*_SHA`.

```bash
sha256sum "$NATIVE_CUR/run.json" "$CAP_CUR" "$CAP_CUR.cache.json" \
  "$CUR/rebind.json" "$CUR/reads.jsonl" "$CUR_RECEIPTS"
sha256sum "$NATIVE_H90/run.json" "$CAP_H90" "$CAP_H90.cache.json" \
  "$H90/rebind.json" "$H90/reads.jsonl" "$H90_RECEIPTS"

python tests-v2/voice_lab/name_cover.py "$BANK" "$OUT_NEW" \
  --current "$NATIVE_CUR/run.json" "$CAP_CUR" "$CUR/rebind.json" \
    "$CUR_REBIND_SHA" "$CUR_RECEIPTS" "$CUR_RECEIPTS_SHA" \
  --h90 "$NATIVE_H90/run.json" "$CAP_H90" "$H90/rebind.json" \
    "$H90_REBIND_SHA" "$H90_RECEIPTS" "$H90_RECEIPTS_SHA"
```

`CAP_*` apunta a la captura sintética de la reproducción. La herramienta
reconstruye cada enlace en un temporal, coteja las huellas de los programas,
las referencias y el archivo auxiliar de caché y verifica cada `input_sha256`
contra la totalidad de sus lecturas. Recalcula `measure.evidence` para los
recibos originales. Las huellas permiten detectar sustituciones respecto del
inventario confiable. Los recibos por sí solos no acreditan qué binario los creó.

Consultar `run.json` sólo con `state=complete`. `protocol.current` y
`protocol.h90` contienen las seis huellas y la referencia de caché.
`result` compara `current`, `h90`, `derived` y el subconjunto `added_only`.
`reasons` informa el primer motivo de cada selección y `transitions` los
cambios pareados contra la vía habitual. `cases.jsonl` conserva por ID
sintético el origen elegido, los desenlaces y las huellas de los eventos y
recibos completos. No exporta audio, transcripciones ni tiempos.

## Revisión posterior a la primera medición

El selector revisado tras `be1b9094` conserva la entrada habitual cuando
`start == 0`. El servicio exige los 24 cuadros completos y una espera mínima
de tres. El disparo en el cuadro 20 tras un cruce en el 18 sería imposible
en esa ruta. Aun así, la traza resumida carece de un sello explícito del
disparo. Excluir el borde izquierdo en `unanchored_probe` puede omitir
un caso legítimo que abrió exactamente en el cuadro 24. Comparar esta cota
por separado de la primera medición.

Los vetos habituales se comprueban en `f32` incluso si una traza expresa
`0.40` o `0.55` con un decimal corto. Se mantiene la igualdad exacta de
las trazas, de los umbrales y de la puntuación de la publicación.
