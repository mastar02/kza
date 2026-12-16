# TR1 · Comparar transiciones sin volver a transcribir

**Estado** `proposed` · 16 de diciembre de 2026 UTC. En la simulación
original la luz y Cosmos empezaban apagados. Un apagado correctamente
confirmado podía dejar el estado igual. La medida adicional distingue un
cambio de ese caso. Sólo usa evidencias sintéticas de KZA.

## Entradas cerradas

* El banco de [KS2](SPEAKER_CAPTURE.md) ya se observó. La comparación
  posterior de la cortesía de una sala es de desarrollo. El detector,
  la transcripción, las dos lecturas, su confianza y el corte no cambian.
* La ejecución exige la captura `rc40ks2a1` con huella
  `11e24c357d2ffe004cdafb4014b1005612e0f57fe4841c26e81ac47ba0f1c3ac`.
  La lectura `ks2-rc40ks2r1` de `8bf65690f4f22f7cb4e1458bdef355efcab8c1b5`
  tiene el sello `dcbadb83651327620f83da06ef3cb5ba26398a0e7203885023289b4e2ac4fec7`.
  Se cotejan la ficha original, el manifiesto, los 216 WAV, la caché de
  captura y los intervalos, incluidas las señales sin entregas. El lector
  comprueba si dos intervalos idénticos comparten las mismas inferencias.
  No se etiqueta una lectura antigua con la fuente actual.
* Usar dos directorios nuevos `rc40trks*` fuera de Git con los resultados
  de [TR1](TRANSITIONS.md). En cada uno guardar `commit` con el SHA Git
  completo de la fuente de Brain e `input` con el sello de la lectura,
  ambos con LF. Ejecutar las cuatro combinaciones iniciales, las columnas
  `cur` y `h90` y las sugerencias `silent`, `turn_on` y `turn_off`. Cada
  combinación produce `ESTADO-COLUMNA-SUGERENCIA.jsonl`. No dar etiquetas
  de intención ni el estado deseado al simulador.
* Dentro de cada directorio, obtener `output.pins` con
  `LC_ALL=C sha256sum commit input *.jsonl > output.pins` usando orden
  léxico C también en el shell. Verificar las huellas y guardar aparte
  el SHA-256 de ese índice. El evaluador comprueba el compromiso externo,
  el inventario cerrado, las 24 salidas, la identidad del productor,
  el orden y el SHA de las lecturas, el estado inicial de cada recibo y
  las propuestas del modelo. El SHA aportado por quien lanza la prueba
  debe proceder de la ejecución supervisada.

## Primera comparación

Con los artefactos originales en la raíz externa `L` y desde la fuente
limpia del evaluador, repetir esta llamada en el entorno del laboratorio.
Agregar `--verify` seguido de la huella devuelta para reconstruir el
informe completo sin sustituir el primero.

```sh
python -B tests-v2/voice_lab/transition_report.py "$L" tr1-report-paired-1 \
  --before rc40trks1 b2839c485b048f4b934fe8a1ecde9b9736f6a4c9 \
    b9f1a1195a83f2cb6c9820f6aa7613a679735282ebec0f9ebfd9076b3c4b895b \
  --after rc40trks2 d51740e9796c26cc137cefab8b578bce898c3198 \
    6f5c4bd211c154d021f180bc0d008b26dbde22ead072ff504b03f260e2b49653
```

El informe `nexa-tr1-report-v1` conserva las [48 fichas](TRANSITION_SCORE.md)
y los [contrastes por señal](TRANSITION_DIFF.md). La evaluación vuelve
a verificar insumos y fuente antes de publicar fuera del repositorio.
Cada hipótesis debe compararse conservando ambos estados de Cosmos, las
órdenes ya satisfechas y los controles. Un cambio tras una llamada que
carece de confirmación es un riesgo. Informar por separado los envíos,
los aciertos completos y los cambios observados de la casa simulada.
Las 48 fichas reutilizan las mismas 216 señales. No se debe sumar su
población ni interpretar una decisión favorable como permiso de producción.
