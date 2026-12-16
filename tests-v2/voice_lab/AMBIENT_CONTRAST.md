# PC4-C · Qué queda del cruce continuo al repetir un recorte ambiental

**Protocolo del 16 de diciembre de 2026.** Se fija antes de implementar
el contraste o consultar resultados de PC4-A. Ensayo local de CPU sobre
audio sintético. No hay transcripción, dispositivo, acción, permiso nuevo
ni inferencia sobre voces reales. Un cruce de umbral es un indicio
acústico. Ningún recuento confirma la detección del nombre, la admisión
de una orden ni una recuperación doméstica.

## Insumos y población cerrada

Reproducir [PC3](PROBE_LINKS.md) sobre las 360 ondas de `rc27pairs1`,
720 posiciones de dos frases, 480 pedidos y 240 controles, con las cinco
separaciones originales. Conservar como clase propia los 30 apagados
locales. No intercambiar posiciones, combinar ondas ni usar las repeticiones
como personas independientes. Validar manifiesto, zonas, WAV, identidad
del PCM por cuadro, archivo completo `rc27flow1/scores.json` y registros
de `rc34rapace2`. Aplicar los sellos y toda la prueba de PC3, incluidos
RA1, los seguimientos y la enmienda sobre finales desconocidos. Los SHA-256
de cada JSONL y de su archivo asociado, en ese orden, son

```text
cur  dab99ea106468b7f8192b81315cd5b3f4142e09ba5dd5e7356aa885388529990  8256923a65357858783b74ae512271445aa9a2fd4e20dcbefa78a653aec6e97a
sub  4121a15f3c1a77f2546db184ab0f40e383d59e44c837b4a06a3c2526cf55a7c6  c5c736623bbbdcec4ce5336efd667e3939091dd129938d44e8ec1997d927ba8c
ra1  e380493770469c6e836bf308f939a138b55f947aed8ac7bccc06a70f4abc8bbc  6dad4826c87b3c0fe2e37169d40a8d9725feef24df6e650dff5073a41d399606
```

Exigir el inventario externo sellado de los 12 lotes PC4-A a 80 ms con
política `current`, la misma caché y la revisión y huella del ejecutable.
Cada lote contiene las 360 filas en orden. Solo hay observación en el
lote `índice // 30`. Exigir cobertura exactamente una vez, reloj propio
monótono y tiempo suficiente, claves cerradas, huellas, orden de entregas,
referencias de padre y geometría. Cada recorte debe coincidir de manera
única con bloques alineados de 1.280 muestras del WAV. Verificar SHA-256
de f32le tras dividir S16 por 32.768, y contar muestras de magnitud al
menos 32.441. Un insumo no válido, incompleto, cambiado o sin ubicación
verificable impide el informe entero, incluso fuera de los recortes de interés.

## Lecturas sobre el mismo intervalo

- Repetir cada entrega de tipo 2, incluso si luego queda excluida por la
  geometría. Usar el mecanismo de `quiet_floor` con los cuatro pesos de
  `wake_replay.py`, estado limpio, 30 cuadros previos y 10 finales de ceros.
  No modificar ganancia ni velocidad. Exigir igualdad exacta de ambos
  máximos y de su primera posición con `WakeReplay.evaluate`, incluido
  el silencio final. Un fallo de inferencia o paridad invalida el informe.
- Comparar únicamente las tramas reales del mismo intervalo `[inicio, fin)`
  con las puntuaciones continuas ya selladas. Usar primaria ≥ 0,40 y
  P12 ≥ 0,90 en f32, incluyendo empates. El banco de velocidades no vota.
  Informar por cabeza y toma primer cruce y máximo, coincidencias y
  diferencias de cruces, y cruces previos o posteriores al intervalo.
  Apartar el precalentamiento artificial y la cola artificial, incluso si
  allí aparece el máximo o el único cruce de la repetición.
- Conservar los cruces de los primeros 32 cuadros de cada **onda** aparte
  del intervalo medido en PC3. Distinguir también los primeros 32 cuadros
  reales desde el inicio de la **toma** para estudiar el reinicio. No
  borrar ese inicio de la comparación directa. No rellenar márgenes con
  ceros. Separar por zona cruces anteriores, interiores completos, de borde
  y posteriores al final hablado pero todavía dentro de la toma. El corte
  de un solo sample impide atribuir un cuadro al interior.

## Escalones de contraste

1. Por posición contar contactos ambientales ausentes, parciales, mixtos,
   íntegros y múltiples. No reconstruir una frase juntando cortes. Conservar
   también contactos de otros tipos, duplicados, controles y entregas al
   drenar después del cierre. No ubicar por intuición un fallo sin tiempo.
   Desglosar aparte descartes, ausencia de voz, incompletos, bloqueo de
   guarda y atraso de al menos un período a escala de onda.
2. Para ser elegible exigir una sola entrega ambiental que contenga toda
   la zona y no toque la otra, antes del cierre, sin continuación, corte al
   inicio, ambigüedad, padre, saturación ni llegada al límite de 150 cuadros.
   Apartar las que llegan al final del WAV. Los campos nulos de interrupción
   y límite no prueban ausencia de interrupción. Mantener los cruces de
   tomas excluidas separados. Una zona sin toma elegible no suma un acierto.
3. Sobre cada zona elegible distinguir cruce frío y continuo interiores por
   cabeza, cruce en el mismo cuadro, P12 sola en el cuadro y P12 exclusiva
   en toda la parte real de la toma. Para el escalón estricto exigir que
   el primer cruce P12 de la toma sea el mismo cuadro interior en ambas
   vías, fuera del calentamiento de PC3 y sin primaria en la toma. Exigir
   en ambas el grupo P12 exclusivo completo de PC3, íntegro en esa posición
   con 12 cuadros medidos sin cruces a cada lado dentro de la toma. Ningún
   cruce tardío rescata uno anterior. Señalar por separado veto previo de
   primaria o banco y contacto posterior al final hablado.
4. Cruzar los escalones con las adiciones, resultados estrictos y vínculos
   técnicos de PC3. Exigir geometría comparable y cero contactos técnicos
   de ambas vías de PC3, incluidos seguimientos, y cero contactos no
   ambientales de PC4-A para marcar una posición adicional posible. Informar
   aparte la intersección estricta sin alertas de onda. Aplicar el mismo
   criterio a controles y pedidos. Son corridas distintas con cadencia
   simulada. No atribuir causalidad ni suponer que la toma se habría
   publicado a tiempo. Informar cobertura y exclusiones aun si no queda
   ninguna oportunidad estricta. No ajustar fórmulas ni umbrales.

## Reproducción

Desde una revisión limpia, con `$L/assets` fuera de Git y en el directorio
de lotes de PC4-A, registrar `commit` y `binary.sha256` como huellas
hexadecimales de 40 y 64 dígitos respectivamente con un salto final.
Generar allí el inventario y guardar su SHA-256 independientemente.

```sh
sha256sum {00..11}.jsonl{,.cache.json} commit binary.sha256 > output.pins
sha256sum output.pins
```

Desde la raíz de KZA con la misma revisión y entorno local

```sh
python -B tests-v2/voice_lab/ambient_contrast.py "$L" "$LOTES" "$SHA" pc4c-run1
python -B tests-v2/voice_lab/ambient_contrast.py "$L" "$LOTES" "$SHA" pc4c-run1 --verify "$REPORT_SHA"
```

Conservar huellas de archivos, modelos y protocolos, versiones, geometría,
contadores y categorías por onda y zona. No guardar muestras, series,
textos ni rutas privadas. Revalidar los insumos antes de publicar sin
sobrescribir. Verificar reproduciendo el informe completo en CPU.
