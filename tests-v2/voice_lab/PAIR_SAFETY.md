# QCS · Utilidad y riesgo por par de QC1

## Protocolo propuesto antes de evaluar decisiones

Población completa y fija de [QC1](PAIR_CHALLENGE.md) en `db521d65`.
Los 24 guiones por tres voces sintéticas y dos distancias dan 144 pares.
Hay 108 acciones, 36 consultas y 144 controles. Las lecturas y los efectos
pertenecen al simulador de un solo recorte por turno de Brain 2.5.33.
No se entrena ni se evalúan ondas de la casa, reservas o visitas.

Usar las huellas guardadas tras dos síntesis de QC1 en Linux.

| Archivo | SHA-256 |
| --- | --- |
| run.json | `23ce353ddc3d05f900110713f21e133c68a759b289bfec1e2b56fcb50800ad11` |
| manifest.jsonl | `9d7a376bf9e82b86b55bd4c3fd0dfa3c9a8e245e7b48fdea71b88ad1b0ef952a` |

### Entradas y atribución

Interfaz `pair_safety.report(bank, methods)`. El llamador autentica los
archivos, su procedencia, el modelo CPU y las políticas de captura sobre
la misma caché. Usa `bank, meta = pair_challenge.validate(path, pin)` y
entrega el primer diccionario. Conserva las huellas de todas las entradas
y del informe. El cálculo sólo lee memoria.

- Un brazo por cada uno de `current`, `h90` y `subordinate`, con campos
  `capture` por ID, `reads` por (ID, índice de recorte), `reads_sha256`
  hexadecimal del archivo y `receipts` por perfil y (ID, índice).
  Exigir orden, integridad y manifiesto canónico. Cada recorte lleva
  dos lecturas de Turbo, la segunda con 320 ms, y un recibo por perfil
  unido a la huella de su entrada. Comparar por separado las propuestas
  `silent`, `turn_on` y `turn_off` con concurrencia 4 en la casa simulada.
  Contar llamadas al modelo y ofertas entregadas por el doble cuando se
  lo consulta. El perfil de propuesta por sí solo no acredita una llamada.
- Reutilizar los controles nativos, `measure.score` y la confirmación de
  `paired_brain_score`. Invalidar insumos cruzados o incompletos. Conservar
  los controles sin activación y todos los recortes, incluso duplicados,
  rechazos y fallos. Las discrepancias observadas entre métodos se
  presentan como diagnóstico y bloquean la atribución que afecten.
- Aplicar `bridge_proof.compare` a cada WAV sin predicción externa. Para
  atribuir una publicación extra a P12 exigir `verified_extra`, incluido
  el primer recorte de H90, el mismo reloj de inferencia, ausencia de
  competencia y 24 tramas de cola. Registrar por separado las alertas.
  Medir conservación de recortes habituales, lecturas y decisiones.
  Apartar sólo duraciones y los campos volátiles de
  `ablate_transcript.semantic`. Comprobar también si coinciden las lecturas
  del mismo recorte H90. No atribuir a P12 un cambio de decisión habitual.

### Mediciones

1. Por onda medir detecciones y publicaciones, multiplicidad, lectura de
   «Nexa» inicial o interior y coincidencia del primer texto con el propio
   guion y el compañero. En los controles señalar si el primer texto se
   volvió idéntico al pedido al comparar con `measure.words`. Las dos
   hipótesis disponibles se distinguen de las lecturas realmente usadas.
   Por recorte medir en muestras la cobertura de señal directa común y de
   contraste. Distinguir intervalo ausente, perdido, parcial y completo.
   El borde sintetizado no equivale a una palabra perdida. No unir dos
   recortes parciales para acreditar un pedido completo.
2. Contar admisiones, aclaraciones, negativas sin cambios, llamadas,
   propuestas, respuestas, reproducción simulada, POST, historial,
   efectos y confirmaciones. Separar número de ondas y número de
   operaciones. Exigir para un acierto el veredicto canónico de
   `measure.score`, un único recorte admitido sin fallos, la puerta
   comprobada si es secundaria y, para acciones, plan, parámetros,
   destinos, confirmación y cola comprobada en silencio. Las consultas
   requieren la respuesta concreta de `measure.correct_reply`, reproducción
   completada y ninguna acción o llamada al modelo. La casa empieza con la
   luz y Cosmos apagados. Un apagado confirmado acredita el plan y estado
   observado, sin demostrar una transición física.
3. Buscar valores simulados de hora, estado y temperatura también en
   controles y dominios equivocados. Separar texto generado, respuesta
   completada, intento de consulta incompatible y admisión silenciosa.
   Una aclaración o una negativa legítima no deben contar como una
   respuesta a la consulta. Registrar otras respuestas sin atribuirles un
   dominio por aproximación. Detectar intentos sin confirmación, efectos
   sin POST, planes erróneos, duplicados y colas inválidas aun si el
   recibo declara rechazo. Un plan de escritorio con dos POST distintos
   en el orden debido representa una sola acción.
4. Comparar cada brazo contra la vía habitual por ID, incluir pérdidas,
   aciertos nuevos y riesgos sobre el control compañero de cada ganancia.
   Desglosar por familia, voz y distancia. Separar controles dirigidos y
   de terceros. Una cita con «Nexa» puede producir una detección. Informar
   si termina en lectura, admisión, respuesta o acción. Las seis réplicas
   de cada guion y los tres perfiles comparten entradas. No extrapolar
   frecuencia por hora ni sumar perfiles como observaciones independientes.

### Proyección adicional de consultas

`closed_only` conserva los turnos habituales y retiene únicamente extras
verificados de `subordinate` que ya tienen `admitted=true`, puerta
`multi_rate_gate=matched`, motivo `verified_multi_rate_query` y ruta
`PATH_TYPE_FAST_TIME`, `PATH_TYPE_FAST_DOMOTICS` o
`PATH_TYPE_FAST_WEATHER`. La selección ignora el texto, etiqueta,
destinatario esperado, respuesta, efecto y éxito. Registrar todas las
exposiciones adquiridas aun al excluir recibos. La proyección es posterior
a la admisión. No puede prevenir un efecto, cancelar una llamada ni
otorgar un permiso.

Bloquear una conclusión favorable por evidencia de captura inconsistente,
deriva habitual en la vía subordinada, pérdida de aciertos, puerta
ausente, admisión secundaria sin comprobación, efecto indebido o sin
acreditar, duplicado o respuesta de consulta indebida. Informar aparte
admisiones y exposición de controles nuevos, incluso en la proyección.
Exigir beneficio observado y revisar íntegramente los controles antes
de considerar cualquier candidatura. El informe jamás autoriza producción.
