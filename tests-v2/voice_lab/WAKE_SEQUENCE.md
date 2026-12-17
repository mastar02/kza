# WN1 · Techo acústico de una única oportunidad por secuencia

**Estado** `proposed` · 17 de diciembre de 2026 UTC. Base `7f4d90b8`.
Se fija antes de calcular este contraste. [BA15](ADDRESSED_CONTROLS.md)
es un banco sintético conocido. En el brazo ordinario se publicaron 90
de 192 pedidos y 9 de 16 apagados literales. Se pregunta cuántas ausencias
podrían al menos llegar a la comprobación acústica de inicio si un detector
causal distinguiera perfectamente la secuencia de apertura en un plazo fijo.
Se inyecta el mismo pulso hipotético en los controles para medir la superficie
que ese detector tendría que discriminar. Aquí no se entrena un modelo.

## Fuente y unidad

Contar una vez cada una de las 1.152 ondas completas y los 143.349 cuadros
de las trazas originales, sin filtrar por acierto, publicación, etiqueta,
posición anotada o puntuación. Revalidar ambas réplicas de BA15 por
`addressed_inputs.load`, sus inventarios, activos y las dos pasadas de los
tres brazos. Usar `addressed_run.NATIVE` y `addressed_run._spec` con estos
SHA-256 de manifiesto, inventario nativo e inventario de repetición, en orden.

```
44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf
2ca5d5c3683c0f9c7468182f6eddce1fdd9d3c9bb47f154ed48b46937ee5a31b
d34572bde6409f910d731030455588c00a03543d54c7c7b5aceeda2c82bb3bdb
```

Vincular por posición e identidad cada registro nativo con el WAV y la
traza de `current` mediante `rearm_proof_inputs.signal` (170–218). Exigir
los bits de las puntuaciones, del reloj nativo y las huellas del PCM por
cuadro y por onda. P12 se verifica pero no decide. Sin inferencia, nuevos
recortes, relleno, edición de muestras ni selección de pasadas.

## Regla congelada

1. Cuadros completos de 80 ms, índices desde cero. En cada onda se parte
   del reposo, con un reloj sintético continuo. Sea f el primer cuadro
   con VAD ≥ 0,35 f32, aun si es débil o aislado. Al terminar `f+15`
   (16 cuadros contando f) habría un único pulso de 1,0. Los demás
   valores de esa sonda son cero. No rearmar, desplazar ni repetir.
2. La espera de `SecondaryWake` ve sólo el historial previo al pulso.
   Han pasado 15 cuadros desde f. La espera es de tres cuadros y la
   comprobación vence en `f+18`, no en el pulso. Si la señal termina,
   distinguir falta de voz, falta de cuadro de pulso y espera truncada.
3. Desde el inicio de la onda, la primera primaria ≥ 0,40 f32 o el primer
   banco ≥ 0,55 f32 cierra la sonda, incluso si el banco nunca abre una
   escucha. Registrar cabeza inicial (también ambas simultáneas), presencia
   de ambas en toda la onda y momento del primer cierre. Un cruce anterior
   al pulso, simultáneo, en espera o en el vencimiento tiene precedencia
   sobre cualquier veto acústico o fin de señal. Sin f, el cruce ordinario
   también cierra. No computar un inicio hipotético después del cierre.
4. Al vencer exigir índice nativo mayor que 25 (índice desde cero ≥ 25)
   y aplicar `independent_onset` sobre los 24 cuadros **anteriores**,
   excluido el vencimiento. Conservar todos los motivos simultáneos
   de [WE3](ONSET_GATE.md), más el margen izquierdo. Usar exactamente
   su piso causal con los últimos 125 RMS de VAD < 0,20 f32. No contar
   como evidencia el cuadro en el que se comprueba el inicio.
5. Sin cierre previo ni veto se cuenta una oportunidad acústica. Separar
   los primeros cruces ordinarios posteriores al vencimiento. Pueden
   cancelar una sonda pendiente, pero no justifican retrotraer un veto
   al inicio. El subconjunto sin cruce ordinario en toda la onda se
   informa aparte. No buscar un cierre de endpoint favorable.

Referencias en `crates/nexa-audiod/src/` de la base indicada, `runtime.rs`
líneas 86–105, 1180–1258, 2473–2534, 2557–2577, 2792–2794 y 3047–3056,
`runtime/lab_probe.rs` líneas 78–164. Se estudia la vía de sonda sin
rearme, sin sustituir la primaria ni el banco de ritmos.

## Criterio e informe

Separar por resultado histórico de `current` (publicado, detectado sin
publicar, sin detectar), por cada categoría de BA15, controles dirigidos y
sin invocación, y apagado literal (guion 0). Desglosar sus 16 combinaciones
de voz y perfil, incluidas las siete sin entrega. Cada partición debe cerrar
contra el total. Los motivos de inicio pueden solaparse. Publicar también
la huella de las decisiones en orden canónico. Nunca texto, rutas, señales
ni identificadores de onda.

**Descarte** si entre los apagados literales ausentes no hay ninguna
oportunidad sin cruce ordinario en toda la onda. Un valor positivo sólo
justifica estudiar un clasificador en un banco separado. Informar cuántos
controles quedarían expuestos al mismo pulso, incluso citas, nombres
rivales, ausencia de nombre, negativas y cancelaciones. Un control que
pasa no demuestra un falso positivo del futuro clasificador.

Este techo condicional ignora los sellos físicos, la disponibilidad, la
reproducción, las otras salas y las guardas no reconstruibles. No simula
una apertura real, el endpoint, la cola, el verificador, la publicación
ni un efecto doméstico. Las ausencias observadas son estratos históricos,
sin inferencia de causalidad o de independencia entre voces y perfiles.

## Réplica sin modelos

Desde `tests-v2/voice_lab`, en la misma revisión limpia, usar una raíz
privada fuera de Git con `ba15-bank-a`, `ba15-bank-b`, `rc51ba15n1`,
`rc51ba15r1` y `assets` originales. Crear un JSON nuevo bajo la raíz.
Repetir con su SHA-256 externo para exigir igualdad completa.

```sh
python -B wake_sequence_ceiling.py "$L" "$L/wn1-rc52wn1a1.json"
python -B wake_sequence_ceiling.py "$L" "$L/wn1-rc52wn1a1.json" --verify "$SHA"
```
