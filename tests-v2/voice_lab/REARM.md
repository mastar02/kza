# RA1 · Segundo intento de la sonda P12 tras silencio comprobado

## Prerregistro experimental del 16 de diciembre de 2026

Base `de4aa9da60bf50c5e7b5144c6caf3f03e781fd45`. Hipótesis propuesta para
laboratorio. La sonda subordinada actual consume su única oportunidad por
onda al recibir un veto, fallar un intento o entregar una captura. En otra
frase suficientemente separada podría haber un pico P12 independiente.
Medir su contribución marginal sin cambiar el camino habitual ni sus relojes.
Mantener la sonda de una oportunidad como control. Sin PC1, micrófonos,
audios privados, entrenamiento, acciones, permisos nuevos ni despliegue.

### Regla cerrada

1. Al inicio se conserva la oportunidad subordinada. Tras agotarla se admite
   **a lo sumo un rearme** en toda la onda. Exigir evidencia previa de dos
   cuadros seguidos de voz, VAD ≥ 0,35 y RMS ≥ 0,002. El detector no lee
   etiquetas, guiones, posiciones de los cuerpos ni resultados del verificador.
2. Sólo después de detenerse o entregar, reunir 24 cuadros completos y
   consecutivos de 80 ms. Cada uno exige VAD < 0,20, RMS positivo y menor
   de 0,002, P12 < 0,55, banco < 0,55, primaria < 0,40 y guard normal.
   El silencio digital, la voz, un pico o la ocupación reinician la cuenta.
   La cola posterior de la captura anterior no se acredita como espera.
3. No acumular con primaria, reserva, seguimiento, reproducción, eco,
   interrupción o vía habitual provisional o pendiente. Esperar también la
   liberación del trabajo ya enviado a verificar o publicar, incluso cuando
   se haya revocado su permiso. El veto habitual sigue cancelando la sonda
   y su permiso al instante. Un salto, una marca ausente o incoherente,
   puntuaciones inválidas, pérdida, congelamiento señalado o cambio de demanda
   deshabilitan el ensayo para el resto del flujo.
4. Al comenzar el cuadro siguiente verificar los 24 cuadros reales de historia
   quieta, orden y reloj, disponibilidad, guard y ausencia de competencia con
   la prueba de arbitraje para ese prefijo. Rehabilitar una sonda vacía.
   Sin copiar PCM anterior, reenviar un intento, acortar el seguimiento ni
   consumir la historia de la primaria. Nada de la primera voz puede formar
   parte del nuevo prefijo. Hay que volver a cruzar P12 ≥ 0,90 con voz nueva.
   Se mantienen la espera de 3 a 10 cuadros, inicio independiente, ausencia
   de corte, arbitraje, veto, endpoint, cola quieta posterior de 24 cuadros,
   publicación opcional, verificación en vivo y cancelación por prioridad.
   Un intento fallido tras el rearme lo agota. Una pausa larga dentro de
   una misma frase puede parecer dos episodios acústicos. La regla no prueba
   que haya dos intenciones.

### Evidencia y rechazo

Usar sólo las cachés H90 verificadas de [FLOW_PAIRS.md](FLOW_PAIRS.md) y
[GUARD_PRESSURE.md](GUARD_PRESSURE.md). Fijar SHA-256 de manifiesto, ondas,
caché y cabezas con el lector nativo y exigir los siguientes archivos.

| Banco | Ondas | SHA-256 de la caché de inferencia |
| --- | ---: | --- |
| flow-pairs | 360 | `5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c` |
| tune | 348 | `bf04c1b58835283fb2e5898f8bc898c0ccdd9272b1a77201f1fec11ed5126246` |
| guard | 576 | `dc7d95751a90c2ec4ee28b3bcbff9c751c9d19cb7e176b9dd4019f89a15d5dde` |
| holdout | 280 | `567af3f06d781237a154c8f6a3d89c8718750ca1711eb3655fa6dffa7cff55ae` |

Por banco y cadencia comparar habitual, subordinada anterior y RA1 sobre
idénticos archivos. Conservar por separado ráfaga y cadencia de 80 ms.
El tiempo real sigue rigiendo el arbitraje, Parakeet y la ventana de
seguimiento de 12 s, más larga que el mayor hueco del banco. Una ráfaga
puede terminar con el primer permiso aún ocupado. Un resultado sin rearme
informa sobre disponibilidad de oportunidades bajo esa cadencia.

Revisar las huellas externas de JSONL e informes, orden, ID, cuadros,
trazas y conservación exacta en orden de cada recorte anterior salvo
`shadow_ms`, según [BRIDGE_PROOF.md](BRIDGE_PROOF.md). Exigir que cada
aporte corresponda a un rearme y nueva entrada a cola, secundaria verificada
sin corte, permiso vigente y cola quieta. Contar intentos sin publicación
aparte. En los pares usar la geometría de [FLOW_PAIRS.md](FLOW_PAIRS.md),
incluyendo contactos parciales, mezclas, duplicados y seguimientos cuando
se registren. Desglosar por posición y margen de 320, 640, 1920, 3200 y
7680 ms. En las 1204 aisladas exigir igualdad de recortes. Rechazar nuevas
exposiciones de controles, mezclas, duplicados, pérdidas o cambios de
recortes y entregas sin justificar. Exigir además una ganancia de pedidos
segundos íntegros únicos frente a ambas referencias para seguir estudiando.
Los cinco márgenes de cada par son dependientes y estos conjuntos ya se
observaron. Ningún resultado prueba autorización, ejecución ni seguridad
de uso doméstico. Los validadores anteriores reconocen políticas cerradas,
por lo que no se debe presentar RA1 como la subordinada de referencia.

### Reproducción en Linux

Preparar el entorno limpio y `run_synthetic_capture` de
[INFERENCE_CACHE.md](INFERENCE_CACHE.md) con `hardware,voice-lab`,
`NEXA_LAB_BANK` del banco correspondiente y salida privada nueva fuera
de Git. En los pares se puede fijar `NEXA_LAB_FOLLOW_REPORT=1` y para
la pasada a ritmo real `NEXA_LAB_PACED=1` en las tres condiciones.
Dejar sin definir escritura, demoras, guard sembrado y cualquier otra
variante. Guardar commit, opciones, resultados y huellas de ambas salidas.

```sh
export NEXA_LAB_CACHE_READ="$CACHE" NEXA_LAB_THRESHOLD=0.40
unset NEXA_LAB_PROBE NEXA_LAB_PROBE_MIN NEXA_LAB_PROBE_REARM
unset NEXA_LAB_PROBE_SUBORDINATE NEXA_LAB_CACHE_WRITE
( export NEXA_LAB_CAPTURE="$D/ordinary.jsonl"; run_synthetic_capture )
export NEXA_LAB_PROBE="$NEXA_LAB_MODELS/wakeword/probe-12.onnx"
export NEXA_LAB_PROBE_MIN=0.90 NEXA_LAB_PROBE_SUBORDINATE=1
( export NEXA_LAB_CAPTURE="$D/subordinate.jsonl"; run_synthetic_capture )
( export NEXA_LAB_CAPTURE="$D/ra1.jsonl" NEXA_LAB_PROBE_REARM=1
  run_synthetic_capture )
```

Sólo RA1 añade `policy.probe_rearm="ra1"` a `probe_subordinate=true` en
`<captura>.cache.json`. En ese mismo informe, `probe_rearm_report` con
`schema="nexa-synthetic-rearm-v1"` y `cases` en orden de manifiesto registra
`id`, `armed` y `enqueued`. Son los índices de cuadro desde uno del primer
cuadro rehabilitado y del envío efectivo tras el rearme, o `null` cuando
no se alcanzan. Una entrada a cola puede ser vetada más tarde. El JSONL y
las políticas sin la opción conservan su formato.
