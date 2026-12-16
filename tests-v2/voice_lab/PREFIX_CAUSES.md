# PX1 · Causas de la marca previa de voz

Protocolo propuesto el 16 de diciembre de 2026, antes del contraste sobre
`86dc7dad`. Sólo prueba unitaria de `nexa-audiod`. No cambia captura, vetos,
acciones, permisos ni presentación de la marca. Cada símbolo es una
decisión artificial de 80 ms. No hay muestras PCM ni transcripciones.

## Referencia temporal independiente

Conservar cronológicamente hasta 60 decisiones previas al cuadro actual.
Usar `#` para VAD de voz y RMS 0,002, `+` para voz justo por debajo,
`.` para ausencia de voz y `!` para ruido por encima del umbral sin VAD.
Audible requiere ambas condiciones. Separar los últimos 0 a 24 cuadros
retenidos del material anterior, sin rellenar observaciones desconocidas.
Contar el silencio al inicio del prefijo hasta la primera voz o el final
del prefijo. Examinar cronológicamente dos causas, que pueden coexistir.

1. **Continuidad**. En los once cuadros inmediatamente anteriores al
   recorte, la última racha consecutiva de voz suma al menos tres cuadros
   y dos audibles. Desde el final de esa racha hasta la primera voz
   retenida hay menos de ocho cuadros, contando ambos lados del límite.
2. **Cláusula anterior**. Hay cuatro decisiones de voz seguidas, todas
   fuera del recorte, con al menos tres audibles. Desde su extremo más
   reciente hasta la primera voz retenida hay menos de 32 cuadros.
   En la cola disputada se exige ese plazo desde la última de las
   decisiones **audibles** de los cuatro. Otra voz breve junto al corte
   no borra la cláusula. Mantener el caso de ambas causas por separado.

El camino ordinario requiere al menos un cuadro retenido. La cola
disputada puede vetar con cero. Al retirar un secundario entregado, la
historia ordinaria conserva sólo los cuadros posteriores al último del
segmento. Dentro de los últimos ocho cuadros **observados** de dicho
segmento buscar la primera decisión sin audibilidad. Si la sigue voz
antes del cierre, la cola disputada incluye lo posterior a esa decisión
y los cuadros más nuevos. Sin separación observada no hay evidencia de
una ráfaga nueva. Una historia de menos de ocho cuadros es una sonda
de contrato de la primitiva, no prueba que exista ese cierre real.

## Barrido fijado

- Doce patrones de voz, ruido y decaimiento. Por cada longitud retenida
  de 0 a 24 y separación de 0 a 35 cuadros recorrer todas las divisiones
  posibles del silencio entre ambos lados. Son 109.200 casos, comparando
  `clipped_speech` y `clipped_tail` por separado. Mostrar las causas del
  modelo para prefijos ordinarios en 7, 8, 31 y 32 cuadros.
- Las 6.561 colas ternarias de longitud ocho precedidas por cinco cuadros
  audibles. Retirar el secundario con 0, 1, 2, 7, 8, 9, 15, 24, 25, 30,
  31, 32, 33, 52, 53, 59, 60 o 72 cuadros posteriores. Rotar prefijo
  entre cero y el menor de 24 y los cuadros nuevos. Comparar por separado
  el veto ordinario y el disputado sobre 118.098 casos. Incluir el límite
  de memoria y la continuidad de voz posterior.
- Las 3.280 historias ternarias de 0 a 7 cuadros antes de retirar,
  seguidas sólo por silencio. Usar los pares (nuevos, retenidos)
  `(0,0) (1,1) (7,0) (8,0) (15,15) (24,0) (31,0) (32,0)`.
  Contar en 26.240 casos las diferencias frente a la exigencia de pausa
  realmente observada. Distinguir vetos adicionales y vetos ausentes.
  Mostrar un contraejemplo mínimo si aparece. No usar la discrepancia
  para retirar un veto. Corroborar por separado en el flujo real si
  podría llegar a emitirse un secundario con esa historia.
- Exigir concordancia exacta en historia suficiente. Aislar cualquier
  diferencia con historia insuficiente, sin extender la memoria de la
  referencia con ceros ni atribuirla automáticamente a producción.
  Conservar también ejemplos cortos, cambio de umbral, cola con
  decaimiento de VAD y ausencia de cuadros previos.

## Interpretación y reproducción

Los contadores describen esta grilla. No estiman frecuencia en la casa.
Una marca es compatible con una introducción audible ya ausente antes
de una orden conservada íntegra. La actividad binaria no indica si faltó
un verbo ni quién habló. La ausencia de marca tampoco certifica integridad.
El recorte retenido es una entrada controlada de esta prueba. La selección
real de ese recorte, los permisos de seguimiento, la aceptación del recibo
secundario y la vía LP3 de capturas consecutivas no se simulan aquí.

El siguiente comando incluye la salida agregada en Linux.

```sh
cargo test --offline --locked -p nexa-audiod --lib prefix_guard::causes:: \
  -- --nocapture --test-threads=1
```

Ejecutar también el filtro `prefix_guard::` para conservar los controles
previos. Repetir un fallo con el mismo filtro y los índices de su mensaje.
No ajustar el detector con estos ejemplos.

## Extensión de control de recibos

Tras el contraste principal, fijamos dos controles de la primitiva antes
de ejecutarlos. Se compara una limpieza completa posterior al cierre
con un recibo tardío del mismo cierre. Por cada secuencia ternaria de
0 a 7 cuadros conservados tras la limpieza se varían todos sus prefijos
posibles y 0, 1, 14, 60 o 72 cuadros ya descartados. Los 123.020 casos
deben preservar el veto ordinario y dejar vacía la cola del recibo viejo.

Si se acumulan dos recibos completos, se compara retirar sólo el más
reciente con retirar primero el anterior y luego el reciente. Se interponen
24 cuadros entre el primer cierre y un segundo disparo, con 13 cuadros
posteriores. El segundo cierre termina en cada una de las 6.561 colas
ternarias de ocho cuadros. Añadir 0, 7, 31, 52 o 53 cuadros de silencio y
conservar hasta 24. Los 32.805 resultados deben ser idénticos en ambas
rutas. Estos controles prueban la contabilidad por cuadros, sin ejecutar
arbitraje real ni afirmar que todas las secuencias superen el verificador.

## Resultado sintético y límites

Contraste local en Mac arm64 con `rustc --test` sobre el módulo de
`86dc7dad` y la longitud de prefijo tomada de `runtime.rs`. Se ejecutaron
las siete pruebas nuevas y las seis previas. Los 409.363 casos de barrido
se distribuyeron así.

| Serie | Casos | Diferencias con la referencia o el control |
| --- | ---: | ---: |
| Prefijos y pausas | 109.200 | 0 |
| Retiro de un cierre completo | 118.098 | 0 |
| Historia inicial menor de ocho cuadros | 26.240 | 1.043 vetos adicionales, 0 ausentes |
| Recibo anterior a la limpieza | 123.020 | 0 |
| Dos recibos acumulados | 32.805 | 0 |

En los prefijos ordinarios, a 560 ms de separación hubo 807 marcas sólo
por continuidad y 684 por ambas causas. A 640 ms hubo 752, todas por
cláusula. A 2.480 ms hubo 1.296 por cláusula y a 2.560 ms ninguna.
El número de divisiones posibles depende de la pausa. No comparar estas
cantidades como tasas. Tras retirar un cierre completo hubo 16.574 casos
con marca sólo disputada, 1.326 sólo ordinaria y 4.861 con ambas.

**Diferencia de API**. La prueba
`unobserved_startup_is_indistinguishable_from_an_observed_pause_in_the_api`
reproduce el mínimo. Al recibir sólo `###`, retirar con cero cuadros
posteriores y consultar `clipped_tail(0)`, se obtiene el mismo veto que
para `.....###`. La referencia exige una pausa observada y sólo marcaría
el segundo. En `prefix_guard.rs:43–60`, el número de cuadros disponibles
se limita por la capacidad aún representable en los 60 bits. Al arrancar,
una posición nunca observada puede parecer una pausa. La prueba conserva
el contraejemplo sin modificar la decisión actual.

**Alcance de la ruta**. En `runtime.rs:1190–1214,2835–2858,2957–2974`,
la vía secundaria normal requiere 24 cuadros previos y sigue incorporando
cuadros hasta el cierre. El mínimo de escucha de un segundo implica al
menos 13 cuadros posteriores al disparo (`endpoint.rs:7–10,299–312`).
La pérdida de captura limpia y cancela el provisional, y reproducción o
primario también lo vetan (`runtime.rs:2154–2177,2411–2422,2474–2487`).
El primario consume el recibo y limpia al abrir, aun si luego cede la
selección (`runtime.rs:2646,2718,2763,2805`). La entrega y el nuevo
reclamo tienen secciones síncronas en la misma tarea y sólo se registra
el cierre secundario publicado (`runtime.rs:734–737,3246–3263`).

Tras una limpieza, el índice de cuadro sigue avanzando
(`runtime.rs:1699–1704,1743–1749`). Para cualquier recibo anterior, los
cuadros posteriores calculados por `consume_before` en
`runtime.rs:1996–2006` cubren toda la historia aún observable. El barrido
no demuestra que el contraejemplo corto ocurra en captura. Tampoco permite
inferir que el verbo quedara fuera por ver una marca. El servicio une
ambos vetos en `runtime.rs:1484–1486,1524` y puede marcar también por LP3.
