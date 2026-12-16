# PC6-Q · Trabajo pendiente durante un cuadro de revisión

Estado propuesto. Prerregistro sobre `6b592b4d`. Sólo pruebas Rust locales
`cfg(test)` con señales de estado inventadas, sin PCM, motores ni llamada a
servicios. Se estudia el campo `queue: Option<bool>` de
[PC5-V](PRIVATE_PROBE_VETO.md). No se observa P12 ni se altera su admisión.

## Qué contar

La unidad es una sala y el intervalo **entre dos observaciones consecutivas**
del procesador. Libre exige que ninguna entrega ni observación posterior de
voz estuviera pendiente en todo ese intervalo. Se incluye trabajo en el primer
extremo y trabajo que empieza y termina entre lecturas. El último extremo es
la lectura atómica, sin promesa de lo que suceda después. El límite de entrega
es el retorno de la publicación de audiod. No se conoce el estado posterior
en Brain. Captura abierta, reserva, interrupción y activaciones son otros
vetos de PC5-V. La conversación ambiental queda fuera de esta cola.

Las referencias pertenecen a `crates/nexa-audiod/src` en la base indicada.

- `runtime.rs:648-650,734-769,3095-3158`. Canal Tokio de una plaza. Después
  de recibir, el publicador puede conservar una pieza prioritaria, esperar
  el verificador o cancelar una secundaria. Compartir tarea con el productor
  no impide intercalados durante las esperas.
- `runtime.rs:2472,2578,2645,2858,3060`. Empezar antes del envío opcional o
  bloqueante. Acompañar el trabajo, incluso en rechazo, cola llena, cierre
  o cancelación. La primera ruta es sólo de laboratorio.
- `runtime.rs:426-498,3207-3273`. La tarea bloqueante puede sobrevivir a
  quien aguardaba la resolución. Conservar la marca con su propietario real
  hasta el descarte o la publicación. RA1 ya observa vida de la grabación
  (`runtime/lab_probe/rearm.rs:53-62`), sin acreditar todo el intervalo.
- `runtime.rs:2348,2617,2632,2856,3056` y `command_tail.rs:37-68,151-189,202-240`.
  La observación posterior empieza por separado, también en una reserva o
  antes de un envío fallido. Sólo termina con veredicto o pérdida de certeza.
  Quiet requiere 24 cuadros. Continued puede llegar antes. Un resultado
  conservado 8 s ya no constituye trabajo pendiente.

## Contraste y criterios previos

Comparar espacio libre en el canal con una marca de vida por tarea y otra
por observación de voz. Contar propietarios y altas en una sola palabra
atómica por sala, con fallo cerrado ante desborde. Registrar altas aunque
vuelvan a cero antes de observar. Exigir identidad no reutilizable de fuente
y concesión, validez en los límites y numeración continua. Una revisión
nueva no pone a cero el trabajo previo. La señal de validez sintética
representa los controles de autorización y relojes de PC5-V, sin sustituirlos.

1. Canal real de una plaza y registro real de colas de voz con reloj
   pausado. Comparar durante envío, al recibir, antes de publicar y a los
   23 cuadros. Exigir al menos un falso libre de capacidad, ninguno del
   testigo y vuelta a libre tras un intervalo íntegro sin trabajo.
2. Envío lleno, fallido, cancelado y cerrado, relevo prioritario, espera
   cancelada de trabajador bloqueante y final independiente de voz. Incluir
   voz continuada y final silencioso. Una pieza no liquida a otra.
3. Enumerar las 90 ordenaciones legales de alta y baja de tres propietarios.
   Contrastar con un oráculo de vida explícito, también ocultando transiciones
   consecutivas. Exigir coincidencia en todos los intervalos íntegros.
4. Hueco, revocación, sustitución, permiso ausente, resultado de voz
   indeterminado, cancelación sin veredicto y desborde deben impedir acreditar
   libre. Una renovación o baja tardía no puede reparar retroactivamente una
   observación perdida. Probar reemplazo incluso con los mismos números.

Cualquier falso libre descarta el testigo. Una duda en un tramo íntegro o
un veto permanente tras un cierre demostrado tampoco satisface el ensayo.
Las pruebas fijan un límite de viabilidad. La API de `CommandTails` permite
esperar por una identidad conocida, sin enumerar pendientes ni confirmar la
inserción en `begin`. Se ensaya ese enlace con identidades sintéticas. Sin
cobertura de **todas** las altas desde antes del primer trabajo y de la
propiedad tras cancelar, la medición en el servicio seguiría siendo
desconocida. No se propone abrir ventanas, inferir intención ni otorgar
permisos.
