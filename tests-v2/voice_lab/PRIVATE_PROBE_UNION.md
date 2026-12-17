# PC8 · Intervalo común de entrega y final de voz

Estado propuesto. Prerregistro sobre `be63d61d`. Sólo Rust `cfg(test)`.
Una sala artificial, reloj Tokio detenido, identificadores inventados y
estados escalares. Sin audio, motores, permisos, solicitudes a servicios
ni cambios de captura. Se estudia `queue: Option<bool>` de
[PC5-V](PRIVATE_PROBE_VETO.md), por separado de sus demás vetos.

## Instante y alcance

En [PC6](PRIVATE_PROBE_QUEUE.md) la marca de entrega dura hasta que
termina el último propietario. En [PC7](PRIVATE_PROBE_TAILS.md) la del
registro real dura desde un alta aceptada hasta el veredicto. No contar
la respuesta retenida, el lector o una segunda alta rechazada como otra
tarea. La unidad es el intervalo cerrado entre dos lecturas de la palabra
atómica de entrega en una misma fuente. Incluye las altas y bajas ocultas
entre lecturas. Un alta posterior al corte pertenece al intervalo siguiente.

Hipótesis. Consultar primero PC7 y después PC6 deja sin medir parte del
intervalo de PC7. Puede correr una tarea completa en ese hueco. Probar
también el orden contrario con la entrega en el hueco y el último sondeo
como límite. Un veto en el intervalo siguiente no repara el anterior.

## Contraste

Usar la lectura de PC6 dentro del reloj inyectable de `Meter::observe`
de PC7. PC7 muestrea su palabra antes y después del corte, valida
vencimientos con un instante tomado al final y vigila los canales de
captura y cierre. La palabra conserva las altas aun si se reutiliza
una plaza. Un alta o cierre de final de voz entre ambas comprobaciones
impide certificar el corte. Hacer una primera lectura conjunta que sólo
sincroniza los dos historiales. A partir de ella unir los dos intervalos
con OR si son válidos y exigir continuidad de ambas fuentes. Ninguna
ausencia se interpreta como libre, ni siquiera junto a un veto conocido.
La pérdida de prueba termina la observación, sin reintento ni rearme.

1. Enumerar las 90 ordenaciones de dos entregas distinguibles y una
   observación de final de voz, cada una con un inicio y un fin en ese
   orden. Para el final usar `Monitor::begin` y los 24 cuadros de Quiet.
   Una serie de 24 llamadas representa un fin lógico. Se exploran
   intercalaciones de estados, no su frecuencia ni su duración física.
2. En cada orden colocar cuatro lecturas en las siete fronteras de los
   seis sucesos, permitiendo posiciones iguales. De izquierda a derecha,
   PC7 secuencial, apertura de PC7 conjunta, corte de ambas lecturas de
   PC6 sin mutación entre ellas, cierre de PC7 conjunta. Son 210
   posiciones por orden, 18.900 cronologías. Observar además otro
   intervalo hasta el fin de los seis sucesos y uno vacío. Contrastar
   los 56.700 intervalos con un oráculo independiente de propietarios
   vivos al comienzo y de altas posteriores hasta el corte inclusive.
3. Separar libres falsos, ocupados falsos, acuerdos y abstenciones para
   ambos métodos. Registrar cuántas abstenciones provienen del propio
   corte disputado y cuántas de haber perdido el testigo antes. Exigir
   algún falso libre secuencial, cero falsos libres u ocupados del
   compuesto, acuerdo exacto y cobertura íntegra sin cambio de PC7
   dentro de la lectura. Ante esos cambios exigir tres abstenciones
   por cronología, sin atribuir acierto a las abstenciones.
4. Controles separados de alta cancelada, vida de la última tarea, canal
   consumido, cancelación de entrega, cierre de observación y reversión de
   estado al mismo valor, reemplazo, cambio de concesión o de cola,
   discontinuidad y caducidad. Exigir bloqueo persistente ante pérdida de
   certeza, incluso en mitad del sondeo. Probar que el cierre conocido
   permite volver a libre tras un intervalo completo y que el último
   sondeo no promete cobertura futura.

Descartar si falla cualquiera de estos controles o si el lector requiere
esperas, bloqueos adicionales o conservar la cronología. El alta inicial
usa los mecanismos de laboratorio de PC7. Las mutaciones corren en los
ganchos del simulador. No se mide contención ni carga física. PC6 aún
precisa instrumentar cada propietario real desde antes de su admisión y
PC7 cada instancia desde su creación para aspirar a medir el servicio.
Una prueba favorable aquí no proporciona esa cobertura, no estima el
estado de Brain y no habilita la sonda ni autoriza acciones.

Desde la raíz, `cargo test --locked -p nexa-audiod --lib runtime::probe_queue::union:: -- --nocapture`.
