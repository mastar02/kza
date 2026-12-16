# RW10 · Una sola comparación pendiente en CPU

**Propuesta experimental** sobre `caa27b5f`. En [RW9](REVIEW_AMBIENT_ONLY.md)
dos pares de ráfagas empeoraron el p95 de señal en cocina. La hipótesis es
que preservar la comparación ambiental mientras hay otras por despachar
cambia el orden posterior de las pruebas de señal. No se ajustan parámetros
en función de una sala, del coste de inferencia o del calendario.

## Única intervención

A usa el consumidor habitual, incluida la interrupción por purga de RW8.
B exige **todas** las condiciones de RW9 y una restricción adicional.
Antes de guardar, la comparación ambiental en marcha debe ser la única
comparación CPU pendiente en todo el archivo. Cualquier otra en estado
`Ready` veta la excepción, aun si está esperando su transcripción, si venció
un intento o si aún no puede despacharse. Una comparación con resolución
terminal, satisfactoria o fallida, ya no está pendiente.

Tras insertar bajo el mismo bloqueo, comprobar otra vez. Sólo se admite como
nueva pendiente la última fila, con el índice recién asignado y la comparación
inicial aún sin despachar. Una segunda llegada, incluso en el mismo instante,
debe encontrar la primera como presión previa. RW7 conserva el recuento exacto
de filas y RW9 verifica origen, sesión, cierre, cuotas, plazos y trabajo de
pedidos. Las pruebas de señal ambientales por sí solas no consumen CPU de
comparación. Su demora se vigila por sala. No se altera la selección de
trabajos ni se reserva un turno adicional.

Se conservan la última actividad, el despertar, el presupuesto y las
interrupciones por solicitud viva, pausa, borrado, expulsión, cierre y
caducidad. Sólo código de prueba con reloj virtual, sin modelos, dispositivos,
audio doméstico, permisos nuevos ni decisiones de casa.

## Controles y calendario

* Repetir los testigos de RW9 con esta restricción, incluidos ambos lados
  de una llegada viva, caducidad al insertar o consultar y despertar desde
  reposo. Comprobar presión antes y después del guardado, incluso sobre
  otra sala, una segunda llegada simultánea y un reintento. Verificar que
  el cierre impide el aplazamiento.
* Conservar exactamente los 44 pares originales y los ocho mixtos de RW9
  en dos informes separados. Se mantienen entradas, salas, cronologías,
  alternancia, cuatro combinaciones de costes, desempate, ocupación residual,
  corte y drenaje. Por cada par se comparan A y B sobre las mismas llegadas.
* Añadir cuatro pares de control `duets`, con los mismos cuatro costes.
  Cuatro ciclos de 96 s, 24 conversaciones en total. En cada ciclo llegan dos
  separadas a 0 y 8 s, luego dos simultáneas a 40 s y dos más a 49 s. Sala
  `(índice global + ciclo) % 4` con el orden de RW3. Corte a los 384 s y
  600 s de drenaje. El primer par ofrece una oportunidad aislada. La ráfaga
  posterior acumula presión de otras salas. No se reinicia el consumidor.

## Criterios

Usar las métricas y vetos **por par** de RW9 sin compensar regresiones.
Rechazar por divergencia de entradas, interrupción ausente ante purga, drenaje
incompleto, finalización perdida, aumento de descartes o cancelaciones por
propósito, mayor p95 por sala de CPU o señal, más de seis inicios GPU o más
de 2.250 ms GPU reservados en cinco segundos. Si no hubo excepciones, exigir
la misma trayectoria de trabajos y desenlaces en A y B.

Exigir menos cancelaciones CPU en el conjunto original de 52 pares y en los
56, sin atribuir al control la ganancia del conjunto original. Declarar por
bloque si hubo oportunidades y si hubo ganancia. Un bloque sin oportunidades
se declara sin ganancia y no veta por sí solo el resultado global. Conservar
el veredicto aislado de RW9 como referencia, sin modificar aquel ensayo.
Un veto o un empate global detienen esta hipótesis. El éxito de una simulación
no prueba capacidad en producción ni habilita una promoción.

```sh
cargo test --offline --locked -p nexa-brain --lib rw10 -- --include-ignored --nocapture --test-threads=1
```

El prefijo `RW10=` contiene sólo agregados sintéticos.
