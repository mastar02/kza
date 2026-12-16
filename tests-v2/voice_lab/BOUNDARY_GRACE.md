# EA2-F · Segunda parte tras un cierre temprano

## Prerregistro del 16 de diciembre de 2026 UTC

**Propuesta experimental descartable.** Base B de [EA2](BOUNDARY.md)
en `527afb00e399eb753fbf8180db1dcee873be58a7`. Solo se ensayará en una
revisión aislada con la característica `voice-lab`. Al terminar se
vuelve a B. No se añaden opciones de ejecución.

Se conocen resultados previos del mismo banco sintético. Con D y E se
ensancharon más de 1.200 recortes por brazo para recuperar 15 y 36
pedidos, con 92 y 110 controles adicionales con cola silenciosa,
respectivamente. En B, 133 de 148 pedidos dentro del tope que quedaron
sin una entrega completa y silenciosa cerraron entre 1.000 y 1.199 ms.
Son antecedentes exploratorios. No sirven como validación independiente.

Hipótesis F. Una parte de esos cierres tempranos es compatible con una
pausa después del vocativo. Si se demora solo esa decisión, podría
entrar la segunda parte sin alargar también los cierres posteriores.
La misma pausa podría separar dos intervenciones. No se presupone que
las voces sean de una sola persona ni que el segundo tramo sea un pedido.

## Regla única

Aplicar a cada instancia de `PostWakeEndpoint` con `lab_settle` igual a
cero, incluida la sonda subordinada cuando use el mismo cierre ordinario.
Excluir los ensayos de esperas fijas. No cambiar detección, VAD, cola,
arbitraje, permisos, publicación ni las condiciones que seleccionan una vía.

1. Procesar cada cuadro como B. Debe haberse alcanzado la rama ordinaria
   de `Complete`, con la evidencia de voz existente, su duración mínima,
   el silencio requerido y sin interrupción. Si el audio transcurrido
   desde el pulso está en [1.000, 1.120] ms, inclusive, registrar una
   única prórroga en esa instancia. A 80 ms son los cuadros completos
   13 y 14. Un cierre a 1.121 ms o más sin prórroga previa no cambia.
2. Durante la prórroga, diferir solo ese cierre ordinario hasta que se
   hayan consumido 1.600 ms de audio desde el pulso original. No sumar
   1.600 ms a la decisión ni reiniciar ningún reloj. Seguir evaluando
   cada trama. Una adaptación de ganancia que recalcula evidencia no
   puede volver a iniciar el margen ni duplicar las muestras.
3. A partir de 1.600 ms cerrar únicamente si se mantienen las condiciones
   normales del cuadro actual. La voz puede haber vuelto. Ni el tiempo
   de pared, ni una discontinuidad, ni el propio margen prueban silencio.
   Conservar las salidas por interrupción, ausencia de habla, prefijo sin
   voz posterior, fuente detenida y tope de cinco segundos. El tope
   incompleto nunca se transforma en una entrega.

## Controles previos al barrido

Probar ambos extremos inclusivos, un cierre posterior intacto, la vuelta
tras 960 ms sin voz y la vuelta justo al final del margen. Comprobar que
ninguna serie de silencios, reajustes de nivel o nuevas voces compra una
segunda prórroga. Probar el mínimo de voz y su evidencia por separado,
el prefijo solo, los ensayos de espera fija, la interrupción durante el
inicio tardío, los huecos de captura y el último cuadro parcial al tope.
Un endpoint nuevo debe comenzar sin deuda del anterior.

Conservar las expectativas originales en las pruebas. En `voice-lab`
se prevén dos divergencias de cierre ordinario con voz en el prefijo
y algo de voz posterior. `preroll_voiced_completes_fast_continuous_commands`
espera completar su segundo caso a los 1.000 ms.
`short_wake_tail_needs_preroll_and_does_not_arm_settling` espera completar
a los 1.040 ms con espera fija cero. Fuera de `voice-lab` la ruta y los
resultados deben permanecer iguales.

```sh
cargo test -p nexa-audiod --lib --features voice-lab -- endpoint::grace_tests
cargo test -p nexa-audiod --lib -- endpoint::
```

## Comparación y veto

Repetir dos veces F sobre las 1.296 ondas selladas de EA2. Exigir
resultados idénticos entre réplicas, la misma entrada, pulso, serie de
VAD y orden que en B. Mantener el control sin pulso y la integridad de
la entrega. Por cada ID con entrega en B fuera de la ventana elegible
deben preservarse recorte, huella, corte y cola. Distinguir el cierre de
1.200 ms por prefijo solo y las ausencias de entrega. No elegir entre
réplicas ni contar dos veces las mismas ondas.

Comparar con B las ganancias y pérdidas de pedidos completos por pausa,
voz y perfil, con apagados aparte. Exigir ambos tramos, sin corte y con
cola `quiet`. Informar cada cambio de exposición en controles, incluso
parciales, y separar citas, negaciones, correcciones y rivales. Medir
el cambio pareado de extremo final en ms de audio con p50, p95, p99 y
máximo, por separado en los pedidos ya completos y los recuperados.
Distinguir ausencias, cierre anticipado, colas desconocidas y vetadas.
Cuantificar también cuántas ventanas cambian en total frente a D y E.

Contrastar las 1.204 ondas de EA1 en la vía habitual y con H90 contra
sus referencias B, sin mezclar vías. Una discrepancia de entrada,
duplicación, pérdida de pedido, regresión, efecto en controles o falta
de mejora en pedidos con pausa y en apagados veta F. Toda diferencia
requiere seguimiento de la decisión simulada antes de considerar otro
ensayo. El pulso artificial no evalúa reconocimiento del nombre. Ningún
resultado de este banco habilita una acción o un despliegue.
