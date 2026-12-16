# BA4-P · Descarte literal antes de publicar un aporte P12

Protocolo propuesto el 16 de diciembre de 2026 sobre `ce28ccce`. Se fija
antes de abrir los archivos de la campaña. El resultado es una proyección
sobre turnos sintéticos aislados y una casa simulada. No concede permiso de
captura, de publicación ni de ejecución.

## Hipótesis y población

¿Alcanza el texto de la verificación Parakeet que audiod ya tiene al
resolver la vía secundaria para evitar que llegue a Brain un control nuevo
sin perder ningún acierto de P12? El punto de evaluación estaría después de
la verificación y antes de `publish_for_demand` en `runtime.rs`. Se mide una
sola regla. El ensayo no vuelve a transcribir ni modifica audiod o Brain.

Conservar los insumos y pines de [BA3-R](P12_INCREMENT.md), incluidos
`rc41repair1`, `rc41sub1`, el informe BA2 y los comprobantes de Brain
`79ec300a`. Las dos vías son las mismas sobre los 1.204 WAV de ajuste,
controles y primera reserva. Mantener las 312 publicaciones ordinarias
intactas. Evaluar exclusivamente los 117 aportes con cero publicaciones
ordinarias y una publicación subordinada idéntica al primer recorte H90.
Hay 35 acciones, 22 consultas y 60 controles. La primera reserva ya fue
estudiada. No es una muestra independiente ni se abre la reserva ciega.

## Regla literal única

Aislar los aportes por ocupación de ambas capturas fijadas por SHA. Congelar
la decisión con el campo `shadow` de cada recorte antes de puntuar. El
selector recibe una cadena, sin WAV, Turbo, manifiesto, referencia, sala de
origen, perfil, resultado de la cola ni recibos. Exigir el texto completo,
con letras españolas, espacios ASCII y solo las marcas indicadas. Ignorar
mayúsculas y espacios exteriores o repetidos. Exigir la primera palabra
exacta «Nexa» seguida de coma opcional y espacio. Se aceptan tildes
omitidas en las formas de abajo. El nombre no admite variantes.

- Para conmutar, aceptar «prendé», «prendeme», «préndeme», «encendé»,
  «enciende», «encendeme», «encéndeme», «apagá», «apagame» o «apágame»
  seguidos de «la luz» o «las luces». Se admite un punto o admiración final,
  o signos de admiración pareados alrededor del cuerpo.
- Para consultar, aceptar «qué hora es», «qué hora tenemos», «qué horas
  son», «decime la hora», «dime la hora», «qué temperatura hace» o
  «cuántos grados hace» (estas dos últimas también con «afuera»), «cómo
  está la luz» o «cómo están las luces». Se admite punto o interrogación
  final, o signos de interrogación pareados alrededor del cuerpo.
- Solo las fórmulas de luz admiten un único complemento «del escritorio»,
  «del living», «del hall» o «de la cocina». Reconocer el complemento
  no comprueba que coincida con el lugar del pedido. El selector no asigna
  una sala ni infiere un efecto.
- Descartar todo lo demás, incluidas citas, negaciones, condicionales,
  preguntas de efecto, reformulaciones, compuestas y texto con marcas
  internas. Si el reconocedor ya perdió esas señales, este filtro no
  puede reconstruirlas.

## Contraste y límites

Validar por separado toda la procedencia de BA3-R con
`p12_increment_inputs.load`, incluida la comprobación de WAV y evidencia
acústica. Exigir la misma lista ordenada de aportes, identidad y firma de
cada recorte, texto no vacío y cero deriva habitual. Un insumo incompleto,
mutado o contradictorio invalida el cálculo. No publicar cifras parciales.

Por banco y en total contar una vez por WAV los controles y pedidos
verificados internamente, publicados y descartados. Separar publicaciones
de lecturas Turbo y comprobantes de la casa. Mantener visibles todas las
exposiciones observadas de P12, aun las que se habrían evitado. Por cada
perfil `silent`, `turn_off` y `turn_on` comparar la vía ordinaria, P12
completo y P12 filtrado, sin sumar perfiles. Aplicar los criterios de
acierto de BA1 a los mismos recibos. Un descarte solo devuelve ese WAV a
su resultado ordinario sin publicación. Informar aciertos, omisiones,
ganancias y pérdidas con denominadores completos. Distinguir acción,
consulta, luz, estado de luz, grupo de sala y apagado local según BA3-R.
Contar admisiones, respuestas, llamadas al modelo, intentos, envíos,
historial, efectos, duplicados y señales de riesgo. Separar lo que queda
de lo que se descartaría.

Descartar el paso a ensayo nativo ante una sola publicación nueva de un
control, pérdida de un acierto frente a P12, falta de ganancia frente a la
vía ordinaria en ajuste o primera reserva para cualquier perfil, riesgo
de BA2 en un aporte conservado (incluidas llamadas al modelo), interacción
con un control o discrepancia entre la categoría literal conservada y la
referencia de un pedido. La deriva habitual impide calcular el informe.
La condición más estricta de cero controles nuevos desde la verificación
interna sigue incumplida con independencia del resultado. No se estiman
ahorro de cómputo, competencia entre salas, tiempos de entrega, tasas por
hora ni funcionamiento en una sesión continua.

## Reproducción prevista

Desde un checkout limpio, con el mismo directorio externo de BA3-R, generar
un archivo nuevo y verificarlo por la huella impresa.

```sh
python -B tests-v2/voice_lab/bridge_preflight.py "$ROOT" ba4p-run1
python -B tests-v2/voice_lab/bridge_preflight.py "$ROOT" ba4p-run1 --verify "$SHA"
```

El informe debe conservar huellas y códigos cerrados, sin texto reconocido
ni muestras. Solo tiene valor para esta revisión y estos insumos.
