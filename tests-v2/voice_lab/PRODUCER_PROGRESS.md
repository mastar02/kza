# Arbitraje por avance de los productores

## Protocolo previo al código y al barrido

**Propuesto, 16 de diciembre de 2026 UTC.** Base
`859441681df1e319f69afa505dea8cd7e24ceaff`. Simulación aislada, sin audio,
sin acceso a servicios y sin permisos de actuación. La
[prueba con barreras de cuadro](STABLE_RANK.md) separa tres causas de
inestabilidad y nueve controles. Sus trazas no miden entregas asíncronas,
sellos del productor ni tiempo en cola. No inferirlos de esos archivos.
Aquí se construye una referencia determinista independiente de resúmenes
y entregas sintéticas. No comparar sus porcentajes con los de esa prueba.

En `runtime.rs` la marca de observación se toma después de la inferencia.
En `hw/alsa.rs` el margen del búfer protege la revisión privada. Ninguno
demuestra que todas las salas hayan terminado de evaluar un intervalo.
El reloj de este modelo es el monotónico simulado de un único host.
No requiere sincronía entre capturas ni usa un número global de cuadro.

### Hipótesis y límite de la prueba

Un árbitro puede recibir altas, cierres y bajas en distinto orden y
retener una sola grabación si separa el momento de terminar del momento
de decidir. Cada emisor debe certificar hasta dónde entregó **todas**
las candidaturas que pudieron comenzar antes, incluidos los desenlaces.
Un simple aviso de que el micrófono recibió más muestras es insuficiente.

Se modela una elección aislada, de dos a cuatro productores con generación
conocida. A lo sumo una candidatura por emisor. Una segunda alta solapada,
una interrupción o un cambio de generación invalidan el conjunto. Una
elección independiente posterior requiere un relevo explícito y limpio de
la secuencia anterior. Las muestras permanecen fuera del árbitro. Sus
salidas son referencias diagnósticas, sin texto ni asignación de permisos.
Cerrar una elección jamás autoriza un dispositivo.

### Mensajes y cierre

- Cada productor envía una secuencia local contigua. La entrega mantiene
  el orden dentro de cada canal. Una copia idéntica no suma evidencia,
  no amplía plazos y no vuelve a publicar. Un salto, una copia divergente,
  otra generación, un retroceso de avance o una segunda alta cancelan.
- El alta fija cotas inferior y superior del inicio. El cierre aporta
  cotas del final, estado del segmento, voz sostenida, confianza, pico
  en vivo y RMS final. Usar enteros sintéticos y rangos de tiempo del host
  deliberadamente no alineados. No pasar al árbitro la escena, el rol
  de origen, la respuesta esperada ni información sobre eventos futuros.
- Un avance `p` certificado promete que ningún comienzo con cota inferior
  menor que `p` queda sin informar ni terminar. No puede superar la cota
  inferior de una grabación abierta, el instante de emisión ni retroceder.
  Rechazar una nueva alta anterior a una certificación ya recibida.
- El corte es la mayor cota superior de final entre los cierres recibidos.
  Se recalcula al llegar más cierres. Se exige avance **estrictamente mayor**
  que el corte en cada productor, sin grabaciones pendientes. Una baja
  explícita de esa generación cierra el emisor como ausente y prohíbe toda
  claridad. Una cola inmóvil no equivale a una baja ni a silencio.
- Suponer una guardia de cancelación, cambio de generación y saturación
  visible antes de comprometer una salida del mismo instante. Se ensaya
  como condición explícita del modelo. Nunca deducir su presencia en el
  servicio. Caducidad, guardia y decisión son terminales. Acotar a ocho
  mensajes distintos por productor, sin ampliar el límite por reentrega.
- Comparar el cierre por avance con un **temporizador solo** que al vencer
  reduce lo que llegó, sin esperar prueba de productores invisibles.
  Ambas políticas reciben exactamente los mismos mensajes y controles.
  Ambas rechazan grabaciones abiertas, generaciones inválidas y evidencia
  incoherente. Ninguna redistribuye el plazo tras una baja o reentrega.
- Fijar presupuestos de 80, 160 y 320 ms desde la primera entrega de un
  cierre de segmento. Los mensajes en el límite ya están fuera de plazo.
  Sin primer cierre no hay denominador de espera. El avance suficiente
  permite terminar antes del plazo. Ante prueba incompleta, abstenerse.

### Reducción y controles acústicos

Exigir intersección temporal garantizada de todos los intervalos terminados
(mayor inicio superior estrictamente anterior al menor final inferior).
Un conjunto en cadena, un solapamiento meramente posible o un rechazo
explícito no certifican una grabación. Nunca inventar voz en una sala.
Comparar las voces positivas por nivel sostenido, luego confianza y solo
para elegir una grabación de empate por índice de puerto. Conservar la
única voz aunque el RMS final de un competidor sin voz aumente. Ese caso
solo admite material dudoso. También quedan dudosos el relevo tras pérdida,
una sola voz, un empate y una ventaja menor que el doble de potencia sobre
la segunda voz. La prueba de ventaja se hace sobre enteros positivos al
cuadrado. La confianza no prueba ubicación.

Congelar escenas con líder claro de dos, tres y cuatro salas, líder tardío,
una sola voz y un competidor sin voz de RMS final alto, todos sin voz, una
sola detección, silencio, empate, diferencia de confianza, ventaja estrecha,
empate de perdedores, desconexión con ganador temprano y con ganador tardío,
rechazo, superposición en cadena e intersección incierta. Registrar los
ganadores permitidos y la claridad esperada **a mano**, por separado de la
regla de selección. Probar además un par de interpretaciones incompatibles
de los mismos resúmenes. Si el resumen no distingue una reflexión de dos
pedidos simultáneos, declarar esa limitación aunque el transporte pase.

Conservar los nueve controles pertinentes de la prueba anterior.

1. RMS de cierre alto sin voz frente a la única grabación vocal.
2. Baja antes o después de otras altas sin certificar la ubicación.
3. Empate entre cuatro puertos, incluidas 24 altas por 24 cierres.
4. El observador del ensayo no influye en los desenlaces y el servicio
   queda fuera del experimento.
5. Desfase de inicios, confianza y energía diferentes e intervalos inciertos.
6. Cancelación, rechazo, pérdida, alta superpuesta y avance detenido.
7. Tres voces con empate de perdedores y ganador claramente superior.
8. La baja sigue siendo vinculante si el líder se incorpora después.
9. La elección no se reabre ni renueva su plazo. Una siguiente elección
   limpia sigue siendo independiente y una copia antigua no la activa.

### Diseño pareado y criterios de rechazo

Rotar los roles por los puertos y recorrer las 24 permutaciones para
cuatro emisores, seis para tres y dos para dos. Separar la entrega en
ráfaga, el desfase entre canales, un avance al límite exacto de cada
presupuesto, un productor completo retenido 96, 208 o 400 ms desde el
primer lote de cierres, el avance ausente y la reentrega antes y después
del cierre. Añadir controles dirigidos con un segmento todavía abierto,
uno que termina tarde y desplaza el corte, falta de secuencia, copia
incompatible, avance prematuro, regresión, frontera igual al corte, alta
doble, generación obsoleta, reapertura, interrupción y desborde de cola.

Calcular fuera de ambas políticas el instante de disponibilidad real
**del guion simulado**, a partir de todos los finales, bajas, pruebas y
entregas necesarias. Comparar con el plazo exclusivo. Separar las
cancelaciones y las filas sin primer cierre. Conservar las pérdidas en el
denominador total, mostrar también las oportunidades con todos los datos
a tiempo y la fracción retenida en ellas. Informar por política, escenario
de transporte y presupuesto las publicaciones únicas, ausencias, dudas,
relevos, aciertos y errores claros, duplicados y abstenciones justificadas.
Medir p50/p95/p99 por rango más próximo sobre la espera simulada desde el
primer cierre, separando selecciones de abstenciones. No atribuir esa
espera a latencia física, inferencia, CPU o servicio.

Identificar cada matriz por su receta, código y huella SHA-256 canónica
de los eventos. Vincular el registro de cada fila a la misma identidad
para ambas políticas. Exigir equivalencia del contenido por productor en
todas las permutaciones y la misma entrega en ambos brazos. Rechazar
referencias cambiadas, filas faltantes o sobrantes y repeticiones no
reproducibles. El contraste incluye una comprobación de filas individuales
antes de resumir.

Refutar el cierre por avance ante una publicación múltiple, un claro
erróneo, una publicación sin evidencia completa o tras cancelación, una
pérdida de la única voz cuando sí hay prueba suficiente, un desenlace
diferente con igual evidencia y disponibilidad o una decisión fuera de
plazo. Exigir al menos un caso de rival más fuerte oculto en el que el
temporizador dé una sala clara incorrecta y el cierre por avance se
abstenga. Sin ese contraste, la hipótesis queda sin demostrar. No elegir
el presupuesto mirando solo aciertos ni trasladar este modelo al servicio.

## Reproducción

Se necesitan únicamente Python 3.13, Git y el árbol limpio de esta prueba.
El prerregistro es `23ee3ebf`. El modelo y las escenas están congelados
en `583bcf52`. Se comprueban las tres huellas antes de aceptar un plan.
Usar un directorio padre nuevo y privado fuera del repositorio. El
simulador no recibe archivos de audio.

```bash
set -eu
umask 077
mkdir "$D"
export PYTHONDONTWRITEBYTECODE=1
lab=tests-v2/voice_lab/producer_progress.py
nice -n 10 python "$lab" plan "$D/plan"
P=$(sha256sum "$D/plan/run.json" | cut -d' ' -f1)
nice -n 10 python "$lab" run "$D/plan" "$P" "$D/audit"
R=$(sha256sum "$D/audit/run.json" | cut -d' ' -f1)
nice -n 10 python "$lab" verify "$D/plan" "$P" "$D/audit" "$R"
```

Las dos huellas deben conservarse externamente. `verify` reproduce el
diseño y los dos desenlaces de cada fila, y compara el archivo
`rows.jsonl` y el informe completos. El código 0 indica contraste
consistente dentro de esta simulación. El 2 rechaza evidencia inválida
y el 3 conserva un resultado que incumple el criterio. Si `run` devuelve
3, registrar igualmente `R` y verificar por separado. No sobrescribir
los directorios creados.

El plan enumera 17 escenas. Dos tienen dos productores, dos tienen tres
y trece tienen cuatro. Se esperan 1.292 entregas por condición general y
1.248 controles adicionales en la escena de cuatro productores. Hay 672
grupos y 14.168 entregas programadas en total, incluidas
las permutaciones que pueden coincidir al faltar un mensaje. Cada par
comparte el flujo completo. Cada presupuesto vuelve a usar ese flujo.
Los 42.504 pares no representan pedidos independientes.

En `by_budget` se separan los brazos `timer` y `progress`. Cada uno
incluye `overall` y desgloses `groups` por escena, condición de transporte
y número de productores. En `counts`, `ready` indica que toda la prueba
existía antes del vencimiento. `ready_candidate` cuenta solo esas filas
con una grabación esperada. `ready_exact` exige el mismo puerto, claridad
y condición de relevo. `candidate` incluye también las oportunidades con
fallas y vencimientos. `missing` cuenta las candidaturas sin selección.
`wrong_clear` mide errores contra la expectativa de la escena.
`unproved_clear` incluye cualquier claridad sin la prueba requerida, aun
si acertó por casualidad. `protected_abstention` cuenta abstenciones ante
evidencia ausente, tardía o cancelada. Los grupos equivalentes de orden
se comparan dentro de la misma disponibilidad.

En cada fila se registran identificación, entrega por huella, referencia,
instantes de disponibilidad y ambas respuestas por presupuesto. La terna
de selección indica puerto, claridad y relevo. La terna de prueba indica
primera entrega de cierre, instante de suficiencia e invalidez. Una
cancelación antes del primer cierre o una fila sin cierre se cuenta en el
total y se excluye de la distribución de espera. No sumar las categorías
de error como si fueran excluyentes. El control `limit_control` demuestra
que asignar dos interpretaciones a resúmenes iguales no aporta la evidencia
necesaria para diferenciarlas.
