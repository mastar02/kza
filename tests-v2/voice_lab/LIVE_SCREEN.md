# BA14 · Descartar una propuesta antes de publicarla

**Estado** `proposed` · 17 de diciembre de 2026 UTC · Sólo simulación
local sobre bancos sintéticos sellados. No autoriza el uso del detector
en vivo, un cambio de sensibilidad o permisos, ni acceso a la casa.

## Pregunta

[BA7-P](BRIDGE_COURTESY.md) podía descartar conociendo el resultado final
de la vía ordinaria. ¿Qué pasa cuando se toma la decisión durante la
captura sin conocer los eventos siguientes? Se ensaya la misma regla,
con el reloj de la tubería de audio, la espera de arbitraje y la entrega
real al suscriptor de pruebas. El criterio se fija antes del ensayo.
Las voces ya se analizaron en otras pruebas. La coincidencia con BA7
sería una comprobación del mecanismo, no una validación independiente.

## Tres brazos

Reproducir el mismo inventario de `tune`, `guard` y `holdout`
de [BA1](BRIDGE_ADMISSION.md) y la misma caché de inferencias por
cuadro. No leer la reserva ciega. Una posición es una onda, incluidas
las que no entregaron nada. Confirmar el orden, el sello de entradas,
los dos modelos de nombre y las pruebas del verificador. No generar
ondas nuevas, sustituir textos ni cambiar el final de captura.

1. Usar la captura ordinaria con su detector principal a 0,40, su
   banco de ritmos y el verificador sin cambios.
2. Agregar la sonda subordinada P12 a 0,90, sin demora de sonda, cambio
   de cierre, rechazos inyectados ni rearme experimental. Identificar
   de forma explícita la procedencia del aporte dentro del simulador.
3. Repetir el segundo brazo con un único descarte nuevo. En las
   propuestas de P12 exclusivamente, examinar la lectura del verificador
   ya disponible en ese instante. Exigir que `bridge_courtesy.literal`
   devuelva alguna categoría para el texto completo. Aplicar la regla
   antes de comprometer una publicación y antes de que un suscriptor
   pueda observarla. Conservar comprobaciones de cancelación, silencio,
   competencia, reproducción y caducidad. No decidir en función de una
   publicación posterior, el estado del simulador o una referencia.

El filtro sólo puede retirar una propuesta de la sonda. Nunca modifica
un texto, una traza de inferencia, una lectura habitual ni una
autorización. Los tres brazos requieren `voice-lab` con hardware en
Linux, en el proceso de pruebas con dobles. Los binarios desplegables
se construyen sin esa característica. Verificar el filtro de forma
separada frente a BA4, BA5 y BA7, con perturbaciones y negativos. Las
mediciones del filtro no incluyen texto ni audio en los contadores.
Si hay una divergencia respecto de las reglas literales, resolverla
antes de interpretar una ganancia.

## Cómo contar

Exigir como mínimo dos recorridos de cada brazo. Usar orden inverso de
brazos en la repetición. Auditar todos los eventos por onda, no sólo
los que dan el resultado buscado. Comparar las huellas de intervalos,
los campos semánticos y las lecturas. Excluir sólo telemetría de demora
y procedencia propia de la medición. No atribuir una diferencia de
publicación a un caso posterior ni silenciar discrepancias. Separar las
oportunidades de lectura del verificador, propuestas retiradas, aportes
entregados y controles. Informar los fallos técnicos como tales.

En cada banco, exigir conservación de los eventos ordinarios en orden,
sin duplicados ni huecos y con los mismos destinos. Toda entrega añadida
requiere atribución a P12 y verificación exacta. No inferir que una
continuación o un envío de tipo compartido procede de P12. Contrastar
las altas y bajas contra el segundo brazo e identificar cada divergencia
frente a BA7. Si las entregas cambian o son idénticas a las de la
simulación anterior, comprobarlo antes de reutilizar un recibo.

Validar por separado admisión y efecto en la casa ficticia, incluidos
los dos estados de la luz, Cosmos y las respuestas del doble del modelo
que cubra el banco. Distinguir primera orden completa acertada, orden
parcial, reconocimiento con destino equivocado, respuesta, efecto ya
satisfecho y transición. Un control nuevo publicado, una pérdida
individual, un pedido incorrecto adicional, un duplicado, una expulsión
por carga o una falta de repetibilidad impiden recomendar la variante.
Tampoco se considera mejora si no hay ganancias en ajuste y primera
reserva. Un veto no impide examinar la causa. Las pruebas individuales
no permiten inferir la precisión en una conversación continua, con
cuatro habitaciones en competencia ni con voces de la casa.

## Actualización del sello del adaptador antes del contraste

El primer intento con la fuente `c302d292` rechazó en la primera onda
las tres huellas de código de la caché BA1. El formato y los modelos no
bastan para declarar compatibilidad. Tampoco se permite escribir una
caché con el filtro experimental activo. Mantener ambos rechazos.

Para este ensayo se permite recalcular una vez sin filtro con
`NEXA_LAB_CACHE_WRITE`, banco completo, pesos y tasas originales y P12
subordinada. Sellar por separado cada salida nativa, el ejecutable,
los adaptadores, modelos, biblioteca, manifiestos y las cachés viejas y
nuevas. Antes de habilitar la lectura de un segundo juego de sellos en
BA14, exigir para cada banco la misma secuencia de ondas, huellas de
PCM, WAV y cuadros y **los mismos bits** de Silero, detector primario,
banco de ritmos y P12 por cuadro. Admitir cambios únicamente en los
tres identificadores de fuente del adaptador y en el tiempo de cálculo
`native_wake_ms`, que debe seguir siendo finito y no negativo. Validar
las nuevas huellas frente a los archivos de la compilación y las antiguas
contra las entradas registradas, sin editar ningún archivo de caché.

Si difieren las señales o las inferencias, suspender la comparación con
BA7 hasta explicar la diferencia. Si coinciden, fijar las tres nuevas
huellas sólo en la prueba BA14, repetir los tres brazos siempre sobre
ese único juego y verificar también la entrega nativa de la recaptura
contra el brazo de observación. Un desvío se informa e impide inferir
una mejora. Las otras pruebas con sellos anteriores no se amplían.
