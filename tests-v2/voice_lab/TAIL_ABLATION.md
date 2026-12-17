# WT6 · Fondo posterior al verbo en una orden entregada

Protocolo propuesto y fijado el 17 de diciembre de 2026 UTC. Experimento
diagnóstico local, sólo con voces sintéticas de bancos ya examinados.
Hay anotaciones de inicio y fin que el asistente no conoce en vivo.
No intervienen detección, verificación en paralelo, planificación,
permisos, panel, ejecución ni una casa. No se transforman grabaciones.

## Punto de partida

En BA15, brazo current, par 0 positivo, las nueve entregas entre las
dieciséis ondas son primarias. No tienen transcripción de Parakeet.
El primer intento de Turbo fue literal en dos y la otra lectura,
con ceros delante, en las mismas dos. Hay una entrega parcial y ocho
íntegras. Por eso aquí sólo se varía la entrada de Turbo y se congela
la evidencia del otro motor incluso cuando existe en los controles.
Los recuentos se pueden comprobar antes de buscar cambios con el
inventario de [BA15](ADDRESSED_READS.md), dirección forward, y
los dos extremos en muestras de los eventos.

## Inventario y ventana únicos

Tomar BA15 current, pares 0 y 4, en orden de manifiesto. Son 192 ondas
con cuatro voces, cuatro perfiles y seis grupos por par. Conservar las
negaciones, cancelaciones, citas, nombres parecidos y omisiones. Luego
MA1 cur, par 0 completo, otras 32 ondas con el rival «pagá». Véase
[BA12](MA1_LITERAL_STAGES.md). Usar el primer intervalo publicado
de cada una. Contar por separado si hay más y no seleccionar por
aciertos. Toda onda sin entrega sigue en el denominador. No agregar
intervalos propuestos por detectores nuevos, incluido WE4-R.

A es el PCM original, S16LE dividido por 32.768 en f32, desde start
inclusive hasta end exclusivo. En BA15 exigir inicio ≤ onset y fin
≥ end de la locución. Reservar otros 1.760 valores al final para el
eco más largo. En MA1 usar source_start y source_end del bloque de voz
entero, incluyendo sus márgenes. Reservar 2.192 valores adicionales
en far y brisk, cero en los otros perfiles. Si el recorte es parcial
o si no quedan 5.120 valores completos después de la zona protegida,
marcar abstención. Las ondas de ambos bancos son de 16 kHz mono.

En toda entrega elegible B es una copia de A con sus últimas 5.120
muestras a cero. Preservar exactamente el resto, el largo y los
límites. Contar las copias idénticas. No usar otro perfil, ganancia
ni recorte. El estrato overlap puede contener otra voz en ese tramo.
Este contraste mide el efecto del tramo, sin asignarle una causa
acústica ni suponer que se conoce el fin real de la locución.

## Lecturas y criterio de descarte

Dos procesos, orden directo A y B, e inverso por ondas y B y A.
Usar boundary_reads.decode con Turbo neutral, el modelo y el entorno
de adquisición. Producir su lectura inicial y la habitual con 320 ms
de ceros previos. En enteras y parciales volver a leer A. Nunca llamar
al motor por una ausencia. La repetición no agranda la población.
Cotejar texto, modelo, relleno y puntuaciones de A contra adquisición
y ambos brazos entre direcciones. Ignorar sólo relojes, RSS y carga.
Rechazar o marcar invalidez ante cualquier diferencia semántica,
cambio de fuentes, inventarios, orden, tamaño, contenido o parámetros.
No escoger la mejor lectura. Mantener separado el segundo intento.

Por cada banco, categoría, perfil y voz medir entregas, abstenciones,
tamaño, lecturas, diferencias, nombre inicial, verbo literal, objeto,
negación, cancelación, distancia de edición de palabras, WER agregado,
coincidencias exactas, pérdidas, recuperación, polaridad, tiempos y
confianza. Usar measure.words y measure.edits. Como en WE4-R, el primer
intento tiene confianza suficiente sólo con no_speech_prob entre 0 y
0,03 y avg_logprob entre −0,50 y 0. Conservar los casos de desacuerdo
con una sombra congelada en una columna aparte. Ninguna de estas
mediciones equivale a una autorización de la casa.

Descartar como vía de mejora si no se recupera en BA15 al menos un
apagado literal completo, exacto y con confianza en el primer intento,
o ante pérdida de un pedido exacto, pérdida de confianza en un acierto,
nueva inversión, pérdida nueva de negación o cancelación, nuevo texto de
control que parezca una orden, o nuevo desacuerdo con una sombra
previamente concordante. Medir estos riesgos también en la segunda
lectura. Separar el rival de MA1 y las confusiones de dirección. Un
resultado favorable sólo justificaría contrastar otro banco independiente
y una regla de corte causal. Sin uso en vivo ni ajuste posterior.
