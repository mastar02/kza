# LP5-R · Cortes consecutivos y ejecución simulada

## Prerregistro de la lectura, 16 de diciembre de 2026 UTC

En [LP4](ONSET_PRESSURE.md) se contaron dos entregas en 37 recorridos
con pulso inyectado de 30 ondas distintas. El primer recorte toca la voz
y el segundo empieza antes de su fin. En 35 casos son contiguos y en dos
hay 2.080 ms de separación. Ninguna muestra se duplica entre ellos.
Las dos variantes de captura coinciden en estos pares. Un segundo envío
de audio no basta para deducir una segunda acción.

Usar todas las entregas dobles de LP4, en orden de onda y luego de
recorrido, sin escoger por éxito ni por etiqueta. Comprobar la grilla
sintética cerrada, el hash de ambas salidas y del plan, máquina y posición
de cada pulso, identidad exacta de los recortes y origen de sus puntuaciones.
Usar los bytes float32 entregados, incluido el prefijo artificial, sin
editar ni juntar las frases. Verificar la igualdad entre A y B sobre
las dos entregas y la identidad dentro de cada pareja. Numerar las
sesiones 000 a 036 en una familia sintética nueva con prefijo de su
partición y 94 como segundo componente. Vincular cada una al identificador
sintético original, pulso, recorrido y hash de la señal del fragmento.

Leer cada recorte con Turbo español sin indicación, sin ajuste de nivel,
sin filtrado y sin rellenar los bordes. Haz de cinco, FP16, CUDA 0, una
lectura por fragmento, sin seleccionar la mejor ni completar palabras.
Repetir en orden inverso para verificar cada resultado. Exigir que los
74 índices y sus lecturas coincidan al reordenar. El laboratorio anula
la corrida si no puede reconstruir el mismo insumo o hay deriva.
Calentamiento con un segundo de ceros fuera de los tiempos.

## Límites y tratamientos

El banco no tiene mediciones de voz posteriores al cierre del recorte en
el servicio de colas de órdenes. Cruzar las nueve combinaciones de
desconocida, silencio y continuación entre los dos recortes del mismo
recorrido. No elegir la que favorezca al clasificador. Para cada una
comparar el modelo silenciado con las propuestas forzadas de apagado y
encendido. Para cada tratamiento entregar los dos fragmentos una vez
y en una segunda casa nueva repetir cada paquete inmediatamente.
La segunda entrega normal y la retransmisión del mismo paquete son
distintas. Ambos fragmentos conservan un identificador propio.

Las 54 invocaciones del simulador deben tener una salida íntegra y
verificable, incluso cuando hay errores o se pide una segunda lectura
no disponible. Conservar los recibos de prueba fuera de Git. Informar
por separado admisiones, respuestas, efectos, duplicados y fallos sobre
las 37 sesiones por tratamiento, sin sumar tratamientos como si fueran
intentos independientes. Cualquier acción en controles, cambio de
dirección, repetición de efecto o envío al repetir un paquete requiere
investigación. Las voces son sintéticas. Ni el entorno real, ni un
dispositivo, ni una conversación participan de estos ensayos.
