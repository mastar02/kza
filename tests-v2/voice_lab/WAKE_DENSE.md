# WN3 · Estado del pedido a lo largo de la frase sintética

Estado `proposed`, 17 de diciembre de 2026 UTC. Se fija antes del primer
ajuste. En [WN2](WAKE_SEQUENCE_CTC.md) la pérdida CTC bajó, pero no se
aceptó ninguna onda en la reserva interna ni en BA15. El objetivo nuevo es
distinguir una limitación de la alineación y del decodificador de una
limitación del frente acústico. El resultado es una hipótesis para
capturar y comprobar audio. No transcribe texto, no confiere autoridad y
no cancela los vetos de acciones ni los de conversación.

## Población y tiempos

Usar las dos réplicas de 3.240 señales de WN2 en el mismo orden y las
dos tablas [WN3-A](WAKE_ALIGNMENT.md) del productor
`892e17c23135e1613eaf7e24185400c4f927f12b`. Verificar inventario,
productor, perfil, huella externa y coincidencia de réplicas. Requerir
todas las alineaciones, con regeneración idéntica del PCM y la secuencia
de símbolos WN2 completa. Si falta una alineación, detener el ajuste y
documentar la causa. Incluye controles de cita, negación, retiro posterior,
pago, invocaciones rivales y órdenes sin nombre. Mantener fuera de ajuste
los mismos seis índices de destino que en WN2, con todos sus perfiles y
voces. No incorporar nuevas señales ni BA15 al ajuste.

La entrada son los mismos vectores causales de 24 bandas cada 20 ms y
la misma normalización que en WN2. La etiqueta de cada paso depende sólo
de los **finales** de símbolos que alcanzó ese paso en el sintetizador.
Conservar cada estado hasta el siguiente cambio, también en pausas y el
último relleno derecho hasta completar el cuadro acústico de 80 ms.
Para el índice de paso `i` desde cero, consumir en orden todos los
símbolos con extremo derecho exclusivo menor o igual que `320*(i+1)`.
No asignar retrospectivamente una retractación a la orden que la precede.

| Estado anterior | Símbolo que termina | Nuevo estado |
| --- | --- | --- |
| Inicio (0) | Nombre, rival o cita | 1, 2 o 3 respectivamente |
| Inicio (0) | Verbo sin nombre | 8 |
| Nombre (1) | Encendido, apagado, pago o negación | 4, 5, 6 o 7 respectivamente |
| Encendido o apagado (4 o 5) | Retractación | 9 |
| Cualquiera alcanzable | Otro símbolo permitido en esa secuencia | Sin cambio |

Requerir que los estados finales 4 y 5 correspondan exactamente a los
roles `on` y `off`. Una mención no se convierte en invocación al oír
la última parte. Un rival y una negación tampoco se borran por oír
el verbo después. El código 8 significa verbo inicial sin invocación
en esta tarea. Los códigos de estado no son salidas CTC.

## Ajuste cerrado y lectura

Mantener el modelo de dos GRU de 64, la inicialización, el sesgo inicial
de la primera salida en −2, las dos hebras de CPU, el optimizador,
los lotes, las 24 épocas, el orden y la semilla 2026121702 de WN2.
Cambiar la pérdida a entropía cruzada por paso sobre diez estados,
sin suavizado ni ponderación, media sobre los pasos válidos de cada
onda y luego media sobre el lote. Ignorar relleno entre filas del lote.
Registrar por época la pérdida media de entrenamiento y diagnóstico.
Evaluar las 324 reservas internas al final de sus señales completas.
Dos ajustes separados deben reproducir pesos, escalas, diagnóstico e
historial idénticos. Usar pesos del último paso, sin elegir por reserva.

Usar el calendario y la política de decisión única de [WN1](WAKE_SEQUENCE.md)
en las 1.152 ondas conocidas de BA15. A la entrada sólo llega el prefijo
hasta el final de f+15, donde f marca la primera actividad registrada.
Al último paso, aplicar softmax a los diez valores y exigir probabilidad
mínima de 0,95 en estado 4 o 5. Nada de esperar al siguiente paso, ni
elegir el máximo temporal. Probar el mismo prefijo cuadro a cuadro y
también de una vez. Exigir la misma decisión y un error absoluto entre
ambas probabilidades menor o igual a 0,00001. Repetir en procesos nuevos.

Aplicar sin cambios [los vetos de WN2](WAKE_SEQUENCE_CTC.md). Separar
las detecciones ya publicadas, los pulsos que se podrían emitir y las
oportunidades a tiempo, así como las exposiciones antes de oír una
negación o retractación. Un control adicional o un error de dirección
invalida la propuesta. Registrar además tiempos de inferencia y memoria.
El banco interno comparte voces, y BA15 ya se ha inspeccionado.
No son validación independiente ni acreditan una mejora en la casa.
