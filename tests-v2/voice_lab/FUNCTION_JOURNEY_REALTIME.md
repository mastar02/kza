# FJ1-R · Captura y decisión al ritmo de una habitación

## Propuesta del 17 de diciembre de 2026 UTC

La [matriz FJ1](FUNCTION_JOURNEY.md) se fijó en `029c4183`. Comprobar
hasta dónde llega el primer pedido sin suplir la detección, el intervalo,
el contenido, la hora de activación, el acuerdo entre salas ni el resultado
de la espera posterior. Una entrega posterior no repara la primera.
Es una referencia retrospectiva de laboratorio. Todo el material es
sintético conocido.

Comparar la fuente `a7811cff` con `7f4d90b8` y luego con candidatas nuevas
que acrediten su revisión. El ensayo se compila aparte y se identifica el
árbol de cada ejecutable. Para reanudar sólo pueden agregarse bloques
disjuntos verificados. Registrar también repeticiones fallidas y conservar
la primera completa. Nunca sumar repeticiones como nuevas órdenes.

## Entradas antes de decodificar

1. Un proceso de ensayo, sin conexión a HA ni al servicio ML instalado.
   Cargar los mismos pesos locales que BA1 y verificar el inventario y
   el entorno antes y después. Datos y resultados bajo control de la
   cuenta de desarrollo, fuera del repositorio. Contrastar los 80 pedidos
   literales primero, en orden directo e inverso. Extender el primer orden
   a las 142 variantes y 982 controles. Mantener cada cohorte y cada
   partición por separado. No cambiar parámetros según la primera pasada.
2. Condición principal con el estado inicial previsto en FJ1 y doble de
   modelo silencioso. Conservar el intervalo completo de cada WAV, en
   escritorio, mono S16 a 16 kHz. Los tres fondos de referencia son
   silencio digital de igual duración. Todo se entrega al mismo ritmo y
   al mismo árbitro nativo. No añadir ceros para completar la cola.
   Esta primera condición mide competencia de carga, no localización.
   Medir por separado una segunda condición que copie la onda en living
   a la mitad de amplitud y con un cuadro de retraso, rellenando el
   comienzo y truncando al final. El micrófono esperado sigue siendo
   escritorio. En el empate, la copia es simultánea e idéntica. No
   atribuir un destino implícito a una sala si el origen es ambiguo.
3. Usar los procesos de audio de las cuatro salas con Silero, el detector
   y las vistas de velocidad sólo donde corresponde, y un único verificador
   de escritorio. Mantener los temporizadores nativos. Descartar del coste
   por pedido la carga de pesos y la creación de la casa de prueba. Usar
   cuadros de 80 ms, origen común, un registro de tardanza por sala,
   temporizador de EOF menor que el de desconexión y recuentos de consumo,
   pérdidas y entregas. Una ventana sin silencio comprobable sigue sin él.
4. Ejecutar el camino de voz ordinario de Brain. Enlazar el servicio de
   audio de prueba directamente para suscripción y prueba de cola. Usar
   un desplazamiento civil constante entre el inicio del reloj TR1 y los
   dos tiempos originales del servicio. Conservar sus edades y el avance
   real del reloj. Comprobar consentimiento inicial en el entorno sintético,
   sin usar el modo de ensayo que omite el despacho.
5. Cada RPC de comando llega al modelo Turbo local por un socket Unix
   privado temporal. No precargar el texto ni completar campos de confianza.
   Registrar las opciones, la huella del PCM efectivamente recibido, el
   orden y la duración de las lecturas. Registrar cualquier fallo de
   transporte. Las comparaciones de revisión, voz ambiental, identidad,
   memoria y síntesis son dobles, fuera de la medición de reconocimiento.
   Los comandos nunca utilizan esos dobles para transcribir.
6. Un nuevo hogar TR1 y una base privada efímera por onda, con HA simulado,
   modelos conversacionales de bucle local y credenciales ficticias.
   Usar la evidencia de la casa, el catálogo, el historial, el orden de
   consultas y cambios observados, los eventos de turno, los cuadros
   de respuesta y los cierres de síntesis. No hay salida a parlantes.

## Descartes y control de cambios

Exigir la cobertura y los vetos de FJ1. Una respuesta sin evidencia de
reproducción completa en la zona esperada no es éxito integral. Ninguna
salida del modelo acredita la transición por sí sola. Informar por separado
faltantes de instrumentación, edad, confianza o permiso, cancelación,
aclaración, silencio sin pedido y rechazo de una frase dirigida. No añadir
un permiso para compensar un fallo. No promover una variante que pierda
aciertos individuales, agregue efectos o respuestas indebidas, contradiga
el estado, repita una acción o dependa del orden. Exigir un nuevo conjunto
independiente y evidencia de la instalación para afirmar generalización.
