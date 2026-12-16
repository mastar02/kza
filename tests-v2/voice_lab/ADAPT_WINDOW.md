# SC2 · Transferir un reconocedor al inicio del pedido

## Diseño previo a la extracción del 16 de diciembre de 2026 UTC

La salida textual de FastConformer en español puede perder el término
inicial cuando no está en su vocabulario. Se probará un detector de
invocación basado en la representación acústica anterior al texto.
Esta corrida mide un único intento por señal sintética de principio a
fin y no autoriza acciones ni entrena con la casa.

### Señal y ventana

1. Leer PCM mono en bloques completos S16 de 80 ms a 16 kHz. Arrancar
   Silero y su contexto desde cero en cada onda. Reproducir la entrada
   en pasos completos de 512 muestras con 64 de contexto y conservar las
   sobrantes entre cuadros como en el adaptador de audio. Usar el primer
   cuadro con probabilidad máxima de voz al menos 0,35 y RMS al menos
   0,002. Aplicar umbrales en precisión simple. No usar texto, posición
   de referencia, tasa del hablante, nombre del fichero ni sala.
2. Tomar cinco cuadros anteriores y quince a partir del primero con
   evidencia inclusive. Completar exclusivamente el margen izquierdo
   con ceros si el inicio es anterior al cuadro cinco. Si falta el
   inicio o la señal termina antes de la decisión, registrar la omisión.
   Una voz de TV que gane el primer turno puede costar la invocación.
   No se puntúa retrospectivamente una segunda ventana.
3. Extraer tres salidas de normalización de FastConformer CTC en español
   INT8, capas 7, 12 y 16, índices desde cero. Se mantienen todos los
   pesos y operaciones. Añadir salidas de observación al grafo en memoria,
   comprobando los ejes de veinte pasos y 512 valores por capa. El modelo
   ve solo 1,60 s. La primera decisión consume 1,20 s desde el comienzo
   del cuadro que inicia la ventana, más inferencia. Es un análisis
   posterior al inicio de voz y no una activación instantánea.
4. Mostrar por separado las latencias, CPU y memoria. Ejecutar en Linux
   con el mismo entorno numérico de SC1 sin GPU. No exportar pesos,
   estimaciones por hablante real, audio ni vectores de entrenamiento.
   Los nombres de las voces del banco son los de los modelos de síntesis.

### Separación, referencia y límites

Se regeneran las mismas 1.548 señales de tres voces y tres condiciones
de [contraste](WAKE_CONTRAST.md). Se comprueba la identidad de todo
el PCM concatenado antes de aceptar un ajuste. Las muestras sin ventana
quedan como fallos de detección cuando corresponda. La selección de la
cabeza utiliza solo este conjunto con exclusiones internas. Firmar el
resultado de entrenamiento antes de consultar los ensayos siguientes.

* Sobre [HF2](FRESH_WAKE.md) repetir los 192 pares de pedido y rival,
  64 menciones y 64 no pedidos con nombre. Usar los cruces P12 a 0,90
  de la ejecución congelada. Registrar diferencias pareadas, controles,
  coincidencias, orden temporal y exposición al unir detectores.
* Sobre los WAV originales de ajuste, guardia y contraste del laboratorio
  comparar por separado el primer cruce de P12 a 0,90 en la señal completa
  y esta única ventana SC2. Separar los controles sin nombre inicial,
  los pedidos de apagado local, con destino y de grupo. Las voces del
  primer banco se solapan con las de entrenamiento. Los otros bancos y
  HF2 ya fueron usados en ensayos previos y no son reservas inéditas.
* Repetir entrenamiento y evaluación en ejecución nueva, invirtiendo
  el recorrido de validación y comprobando las huellas sin los tiempos.
  No abrir la reserva ciega. Perder una invocación acertada, agregar una
  falsa, no ganar apagados o mejorar únicamente las voces conocidas
  impide recomendar el cambio. Un acierto acústico nunca acredita
  que hubiera intención de actuar, que la sala fuera correcta ni que
  una acción pudiera ser segura.
