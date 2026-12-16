# SI3-R · Lectura pareada de la voz sintética, 16 de diciembre de 2026

Protocolo previo a la ejecución. La pregunta es si el motor explica la
pérdida del nombre o de la dirección de la orden, separada de la ventana.
Los bancos ya se usaron para SI1, SM1 y SI2-L. La reserva es de regresión.
No constituye validación ciega ni permite seleccionar para la casa.

Comparar Whisper large-v3-turbo de SI2-L y la variante Nano de SM1R en
cada intervalo de la captura actual, H90 e islas de habla sin umbral del
nombre. Mantener todas las publicaciones y su orden de entrega. Las tres
particiones contienen 533, 906 y 552 intervalos. Cualquier diferencia en
la reconstrucción de las entradas de SI1, los pares ordenados de SI2-L,
los paquetes H90 de SM1R o su primera salida Nano invalida el banco.

El programa admite exclusivamente el laboratorio sintético sellado, fuera
de Git. Reconstruye cada intervalo sobre el WAV verificado y coteja los
bytes float32 con una segunda decodificación. Valida cada corte de voz
también contra SI1 y cada H90 contra SM1R. Verifica el código y los
modelos. Se mantiene el binario adaptado de SM1R con dos hilos en CPU,
sin prompts ni diccionario, un flujo nuevo por entrada. Calentamiento
con 1 y 3 segundos de ceros. Reloj monotónico de inferencia incluyendo
la creación del flujo, tiempo CPU del proceso, RSS máxima y razón entre
tiempo de reconocimiento y duración acústica. No imputar tiempos de
Turbo ni ejecutar inferencia concurrente.

Guardar fuera de Git las lecturas sintéticas con vínculo al intervalo y
los tiempos. El informe solo contendrá agregados, huellas y procedencia.
Repetir todas las entradas en otra ejecución y comparar texto exacto,
orden, hashes, etiquetas y métricas deterministas. Un diagnóstico nativo
de error invalida la corrida. Interrumpir ante deriva sin elegir la mejor
transcripción. La gramática literal aislada de SI2-L clasifica sin motor
doméstico, servicios, sockets, herramientas ni efectos. Repetir la
clasificación en orden inverso. El análisis separado SI3-P evalúa por
parejas aciertos, controles y desacuerdos incluyendo la unanimidad.

La medida principal es intención y destino del primer recorte por onda,
con ausencias. Examinar «apagá» por separado de encendido, objeto y sala.
Rechazar como opción única cualquier lectura que pierda más aciertos de
los que agrega en reserva, empeore dirección, genere propuestas de acción
en controles antes abstinentes o gane a costa de falsos positivos. Un
resultado favorable solo justifica nuevos ensayos. Ningún resultado da
autoridad a las islas de habla, ni cambia permisos o configuración.
