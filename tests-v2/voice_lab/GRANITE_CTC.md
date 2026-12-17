# GR5 · Comparación de Granite Speech 5.0 con Turbo sobre BA15

## Protocolo previo a las lecturas de voz del 17 de diciembre de 2026 UTC

El modelo [Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/tree/b8e0718e5b6d70b2e079add8a07c7689c95b89f1)
incluye español y permite probar otro decodificador local sin liberar
ninguna GPU de servicio. Se elige como ensayo y sin autoridad doméstica.
No se supone que mejore el resultado por la evaluación del proveedor.

Se congela la versión multilingüe en `b8e0718e5b6d70b2e079add8a07c7689c95b89f1`,
sin código remoto. Linux x86-64, Python 3.13.18, PyTorch y torchaudio
2.11.0+cpu, Transformers 5.24.1. Cuatro hilos de CPU, uno para operaciones
entre tareas. Inferencia sin gradientes, BF16, lote uno. Usar el extractor
original, entrada mono float32 desde S16LE a 16 kHz, sin cambiar la ganancia
ni agregar contexto, silencio, vocabulario o pistas. Máximo de la salida
CTC en cada paso, agrupar repeticiones y retirar después el blanco 0.
Conservar los tokens de la prueba sintética para revisar el colapso.

Usar las 1.152 entradas **sintéticas** de [BA15](ADDRESSED_CONTROLS.md).
Reconstruir su [captura y lectura](ADDRESSED_READS.md) en
`a70ef0dbfab586548968802f1de43fabfc4a1bb3` y verificar antes los dos recorridos,
las ventanas y el resumen sellado. Tomar cada uno de los 521 intervalos
publicados distintos, una vez por sentido. La clave es la onda con los dos
límites absolutos. Verificar sus bytes flotantes y mantener la referencia
de todos los brazos que lo consumieron. Usar la primera hipótesis de Turbo
sin relleno del mismo intervalo. Repetir la serie completa en orden inverso.
No elegir la mejor de dos lecturas. Un error se contabiliza como vacío.
Una ausencia de publicación es común a los motores. No asignarla a la
calidad del lector en la columna de entregas.

- Contar WER sobre las palabras de referencia, aciertos textuales completos,
  nombre inicial, pérdidas de negación y cancelación, inserciones de un
  nombre inicial en controles sin invocación y riesgo de conmutación según
  la regla léxica. Contar cambios en **ambos** sentidos para cada conjunto
  de ondas. Separar entregas y universo completo, pedidos, categorías de
  control, apagados locales y literales, voces y perfiles sintéticos.
- Para cada pasada, calcular latencia de lectura y coste de CPU por señal
  p50, p95 y p99. Incluir la primera señal, separar la carga del modelo,
  registrar máximo de memoria residente del proceso. Anotar desacuerdos en
  estado, tokens y texto. Verificar que la señal permanece idéntica.
- Descartar el reemplazo directo si hay errores o discrepancias, si se
  pierde un acierto en un pedido, si no mejora el apagado literal y el
  conjunto de pedidos en la captura en uso, o si alguna entrada suma una
  exposición de control. Mantener todos los bloqueos anteriores. Ningún
  resultado autoriza una publicación ni sustituye la prueba de ejecución.
  La latencia es la de esta CPU en el laboratorio y no implica capacidad
  en servicio. El banco ya se analizó y no es una validación independiente.
  Para una comparación futura hará falta una nueva reserva.

El resultado se guarda fuera de Git. La verificación vuelve a cotejar las
entradas, las versiones y los tokens con el lector de la prueba. No repite
la inferencia. No se consume ningún archivo de la casa ni hay conexión
con el agente de acciones. El único resultado de éxito por consola es
el SHA-256 del índice del ensayo.
