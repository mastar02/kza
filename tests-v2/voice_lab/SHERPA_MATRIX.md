# SM1 · Ejecución reproducible de siete reconocedores en CPU

## Protocolo de ejecución previo, 16 de diciembre de 2026 UTC

El pedido que motiva el contraste es el apagado local en castellano.
El ensayo cubre también otras familias, negaciones, menciones y consultas
para detectar intercambios de errores. Se compara con Turbo FP16 neutro
histórico en las cuatro cohortes de [la medición SM1](SHERPA_SCORE.md).
No se abre la reserva ciega ni se incorporan voces de la casa. Cada par
utiliza el mismo PCM. En H90 los límites y las entregas ya están fijados
antes de leer. Un reconocedor no puede rescatar por sí solo una frase que
no se le entrega.

### Motores y recursos

Usar las exportaciones de [sherpa-onnx para reconocimiento local](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models).
El inventario fija cada archivo comprimido por la huella SHA-256 publicada,
y cada recurso usado por su propio SHA-256. No cargar código, instrucciones
ni grabaciones de ejemplo de esos paquetes. En su nombre completo se
antepone `sherpa-onnx-` y se agrega `.tar.bz2`. El identificador interno
no describe permisos ni es un valor que acepte producción.

| Clave | Publicación | SHA-256 del paquete |
| --- | --- | --- |
| moon | moonshine-base-es-quantized-2026-02-27 | `850c3dcc5dfccc8b1feb10bb221b11d6039b6f5c626241729f46863771016383` |
| ctces | nemo-fast-conformer-ctc-es-1424-int8 | `75053ea480a95eb9df7831cf085e016dbde34fb99d017a85faec964bef395b6f` |
| rnnte | nemo-fast-conformer-transducer-es-1424-int8 | `d6d29ffd560c366da1b177b71e79d8733a9a9910dd1ace282d9bfae94e056210` |
| canary | nemo-canary-180m-flash-en-es-de-fr-int8 | `7a38ed8b13f014ad632b09ff8d22e0c6f1359dd046af9235d281dfae841b9ab9` |
| omni | omnilingual-asr-1600-languages-300M-ctc-v2-int8-2026-02-05 | `951b32409aade32bd525310bb39e9666773ba3fc611a39e817f620936d76c631` |
| nano | cohere-transcribe-2.0-nano-int8 | `9ebcb7a6e2717f685111d515e39e872bc54e9c2bd45c2b16a52e8b619b9cafb3` |
| cohere | cohere-transcribe-14-lang-int8-2026-04-01 | `bd582588d50685a795dcd2807ab77e11361b8312d96c53884682def45ab4206d` |

Una instancia offline de sherpa-onnx 2.0.4 por proceso nuevo, proveedor
CPU, dos hilos y decodificación voraz. Sin GPU ni acceso administrativo.
Audio mono a 16 kHz, sin nuevo preprocesamiento, VAD, indicaciones, palabras
favorecidas ni cambio de vocabulario. Los dos FastConformer españoles
usan 80 bandas y Canary 128. Para Canary fijar origen y destino `es`.
El transductor de NeMo requiere `model_type="nemo_transducer"` para
[seleccionar su adaptador](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/sherpa-onnx/csrc/offline-recognizer-impl.cc).
En la puesta a punto con ceros el adaptador genérico se detuvo al
buscar `vocab_size` en el decodificador. El metadato de este paquete
está en el codificador. Se corrigió el adaptador antes del primer ensayo
con frases, sin tocar los pesos, las señales ni la forma de puntuarlas.
Para Cohere fijar `es` con puntuación y normalización inversa por defecto.
Mantener la configuración del exportador si el modelo es monolingüe o
no admite idioma. Ningún otro audio se pasa a un flujo de reconocimiento.
Usar el adaptador correspondiente de la biblioteca para cada exportación.
Si no es posible iniciar un modelo, documentar el fallo por separado.
Los pesos se conservan fuera del repositorio y fuera de la release.

### Orden, tiempos y evidencia

1. Medir inicialización. Hacer dos calentamientos de uno y tres segundos
   de ceros, separados de los números principales. Para cada ID abrir
   un flujo nuevo. Procesar en orden `bounds`, `tune`, `guard`, `holdout`.
   No usar segundos intentos para corregir una lectura. Una transcripción
   vacía queda registrada. Mantener los 797 ID de lectura por motor aunque
   haya coincidencias acústicas entre los grupos.
2. Diferenciar tiempo de cómputo del proceso y tiempo de pared del flujo
   individual, desde su creación hasta obtener el texto. Medir el máximo
   residente del proceso en Linux, que incluye el lector del banco. Medir
   aparte el tiempo de audio total y el cociente entre el tiempo acumulado
   de reconocimiento y ese tiempo de audio. Nada incluye una decisión de
   servicio doméstico.
3. Al terminar cada grupo repetir en flujos nuevos el primero y cada 29.º
   desde él, índices 0, 29, 58 y siguientes. Comparar texto crudo y también
   palabras normalizadas. No promediar con la primera pasada ni sustituirla.
   Una diferencia impide afirmar estabilidad. Confirmar otra vez el
   inventario de entrada antes de cerrar la evidencia.
4. En Linux guardar fuera de Git el índice de modelos, las lecturas
   sintéticas por ID, la identidad del PCM, los tiempos, el árbol Git, la
   versión de bibliotecas, parámetros, memoria y resultados. El evaluador
   de textos no necesita pesos ni envía resultados a los servicios. El
   recorrido no llama a Brain, Home Assistant, archivos privados ni colas
   en vivo. La captura, la atribución a una sala y la autorización están
   fuera de esta comparación.
5. Presentar todos los motores, sus ganancias y pérdidas sobre los mismos
   ID. Señalar en particular si fallan las repeticiones, se pierde un verbo
   o negación, aparece una invocación espuria o cambia la polaridad. El
   WER agregado no justifica habilitar un procedimiento que aumente los
   errores de este tipo. No aplicar a producción ni a reglas de consenso
   ningún resultado de este ensayo.

## Rectificación previa a SM1R

El 16 de diciembre de 2026 el proceso original terminó sin error con
826 diagnósticos nativos y 826 lecturas vacías de Nano, incluidas las
29 repeticiones. Invalidar ese brazo entero. La [edición publicada
2.0.4](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4)
antecede a la [incorporación de la segunda generación de
Cohere](https://github.com/k2-fsa/sherpa-onnx/commit/6c0b71b67a56dfde0ceb08e41789e66419818583).
La caché del exportador espera una dimensión final de 128. El adaptador
anterior le pasó cero. No cambiar los pesos.

Repetir la matriz completa con los mismos siete paquetes, entradas
y opciones. Exigir que el lector de diagnósticos de la interfaz de
comandos se cierre normalmente. Ante un fallo conocido, conservar solo
los parciales sintéticos para investigar fuera del repositorio. Excluir
siempre corridas sin `report.json`. El CLI informa el uso de la alternativa
al fin de secuencia por separado. Una hipótesis vacía aislada sigue siendo
válida. Un fallo silencioso sin ninguna señal no se puede distinguir por
este mecanismo.

Usar la edición instalada para los otros seis modelos. Para Nano construir
en CPU la extensión Python del commit `6c0b71b67a56dfde0ceb08e41789e66419818583`.
El tar de fuentes de GitHub se verificó por SHA-256
`58e709e17e55518d002c5864e4e403ba6a1d547b358ebdaedac0b16eca2caf1e`.
Activar `SHERPA_ONNX_ENABLE_PYTHON` y desactivar binarios, C API,
WebSocket, PortAudio, GPU, pruebas y la búsqueda de un ONNX Runtime
preinstalado. CMake de tipo Release, dos trabajos y sin optimización entre
unidades. Mantener la extensión y las fuentes Python de esa compilación
juntas en un directorio aislado para ese proceso. El campo de versión
Python sigue siendo 2.0.4 y el identificador embebido en `version.cc`
es `a6201488`. No identifica el commit de fuentes. Registrar por separado
las huellas del módulo, del adaptador Python y del inventario empleado.

Como control de compatibilidad adicional repetir el brazo de 14 idiomas
con la nueva compilación. Contrastar sus palabras y las otras seis
primeras lecturas válidas por ID con la corrida inicial. No agrupar el
control con las muestras de validación. Ninguna prueba de esta serie
habilita una acción doméstica ni altera la selección de producción.
