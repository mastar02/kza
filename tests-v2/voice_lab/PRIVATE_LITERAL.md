# WN10 · Comparar un mandato completo dentro de la revisión privada

Propuesta del 17 de diciembre de 2026 sobre `f7cc881b`. En la primera pasada
sintética de [WN9](WAKE_LITERAL_TRANSFER.md) la regla principal tuvo una
propuesta en un control de BA15 que sonaba parecido. Se descarta para
actuar. Los umbrales auxiliares se conocían antes de WN10. Esta prueba
mide la concordancia local y la cobertura de las lecturas. No es una
validación ciega de un umbral ni una fuente de decisiones.

## Datos y contrato

Tomar sólo la copia mono a 16 kHz que la comparación privada en CPU ya
recibió. Exigir de 5.120 a 112.000 muestras inclusive, en la cuadrícula
S16. Se mide todo el tramo, sin recortar, rellenar, repetir ni juntar con
otro. Fuera de esos límites la información queda ausente. Las fronteras
de un recorte real pueden diferir de las de la primera ventana sintética.

Aplicar el [modelo de caracteres](INITIAL_CTC.md) y el acondicionamiento de
[WN6](WAKE_POSTERIOR.md) con ONNX Runtime 1.32.0 en CPU, un hilo entre
operaciones y dos dentro de cada operación. Comprobar localmente tamaño
y SHA-256 de la matriz y del vocabulario antes de abrir el modelo. No
descargar nada desde el proceso del servicio. Sin archivos de voz ni
salidas del modelo en disco.

Calcular las cuatro masas completas de [WN9-L](WAKE_LITERAL.md), sin
renormalizar entre ellas. Devolver una etiqueta positiva sólo si la mayor
masa es al menos 0,0001 y supera estrictamente cuatro veces la suma de las
otras tres. Son comparaciones de fórmulas literales. No se intenta leer
otros objetos ni producir una transcripción.

| Campo | Valores privados |
| --- | --- |
| `label` | 0 se abstiene, 1 encender luz, 2 apagar luz, 3 encender escritorio, 4 apagar escritorio |
| `band` | 0 se abstiene, 1 desde 0,0001, 2 desde 0,01, 3 desde 0,1 |
| `recipe` | `char-es-wn9-v1` sólo en el enlace local entre ML y Brain |
| `samples` | Cantidad exacta cotejada en ambos extremos de ese enlace |

Cero debe aparecer en ambos campos o en ninguno. La banda indica el piso
de masa superado más alto. No es una probabilidad calibrada de intención.
La ausencia de medición queda separada de la abstención. Un segmento
ambiental nunca habilita el control de la casa.

## Aislamiento y revocación

1. Admitir la solicitud sólo bajo la misma revisión privada con
   `include_wake_rates` e `include_literal_probe`. Mantener el permiso
   único de revisión, después de ambas velocidades. No acceder a los
   caminos de ejecución, a la cola de control ni a la reproducción.
2. Usar como máximo 900 ms del plazo de repetición existente de dos
   segundos y conservar el margen de respuesta. Una operación nativa
   iniciada aún puede tardar en salir. Conservar la ocupación de la
   ranura hasta entonces y descartar cualquier lectura tardía, revocada
   o inválida. Preservar el texto, los picos y las velocidades anteriores.
3. Cifrar el par de enteros en RAM, con contexto del segmento, sala y
   propósito independiente. Respetar el límite del archivo y su purga,
   la pausa para visitas, la rotación del permiso, ambos relojes y el
   tope de 24 horas. No persistir etiquetas, logits, audio ni textos.
4. Sólo la vista privada de transcripciones con las capacidades hasta
   `signal_bands` y `literal_probe: true` puede ver
   `evaluation.literal_probe`. Es incompatible con `acoustic_only`.
   No cambiar la proyección pública, las páginas previas, el contador de
   posibles omisiones, las hipótesis del intérprete ni los permisos.

## Pruebas previas

Comparar las 2.567 ventanas sintéticas de transferencia de WN9 contra sus
matrices autenticadas. Separar exclusiones por duración, primera carga en
frío, llamada caliente y coste completo. Hacer dos pasadas en sentidos
opuestos, comprobando los mismos bytes y el mismo ámbito. Informar la
deriva de 1.24.3 a 1.32.0. Una discrepancia en la clasificación principal
o en la banda alta impide trasladar esos resultados sin un nuevo análisis.
Exigir equivalencia de las masas a igualdad de matrices, lecturas opuestas
reproducibles, control de los plazos, revocación efectiva, ausencia de
resultados en las vistas no autorizadas y comprobación sobre RPC con
dobles antes de comparar segmentos privados.

Con el servidor real, medir cobertura por clase, concordancia y
discrepancias bajo autorización local. No inferir aciertos, falsos
positivos ni omisiones reales sin referencia humana. En una reversión
conservar los respaldos de aplicación, configuración y modelos separados
de cualquier dato de ejecución. No ampliar la ventana de las muestras.
