# WLA2 · Ajuste y comparación de las transcripciones

**Protocolo previo al ajuste** · 17 de diciembre de 2026 UTC · sólo laboratorio.

El [banco suplementario](WHISPER_CONTRAST.md) contrasta órdenes de
iluminación con frases que conservan el verbo y cambian de destinatario
o de sentido. Probar si el ajuste evita añadir «Nexa» en esas condiciones
y conserva el verbo de apagado. El resultado de [WLA1](WHISPER_TRANSFER.md)
ya se conoce. Se trata de una comparación exploratoria con las mismas
señales sintéticas. No es una nueva prueba ciega ni una muestra de la casa.

## Material y separación

| Material congelado | SHA-256 |
| --- | --- |
| Manifiesto de WLA1 con representaciones de VP1-D y evaluación | `b5d5af7bec1f1d1b185cf7f7f7788ede5fedf9e4c36f3176da6e5f7d2d32bc68` |
| Cada uno de los dos manifiestos de síntesis suplementaria | `68e55aed209e1ac7670a489db11b77db46edc2ca173d741fb37505a741cdd56b` |
| Par ordenado de textos y máscara de controles de ambos bancos | `4ea685f6fdbd935d7f7e03730cd15d1bead047283d723aaaa5b2a63d4f39b606` |
| Comparación de WLA1 para el contraste posterior | `424f5d3fcbd79d95ee3a645d18f16a43e6bafb53258492d13a15b263950bc9b3` |

Comprobar en ambas réplicas el protocolo, las voces, las frases, el
orden por clave y los bytes íntegros de cada señal. Conservar una sola
copia lógica. Excluir duplicados tanto en la señal original como tras
completar cuadros de 80 ms. Comparar con las señales de ajuste originales,
las ondas de evaluación y sus recortes. Comparar también las frases
normalizadas nuevas con las referencias de cada banco. Ante un cruce
nuevo, detener el ensayo en lugar de modificar los ejemplos.

Para las 2160 nuevas señales usar el mismo codificador y la misma
receta de WLA1, con el mismo límite de recursos de FA1. Revalidar las
matrices de WLA1 y las nuevas por separado, con su productor y sello.
No volver a codificar la evaluación. Sólo las primeras 2160 posiciones
del banco original, seguidas de las 2160 nuevas, llegan al optimizador.
No pasarle la evaluación ni sus huellas de acceso.

## Ajuste fijado

Repetir desde los pesos base, sin aprovechar el adaptador de WLA1. Usar
el mismo decodificador de cuatro capas de Whisper large-v3-turbo,
prefijo, tokenización, pérdida por frase y módulos LoRA del protocolo
WLA1. Mantener rango 8, escala 2, pesos fijos BF16, corrección FP32 y
cuatro hilos de CPU. Usar los textos íntegros sin retirar nombres ni
negaciones y ponderar el doble los 720 controles originales y los 1440
nuevos. Usar semilla 5217, permutación continua PCG64, lotes de 12,
AdamW con tasa 0,0003 y decaimiento 0,01, norma máxima 1 y tres épocas
de 360 pasos cada una. Hay el doble de actualizaciones por época que en
WLA1. El contraste mide el cambio de receta completo y no aísla el efecto
del vocabulario añadido.

Exigir dos ajustes idénticos desde el inicio, incluidos objetivos,
órdenes, pérdidas, normas y pesos por época. Sólo se admiten diferencias
en tiempos. No buscar hiperparámetros, seleccionar épocas ni completar
una pasada interrumpida con resultados de otra.

## Comparación y límites

Repetir la evaluación de WLA1 con los mismos 2119 audios y recortes
únicos de las 1144 ondas de KS2, LQ1 y MA1. Mantener búsqueda voraz,
lote de uno, límite de 48 tokens y permutación directa e inversa de
lecturas y brazos. Cotejar los tokens del brazo congelado con WLA1.
Comparar por onda y vista el brazo original, WLA1 y el nuevo ajuste,
con las advertencias de SC2. Separar las voces y frases conocidas.
Las nuevas frases no deben agregar coincidencias y las voces de ajuste
son las mismas. Una publicación incompleta sigue siendo la primera
publicación. No atribuir a una mejora léxica los casos sin publicación.

Informar WER, texto exacto, omisiones e inserciones de nombre, verbo,
inversiones, negaciones perdidas, exposiciones nuevas de controles,
agotamiento del límite, cambios por orden y coste. Separar ganancias y
retrocesos incluso si el saldo es favorable. Conservar cada bloqueo de
WLA1 y señalar también nuevas exposiciones, pérdidas de negación o
sustituciones de destinatario por caso. Ninguna cifra autoriza desplegar,
activar un pedido o modificar permisos. No se utiliza audio privado.
