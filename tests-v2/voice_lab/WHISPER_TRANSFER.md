# WLA1 · Adaptación de la atención de Whisper Turbo

## Ensayo del 17 de diciembre de 2026 UTC

Hipótesis. Una corrección de rango bajo en la atención del decodificador
puede reconocer mejor el verbo con una voz o un texto ausentes del ajuste.
Exigir que no invierta el sentido ni convierta controles en pedidos,
incluso fuera del repertorio de entrenamiento. Aislar la diferencia
entre decodificadores sobre las mismas representaciones. Medir también
el coste de producirlas. No entrenar con pedidos ni voces de la casa.

### Partición y representaciones

Usar el inventario de [SC2](SPANISH_ADAPTER.md) sin nuevos recortes ni
cambios de partición. Fijar las huellas de los metadatos antes de ajustar.

| Conjunto sintético | Señales | SHA-256 de los metadatos originales |
| --- | ---: | --- |
| VP1-D con los 720 controles | 2160 | `05f57683abd485f744678ddf50c502752ab3d7b52e2bb96900225e2d6e8cf133` |
| KS2, LQ1 y MA1 con sus entregas | 2119 | `26844022db221b6117a5e90b1dbc753da833e05d145ea57bedceee799d05628f` |

Verificar que no se reutilice ningún PCM de entrenamiento ni su forma
sin relleno. Las 1144 ondas de evaluación y sus recortes ya se usaron en
otros ensayos. Identificar coincidencias de frase normalizada y de voz
configurada. Separar modelos conocidos con otro hablante. No sumar grupos
solapados. No se presupone independencia de los sintetizadores.

Usar GPU 0, dos hilos y el mismo codificador Turbo de producción en
CTranslate2 FP16 con los cinco archivos de SI1 y el preprocesamiento
de VP1. Inferir de a una señal y conservar los 1500 pasos de 1280
canales en FP16 little endian. Medir desde la extracción de características
hasta el regreso de la matriz a memoria del sistema. Registrar muestras
de carga, espacio GPU y temperatura cada diez señales. Mantener el límite
del laboratorio FA1, exclusión con otras inferencias de prueba y salida
privada fuera de Git. Revalidar cada vector al consumirlo.

### Ajuste del decodificador

Usar los pesos oficiales de [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9)
en formato safetensors, sin código remoto y sólo lectura local.
Mantener fijos los pesos originales y las cuatro capas del decodificador
en BF16 en CPU, cuatro hilos. Probar LoRA de rango 8 y escala 2 en las
proyecciones de consulta y valor de autoatención y consulta y salida
de atención cruzada. Inicializar las matrices de entrada uniformemente
entre ±1/√1280 y las de salida en cero. Mantener las matrices entrenables
y el cálculo de la corrección en FP32. No aplicar dropout.

Enseñar las frases completas de VP1-D, conservando acentos, espacios
internos y negaciones. Usar un espacio inicial y los tokens de inicio,
español, transcripción y sin marcas de tiempo. Minimizar entropía cruzada
media por frase desde el primer token de texto hasta el final inclusive.
Ponderar los controles por dos. AdamW con tasa 0,0003, decaimiento 0,01,
norma máxima 1, lotes de 12 y tres épocas. Semilla 5217 en Torch para las
matrices y en NumPy PCG64 para la permutación continua de las épocas.
Sin búsqueda de hiperparámetros en evaluación. Exigir determinismo en la
repetición del ajuste antes de considerar cualquier uso.

### Evaluación emparejada

Medir el decodificador congelado original y el adaptado sin ejemplos,
pistas ni propuestas externas, con el mismo prefijo de cuatro tokens.
Usar búsqueda voraz sin marcas de tiempo, excluyendo los tokens
especiales salvo fin y aplicando las supresiones normales de Turbo.
Limitar la generación a 48 pasos, anotando los que no emiten fin.
Primero recorrer en orden y luego en orden inverso cambiando también
el orden de los dos decodificadores. No reemplazar fallos ni contar dos
veces un mismo ejemplo. Informar coste de decodificación y tamaño de lote.
La referencia con haz de producción en los recortes queda separada
del contraste entre los dos decodificadores voraces.

Medir la onda íntegra, la primera entrega real del simulador y las
exposiciones de los controles por brazo. Comparar tasa de error de
palabras, nombre, texto exacto, verbo, apagado, sentido opuesto,
negaciones y otras exposiciones léxicas según SC2. Registrar pérdidas y
ganancias por caso. Un aumento de exposición, inversión o pérdida de
apagados se trata como regresión aunque mejore el promedio. El ensayo
no autoriza instalar ni habilitar un modelo, inferir permisos o ejecutar
una acción. Cualquier prueba de acciones debe ser contra la casa simulada.
