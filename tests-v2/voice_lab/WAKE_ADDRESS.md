# WN4 · Distinguir una invocación antes de verificar la frase

Estado `proposed` el 17 de diciembre de 2026 UTC. Se registra antes
del ajuste sobre `e556c9e0`. La decisión temprana aquí es si hay un
vocativo dirigido al equipo. La negación y la cancelación pueden
dirigirse a Nexa. La segunda puede llegar tras un prefijo idéntico al de
un pedido válido. Ningún prefijo autoriza una acción, una respuesta,
un envío al modelo, una grabación ni una publicación. El experimento
es exclusivamente local y sintético.

## Una decisión, sin acceso al futuro

Usar Silero de [HF5-C](peer_voice.py), SHA-256
`1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`,
16 kHz mono, estado inicial nulo y contexto de 64 muestras, bloques
nuevos de 512 hasta el primer cruce de 0,35 f32. El cuadro f de 80 ms
contiene la última muestra de ese bloque. Comprobar f contra todas las
trazas nativas existentes de BA15. Aceptar sólo coincidencia total.
Usar los cuadros f−3 a f+15 inclusive. Completar sólo el pasado faltante
con ceros a izquierda. Si falta f o f+15, abstenerse y registrar la
pérdida en el denominador. Sólo en el entrenamiento y diagnóstico interno
admitir el redondeo a cuadro completo del final de archivo de WN2.
La latencia del algoritmo incluye la espera real de los 15 cuadros.
La espera de tres cuadros adicionales de WN1 se mide aparte.

Reiniciar el frente [LM1](mel_causal.py) en cada ventana cerrada. Obtener
76 pasos de 24 bandas. El clasificador sólo recibe estas características.
Cotejar contra procesamiento incremental de las mismas muestras.
Ninguna estadística usa el resto del archivo. Fijar un único corte
de 0,99 en la salida softmax de invocación. No representa calibración.

## Dos ajustes y su réplica

Usar el inventario y orden de [WN2](WAKE_SEQUENCE_CTC.md) con sus dos
réplicas, 3.240 señales originales, 2.916 de ajuste y 324 de diagnóstico
interno por grupos de destino. Etiqueta positiva si el primer símbolo
de `wake_sequence_decode.labels` es nombre. De los nueve papeles
son positivos on, off, negative, payment, retract_on y retract_off.
No usar las marcas de tiempo de síntesis. Sin compartir destinos entre
los dos grupos. Las voces sí se comparten. Mantener en la contabilidad
cualquier onda sin ventana. Excluirla exclusivamente de la pérdida.

1. Brazo original, cada fila de ajuste una vez. Brazo aumentado, cada
   fila de ajuste dos veces, primero el original y a su lado una variante
   de [WN4-A](WAKE_ADDRESS_AUGMENT.md) con el índice global inalterado.
   No aumentar las 324 filas de diagnóstico. Igualar pasos del optimizador
   duplicando cada fila original en el primer brazo al formar los lotes.
   Calcular los parámetros de [estandarización](wake_sequence_model.py)
   sobre las filas de ajuste utilizables de cada brazo, mínimo de escala
   0,000001 y corte ±6. No usar BA15 ni WN4-V para ajustar.
2. PyTorch en CPU como WN2, dos hebras y semilla 2026121704 tanto en
   Torch como en PCG64 para las permutaciones. Convolución temporal
   (24 entradas, 64 salidas, ancho 7 centrado), normalización de ocho
   grupos y GELU. Cuatro bloques residuales, cada uno con convolución
   64 a 64 de ancho 5 centrada, normalización de ocho grupos, GELU y
   convolución puntual. Dilataciones 1, 2, 4, 8. GELU sobre la suma de
   cada bloque y su entrada. Concatenar la media temporal y el máximo
   temporal por banda, salida lineal a dos clases. Toda operación centrada
   se limita a la ventana ya observada, con ceros en el exterior.
3. AdamW como WN3 salvo tasa 0,001. Lotes de 64 incluso el último
   incompleto, 16 épocas fijas, norma de gradiente máxima de cinco.
   Entropía cruzada multiplicada por dos para cada ejemplo sin invocación
   y media sobre el número de elementos. Usar sólo la última época.
   Conservar por época pérdida media y diagnóstico interno. Repetir
   por proceso en la misma máquina y exigir igualdad binaria de pesos,
   parámetros, configuración, pérdidas e informe.

## Verificación por onda

Contrastar ambos brazos en las 1.152 ondas conocidas de [BA15](ADDRESSED_CONTROLS.md)
y en las 384 de transferencia WN4-V. Congelar ambos ajustes y el programa
de lectura antes de abrir WN4-V. Verificar inventarios, versiones, huellas
y disjunción de PCM con el ajuste. No mezclar poblaciones. Contar los
pedidos, los dirigidos sin autoridad y los tres tipos sin invocación
con y sin pulso. En BA15 separar pulsos anteriores al cruce ordinario,
oportunidades con todos los requisitos de [WN1](WAKE_SEQUENCE.md), pedidos
perdidos y el apagado literal sobre sus 16 ondas. Informar tiempos,
coste y coincidencia entre órdenes de lectura directo e inverso.
No extrapolar a personas ni a nuevas voces las voces compartidas.

Un pulso sin invocación, divergencia entre réplicas, pérdida del comienzo
por un fallo del programa o ausencia de una oportunidad adicional de
apagado literal limpia en BA15 descarta ese brazo como detector
complementario. Registrar aun así las propuestas en negaciones, pagos
y retractaciones. Incluso un resultado sin vetos requiere comprobar
la frase **completa**, la pertenencia del micrófono y el resultado de
casa simulada por separado. Ningún resultado cambia producción.
