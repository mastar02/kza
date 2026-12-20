# VD54-I · Del borde acústico a la lectura del pedido

## Protocolo previo a la primera transcripción, 20 de diciembre UTC

La primera captura de VD54 con 2.5.52 produjo 113 entregas sobre 118
pedidos sintetizados legibles por configuración de mezcla y voz. En 32,
el primer recorte arrancó después de la primera actividad marcada en
el original. En 9 terminó antes de la última. Pueden coincidir ambos
extremos. La actividad usa un nivel de energía en cuadros de 20 ms.
Una demora no prueba por sí sola que faltó una sílaba.

Mantener separadas dos preguntas.

1. Con la misma evidencia, qué lector conserva mejor el pedido completo
   y sus restricciones. Usar la onda entera y la primera publicación de A
   y de B, sin buscar el mejor recorte. Las ondas enteras incluyen el fondo
   del laboratorio. No se conocen sus límites de antemano en una casa.
2. Sobre la misma primera entrega A, qué aporta añadir audio continuo de
   su borde. Conservar todas las decisiones del detector. En el ensayo de
   bordes se anteponen 160 ms de la misma señal o 160 ms de ceros. Por el
   otro extremo se añaden 960 ms de señal o 960 ms de ceros. Se analizan
   los extremos por separado. Los dos pares comparten duración. Los
   controles de silencio distinguen el efecto de cambiar la posición del
   audio frente a conservar contenido adicional. No elegir el margen por
   frase, lector, resultado o anotación de voz. Si falta margen o el
   recorte superaría siete segundos, omitir el par completo y contar esa
   ausencia. Se trata de un contrafactual, no de una propuesta de usar
   conversación ajena, ni de ampliar el permiso para actuar.

## Población y decisión

- El origen es exclusivamente VD54-E y las cuatro capturas nativas de
  VD54-F. Exigir equivalencia de réplicas de cada revisión antes de leer.
  Preservar el orden y las posiciones fallidas. Se contabiliza la primera
  entrega incluso si el final hubiera impedido usarla en una orden.
- Para la misma serie y lector, procesar cada PCM f32le diferente una vez
  en ida y una en vuelta con el mismo modelo abierto. El lector recibe
  únicamente muestras. No recibe nombre, guion, objetivo ni etiqueta.
  Conservar la primera salida como referencia aun si la segunda difiere.
  Contar textos, estados y longitudes de hipótesis diferentes. No ocultar
  vacíos, truncamientos ni advertencias del backend.
- La repetición de síntesis no es otra persona ni otro acento. Informar
  por separado el denominador de posiciones y de ondas distintas.
  Mantener diseño y evaluación separados. No ajustar por los resultados.
  Dos condiciones de la misma frase o dos repeticiones idénticas no crean
  observaciones independientes.
- Fijar WER, texto completo, nombre inicial, sentido con objeto, pérdidas
  de negación o cancelación, pagos confundidos con apagado, aciertos
  ganados y perdidos en común. En los controles, más órdenes aparentes
  o más negaciones omitidas son razones para descartar el reemplazo
  directo. Una mejor tasa de error media no compensa esos casos.
- Comparar lectores locales independientes bajo el contrato de VD54-H en
  CPU. Turbo se medirá aparte con el decodificador habitual y su contrato
  de GPU. No mezclar distintas bibliotecas, pesos o precisiones bajo una
  cifra de latencia. El tiempo del lector excluye carga y verificación de
  archivos. No es latencia desde la primera sílaba ni hasta el dispositivo.

No autoriza promoción, activación, ejecución ni revisión de voces reales.
No se simula una acción a partir de la mejor hipótesis transcrita.
