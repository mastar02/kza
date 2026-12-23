# KS840 · Distinguir Nexa de otros nombres sin promediar toda la llamada

Protocolo del 23 de diciembre de 2026 UTC, anterior a ajustar este lector.
Sólo síntesis local en KZA. Ningún resultado habilita producción ni autoriza
actuar, almacenar conversaciones, cambiar consentimiento o alterar permisos.

## Por qué cambiar la representación

En [KS817](SSL_PREFIX.md) el ajuste por bloques de mHuBERT dejó 570 de
1.944 positivos por encima del máximo de los 972 controles, al excluir
a la vez la voz y la familia de cada pliegue. Los nueve controles por
encima del corte diagnóstico eran nombres rivales. Sobre BA1 esa cabeza
aportó un pedido al combinarse con P12 y dos exposiciones en controles.
En el mismo ajuste, DistilHuBERT propuso 166 de 1.944 positivos fuera
de pliegue y tampoco llevó las ganancias hasta el apagado reservado.
El habla que sigue al nombre no debería decidir a quién se habla.

Las marcas de ajuste WN3 ubican el centro del inicio de la invocación
cerca del paso 14 de 20 ms y su fin cerca del paso 35, dentro de la
ventana de KS818. Hay nombres breves y otros mucho más largos. Probar
si retener los 63 pasos, enseñar la secuencia de cuatro partes de la
primera palabra y distinguir competidores específicos mejora esa
generalización. Las cuatro partes son cuartos temporales, sin atribuirles
una identidad fonética. No volver a elegir la capa, la longitud de
ventana o el corte sobre los bancos de transferencia.

## Datos y contrato

* Usar las mismas 2.916 ondas y nueve particiones simultáneas de voz y
  familia de KS817. Antes de cada ajuste, verificar el inventario WN3
  completo, las huellas PCM originales y con relleno y la exclusión de
  las otras 324 filas. Cada partición emplea 1.296 filas para aprender y
  324 para puntuar. Prohibido ajustar con las restantes. Ningún audio
  de la casa ni identidad de personas.
* Un único codificador. Usar el mHuBERT-147 de KS817, capa 9, sólo en
  investigación doméstica privada. Reutilizar sus pesos locales sellados
  y sus comprobaciones sobre tonos. Mantener la ventana KS818 sin
  cambios. Conservar el tensor de 63 por 768 en float32 anterior a los
  seis promedios. Cada ventana completa debe reproducir la huella
  anterior al aplicarle el promedio de KS817, tanto en la secuencia de
  ajuste como en la transferencia. El codificador recibe exclusivamente
  PCM. No distribuir vectores, pesos ni audio. No cachear vectores en
  disco. Las ondas de examen se procesan una a una, sin lotes.
* Para una fila de ajuste con primer cuadro f de Silero, el paso j de
  0 a 62 corresponde a la muestra (f−3)×1280 + 320j + 200.
  Sólo el primer intervalo anotado [a,b) de WN3 puede aportar partes.
  Si el símbolo inicial es nombre, los pasos en ese intervalo reciben
  1 + floor(4×(muestra−a)/(b−a)). Si es rival reciben 5 en vez de 1
  como base. Los demás pasos reciben cero. Una cita no aporta partes,
  aunque el nombre aparezca después. Exigir las cuatro partes en cada
  ejemplo de nombre o rival. Los extremos y los papeles no entran al
  lector durante la inferencia.
* Clase global 0 para el nombre inicial, incluso ante negación,
  retractación o pago. Clases 1 a 6 para los nombres rivales en el orden
  fijo de `whisper_contrast_text.RIVALS`, 7 para ausencia y 8 para cita.
  La clase global se deriva sólo de la plantilla de entrenamiento.
  Verificar coherencia con el primer símbolo de WN3. Pesos por ejemplo
  de 1, 3 y 2 para la clase 0, los rivales y las clases 7 y 8
  respectivamente. No se estima intención con estas etiquetas.

## Cabeza y ajuste fijados

PyTorch 2.15.0 de CPU, operaciones deterministas, cuatro hilos de cálculo
y uno de interoperabilidad. Reiniciar en cada pliegue y
en el ajuste final las semillas de PyTorch y de NumPy PCG64 a 20261223.
Ajustar una media y escala por cada una de las 768 columnas con todos
los pasos de las filas de entrenamiento del pliegue, en float64 con
varianza poblacional. Usar escala mínima 1e−5, cortar a ±5 tras normalizar
y volver a float32. No calcular estadísticas sobre las filas de prueba.

1. Proyección lineal 768 a 64 por paso seguida por GELU. Dos bloques
   residuales, cada uno con normalización de capa en 64 canales, una
   convolución temporal de 64 a 64 de ancho 5 con relleno simétrico a
   longitud constante, GELU y suma con la entrada del bloque. Dilatación
   1 y 3 respectivamente. Normalización de capa final. Sin abandono.
   Inicializaciones por defecto de cada módulo de PyTorch en ese orden.
2. Salida auxiliar lineal de 64 a 9 por paso. Para la salida global
   concatenar la media y el máximo de cada canal sobre los pasos del
   intervalo [6,50). Proyectar 128 a 9 mediante una capa lineal. La
   puntuación es el logit del nombre menos logsumexp de los otros ocho.
   Para generar puntuaciones de calibración y transferencia, evaluar la
   cabeza de una fila a la vez y usar float64 en el margen final.
3. Minimizar por fila el peso global multiplicado por la entropía
   cruzada global, más 0,5 veces la media ponderada por paso de la
   entropía auxiliar. Peso 4 para cada paso de nombre o rival y 1
   para los otros, con divisor igual a la suma de pesos de la fila.
   Promediar sobre el número de filas del lote. AdamW con tasa 0,001,
   decaimiento 0,01, norma global máxima 5 y demás opciones por defecto.
   Doce épocas con una permutación PCG64 por época y lotes de 48,
   incluido el último. Usar únicamente el estado final, sin seleccionar
   épocas, cambiar semillas ni alterar los pesos del codificador.

## Evaluación y rechazo

Una predicción fuera de pliegue por fila. Cortes como en KS819, con
piso cero, máximo de los 972 controles para el criterio principal y
décimo mayor sólo como diagnóstico. Siempre usar mayor estricto.
Fijar antes de abrir la transferencia los cortes, las huellas de las
nueve cabezas, los parámetros finales aprendidos con todo el ajuste, las
etiquetas y las huellas de las representaciones de entrenamiento.
Registrar los positivos y los controles por papel. Exigir más de
570 positivos fuera de pliegue y ningún control en el corte principal.

Repetir en dos procesos nuevos invirtiendo bancos y ondas de evaluación.
Comprobar identidad de ajustes, marcas, puntuaciones, avisos y paneles
salvo recursos. Conservar todas las reglas de la sección de decisión de
[KS817](SSL_PREFIX.md), incluidos comparación con P12, unión por primer
aviso, cobertura, vetos en controles, apagados y reservas, ausencias en
GP789 y límite de 80 ms de p95 de cálculo de cada banco. Informar la
inferencia completa de cada ventana, incluido Silero y el codificador.
La auditoría de huellas va fuera de ese reloj. Se debe poder verificar
un fallo de transferencia aunque se incumpla el objetivo interno.

Estos bancos son conocidos. Los tiempos del lector no miden el tiempo
hasta la respuesta hablada. Una alerta sin el resto de la frase no es
una ejecución. No reducir las protecciones ante una mala transferencia.
