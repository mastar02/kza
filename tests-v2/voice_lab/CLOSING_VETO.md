# WK300 · Veto acústico de frase al cierre secundario

Protocolo de diagnóstico en sombra fijado el 22 de diciembre de 2026
UTC antes de obtener cierres nuevos o de ajustar el clasificador. Sólo
señales sintéticas, sin ASR nuevo, sin ruta de ejecución ni cambios de
autorización. Ningún positivo del estudio confirma un comando.

## Pregunta y población

En [BA1](BRIDGE_ADMISSION.md) la sonda P12 subordinada aportaba 117
recortes. De ellos, 60 eran controles con nombre, 35 acciones y 22
consultas. Una comprobación preliminar cruzó IDs y SHA de onda con las
80 referencias del recorrido de la casa simulada de la revisión 79,
en ambos sentidos. De las 36 referencias sin detección, 25 figuraban
entre los aportes históricos. Dos correspondían a apagar la luz local.
El resto de los grupos permanece en el ensayo. No se atribuyen al
detector los aciertos que consiguió otro sistema más tarde.

Los modelos de primera palabra WK233, WK269 y WK276 no resuelven la
distinción entre llamar a Nexa y retirarle un pedido. En WK300 la
única predicción es una afirmativa breve de iluminación frente a las
alternativas. No se predice dirección, habitación ni objeto. Se prueba
si las representaciones causales del detector de nombre son suficientes
para esta distinción antes de exponer más audio al reconocedor.

## Medición de oportunidad y reloj

- Congelar la revisión 80, el banco BA1 de 1204 señales, la caché y los
  modelos. Repetir la vía ordinaria y la sonda P12 subordinada (0,90)
  en ambos recorridos de los bancos. Instrumentar sólo el laboratorio.
  Contar por onda el primer cierre del endpoint secundario, incluidos
  los cancelados durante los 24 cuadros posteriores. Un cuadro de 1280
  muestras termina a los 80 ms. El índice 1 representa el primer cuadro.
- Registrar el final observado del cuadro de cierre y la salida de la
  cola por separado. No fechar el resultado al cruce P12. No conceder
  la ganancia de una orden recortada, de otra detectada por la vía
  ordinaria ni de un intervalo posterior al cierre. La salida requiere
  un mínimo adicional de 1920 ms. Contrastar conservación de los
  recortes y el reloj de la captura ordinaria. Una diferencia no
  explicada o una doble publicación impide atribuir mejoras.
- Comprobar, antes de ajustar, si existen al menos cinco referencias
  sintéticas adicionales con inicio y fin cubiertos, cierre a tiempo
  y salida válida, incluido al menos un apagado local literal. Cierre
  oportuno significa que el endpoint ocurre desde el fin de la frase
  hasta 1600 ms después. Informar por separado el recuento hasta 800 ms.
  La entrega adicional no se considera una respuesta en ese plazo.
  Conservar las consultas en el denominador, sin tratarlas como órdenes.
  Si falla este techo, detenerse y explicar el motivo.

## Ajuste fijado sin consultar los resultados en BA1

- Usar exclusivamente las 1728 señales de [WN5-X2](WAKE_COMPLETE_BANK.md)
  y sus dos réplicas de idéntica huella. Por celda de voz, grupo y perfil,
  contrastar los cuatro roles afirmativos con los ocho rechazos. Reservar
  sin ajuste los grupos 1, 9 y 17. Calibrar con 5, 13 y 21. El resto de
  los grupos se usa para ajuste. No completar ejemplos omitidos con
  silencio ni inferir una etiqueta por el orden de las entradas.
- Para el banco de ajuste tomar el **primer** cierre de WN5-E, incluido
  el que precede a una continuación. Usar el relleno final declarado
  por WN5-E al medir el cierre. Sólo son utilizables en el ajuste las
  celdas completas con los doce roles y al menos doce cuadros hasta el
  cierre. En calibración y reserva contar cada posición, registrando
  por separado los casos sin vector. No usar una ausencia como acierto.
- Para cada señal procesar desde el cuadro 1 hasta el cierre inclusive
  con `wake_contrast.Stream`, normalizando S16 por 32768. En BA1 usar el
  cierre nativo y el PCM original. Ninguna lectura posterior interviene
  en las variables del clasificador. Conservar hasta los últimos 48
  vectores de dimensión 96 y partirlos en cuatro bandas de igual escala
  temporal mediante `numpy.array_split`. Concatenar las cuatro medias en
  orden, en precisión doble. Si no hay doce cuadros, abstenerse.
- Estandarizar las 384 variables con media y desviación poblacional
  del ajuste, usando 1 donde la desviación sea menor que 1e-8. Ajustar
  una regresión lineal de cresta, etiquetas +1 y −1, peso 2 y 1 por
  afirmativa y rechazo respectivamente. Minimizar el error cuadrático
  ponderado **medio** más 0,1 veces la norma cuadrática de los pesos.
  Intercepto libre. Umbral único, el máximo de cero y la mayor puntuación
  negativa de calibración. Exigir puntuación estrictamente superior.
  No optimizar sobre reserva, BA1 ni otros bancos. Comprobar los dos
  recorridos y registrar las diferencias por entrada.

## Decisión

Un positivo de un control, aunque se cancele después, impide avanzar.
También vetan un adelanto o demora nueva, una pérdida o cambio de la
ruta ordinaria, deriva de decisión, menos de cinco referencias nuevas
íntegras o ningún apagado local completo. Informar los vetos por motivo,
los negativos por rol, la cobertura de los cierres y el coste. Una
mejora en BA1 necesita otra prueba sin retoque en BA15 y WN4-V2. Ningún
banco reutilizado se declara validación independiente. No se promueve
este ensayo a producción ni se añade a la cola de voz.
