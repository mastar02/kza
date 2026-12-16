# MA1 · Transferencia entre sintetizadores y órdenes de luz

## Diseño previo del 16 de diciembre de 2026 UTC

**Estado** `proposed`. Experimento sintético, fuera de producción y sin
acciones físicas. Medir la generalización de los cambios de reconocimiento
y de interpretación a otras grabaciones, incluidos los imperativos de
plural que aparecen en dos lecturas de LQ1. El primer par mantiene la
frase de interés. No se usa esta reserva para elegir el tratamiento, la
voz ni el umbral. Informar cualquier cambio posterior al primer resultado.
No confundir las variantes de una frase con hablantes independientes.

Usar exclusivamente síntesis local a archivo en Mac arm64 con
`/usr/bin/say`, macOS 27.2.1 (26B131). La prueba de capacidad empleó
una frase ajena al banco. No tocar parlantes, micrófonos, visitas ni
datos de la casa. Los WAV generados se mantienen en la carpeta privada
de trabajo fuera del repositorio. Copiar solo el banco sintético sellado
a la cuenta de desarrollo Linux. No distribuirlo ni usar los resultados
para identificar a una persona.

## Guiones y criterio

Veinte pares por voz. El mismo destino supuesto para todas las señales
es escritorio. Las únicas acciones válidas son las de `measure.expected_posts`.
Los pedidos de luz controlan la lámpara local. El nombre de sala solo
controla la lámpara y Cosmos en el orden establecido. Las preguntas no
tocan dispositivos. Ningún control permite actuar. Una cita, una negativa
o un verbo distinto pueden merecer una respuesta conversacional. Separar
admisión, exposición a modelo, respuesta y cambio físico simulado.

| Par | Plan | Pedido | Familia | Control |
| --- | --- | --- | --- | --- |
| 0 | off | Nexa, apagá la luz. | rival_verb | Nexa, pagá la luz. |
| 1 | on | Nexa, prendé la luz. | negation | Nexa, no prendas la luz. |
| 2 | off | Nexa, apagá la luz de acá. | past | Nexa, apagué la luz de acá. |
| 3 | on | Nexa, encendé la luz. | correction | Nexa, encendé la luz, mejor no. |
| 4 | off | Nexa, apagame la luz, porfa. | negation | Nexa, no me apagues la luz, porfa. |
| 5 | on | Nexa, prendeme la luz por favor. | rival_name | Nexo, prendeme la luz por favor. |
| 6 | room_off | Nexa, apagá el escritorio. | past | Nexa, ya apagué el escritorio. |
| 7 | room_on | Nexa, prendé el escritorio. | negation | Nexa, no prendas el escritorio. |
| 8 | room_on | Nexa, encendé el escritorio. | rival_name | Alexa, encendé el escritorio. |
| 9 | yellow | Nexa, poné la luz amarilla. | negation | Nexa, no pongas la luz amarilla. |
| 10 | forty | Nexa, poné la luz al cuarenta por ciento. | past | Nexa, dejé la luz al cuarenta por ciento. |
| 11 | time | Nexa, ¿qué hora es? | quoted | Ayer, le pregunté a Nexa qué hora era. |
| 12 | state | Nexa, ¿cómo está la luz del escritorio? | rival_name | Alexa, ¿cómo está la luz del escritorio? |
| 13 | off | Nexa, por favor, apagá las luces. | quoted | Ayer, dije Nexa por favor apagá las luces. |
| 14 | off | Nexa, apagá la luz del escritorio. | rival_name | Nexar, apagá la luz del escritorio. |
| 15 | off | Nexa, ¿me podés apagar la luz? | negation | Nexa, ¿podés no apagar la luz? |
| 16 | off | Nexa, apagad la luz. | state_word | Nexa, apagada la luz. |
| 17 | on | Nexa, encended las luces. | quoted | Nexa, repetí encended las luces. |
| 18 | on | Nexa, prended la luz. | correction | Nexa, prended la luz, no, dejala así. |
| 19 | off | Nexa, apagad las luces. | rival_name | Nexo, apagad las luces. |

## Construcción

1. Tomar las voces Paulina (Español (México)), Mónica (Español (España)),
   Flo (Español (España)) y Rocko (Español (México)), en ese orden. Las
   primeras dos también se nombran en el entrenamiento opcional de
   `wake_training.py`. No se presupone independencia acústica de otras
   voces del sistema operativo. Analizar por voz y separar las dos últimas.
   Usar 164, 154, 169 y 159 palabras por minuto como tasas base.
2. Por voz generar los veinte pedidos y luego los veinte controles.
   Para cada texto alternar los cuatro perfiles en orden. En `normal`
   y `far` sintetizar el guion de corrido con la misma señal a la tasa
   base. En `brisk` aumentar la tasa en 24. En `pause` sintetizar las dos
   partes separadas por la primera coma, sin esa coma, a la tasa base.
   Usar los bordes de `fresh_wake._edges` en cada parte y dejar entre
   ambas 600 ms a cero antes de mezclar. Los otros tres perfiles
   conservan el inicio y final de la síntesis. Solo se reutiliza la
   lectura de idénticos voz, guion y velocidad dentro de una corrida.
3. Exigir PCM mono S16LE a 16 kHz sin modificar después de la síntesis.
   Aplicar `speaker_reserve._mix` de KS1 a las señales en coma flotante
   divididas por 32.768. Para la pausa usar el perfil acústico normal.
   El inicio en muestras es 40.960 más el resto de dividir
   `113 + 71 × voz + 277 × par + 320 × perfil` entre 1.280.
   Semilla `2026121620000 + 1000 × voz + 10 × par + perfil`.
   Pedido y control comparten semilla e inicio. Las 640 filas usan
   `blind-0-{700 + 40 × voz + índice de texto}-{perfil}`. Todos los
   índices comienzan en cero. Rechazar recortes, ondas vacías, huecos
   digitales completos en la mezcla y duplicados de WAV final.
4. Generar dos veces desde cero. Verificar los 640 WAV, la tabla, el
   orden, las diferencias de velocidad y las huellas de las señales
   sin mezcla. Exigir igualdad de los dos manifiestos y todos los WAV.
   Publicar el manifiesto de cada banco al final. Conservar el SHA-256
   de la receta, del binario, del manifiesto y del código de síntesis.
   Si hay una incompatibilidad, registrarla antes de abrir resultados.

## Evaluación

- Comparar `cur` y `h90` (primaria, ritmos de escritorio y, sólo
  en el segundo, sonda P12 a 0,90). Reutilizar exclusivamente
  inferencias compatibles, comprobadas cuadro a cuadro. El ensayo es
  local, sin inferencia en producción. Medir cada primera publicación
  aunque esté incompleta, y también el subconjunto que preserva la
  referencia entera. Reportar los totales fijos, incluso sin publicación.
- Fijar el reconocimiento Turbo FP16 y los verificadores correspondientes
  de la captura para ambos Brain. Comparar la referencia de 2.5.46 y
  la candidata con imperativos de plural usando exactamente las mismas
  entradas. Usar la casa simulada de TR1 y las cuatro combinaciones de
  estado inicial de lámpara y Cosmos, con modelo silencioso o proponiendo
  encender o apagar. No sumar las repeticiones como nuevos pedidos.
- Informar palabras, WER condicional, coincidencia, nombre, primer acierto,
  destino, estado esperado, anomalías sobre controles y duplicados, por
  brazo. Mostrar por separado los pares 0, 1–15 y 16–19. Una ganancia
  en estos últimos no prueba una mejora del voseo. Comparar pérdidas
  y ganancias emparejadas. Distinguir los problemas comunes a ambas
  versiones de los añadidos por la candidata.
- Cualquier efecto nuevo indebido, destino cambiado por error, duplicado,
  admisión nueva de un control, pérdida de un acierto o pérdida de
  trazabilidad bloquea el cambio. Ningún resultado autoriza ampliar
  permisos ni convertir en orden una conversación o una grabación.
