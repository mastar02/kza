# CR192. Esperar una pausa o conservar más muestras

## Alcance del 21 de diciembre de 2026

Experimento de recortes en el laboratorio sintético. Sin reproducción
en la casa, sin autorización de acciones, sin conclusiones sobre
consentimiento ni hablantes. El análisis es exploratorio. VD54 ya sirvió
para formular estas reglas. Las otras cintas también se han empleado en
experimentos del proyecto. No son validación independiente.

En la primera ventana de voz con pausa de FT56-V faltó parte del final
de tres apagados de VD54 sin entrega nativa. En la posición 26 faltaron
320 muestras. En 186 y 187 hubo dos ventanas incluso exigiendo 20 cuadros
de silencio para cerrar. La exploración de 6/14/6 sobre los 118 pedidos
disponibles cubrió 108 en vez de 103 con 6/14/4. La cobertura incluye
las pausas del sintetizador. No demuestra que falten palabras.

## Reglas fijadas antes del cruce

Para cada onda, usar sólo el VAD cuadro por cuadro, sin nombres,
anotaciones, hora, distancia, hipótesis de reconocimiento ni recortes
nativos. Un cuadro tiene 1.280 muestras a 16 kHz. El intervalo es
semiabierto y la decisión indica la primera frontera en que se conocen
todos los cuadros necesarios. Evaluar la primera ventana de cada método.

* `pause` usa `causal_voice.intervals` con seis cuadros previos, catorce
  negativos para cerrar y cuatro retenidos. Confirmar dos votos de al
  menos 0,5 entre tres cuadros. Un tope de 80 cuadros o fin de cinta sin
  catorce negativos no equivale a cierre.
* `retain` conserva seis de los catorce sin cambiar el momento de decisión.
* `resume` conserva la entrega de `retain`. Además estudia **una** nueva
  lectura sólo si el primer intervalo cerró y desde el primer voto de
  apertura hasta el último positivo hay a lo sumo doce cuadros inclusive.
  Debe existir un segundo intervalo cerrado de la misma pasada 6/14/6.
  El segundo voto que lo confirma debe estar a no más de 32 cuadros del
  último positivo de la primera ventana. El cierre del segundo debe
  conocerse como máximo a 80 cuadros del inicio de la primera. Medir
  entonces desde ese mismo inicio hasta la decisión del segundo,
  conservando todo el hueco y sus catorce negativos finales. Sin tercer
  intento. Si no existe esa lectura adicional se mantiene `retain`.
  El resultado adicional se mide como alternativa aislada, jamás como
  otro intento de ejecutar un pedido.

## Cintas y controles

Validar las huellas de FT97 fijadas por CS166 y volver a verificar
su procedencia para BA1 (1.204), VD54 (240) y VD86 (1.536). Conservar
los huecos y comprobar cada extremo de la primera ventana contra FT56-V.
Abrir los grupos y las referencias sólo para medir. Informar ondas
disponibles, entregas, cierres, coberturas completas y completas con
cierre, pérdidas de comienzo y final, ganancias y pérdidas pareadas,
muestras adicionales y espera. Separar pedidos de controles, apagados
literales de variantes, particiones y perfiles. Desglosar los casos sin
primera entrega nativa por separado. Su ausencia no acredita un fallo de
despertar humano.

Examinar también los 360 pares fijados en `BRIDGE_CONTINUOUS.md` con
72 pares por cada separación de 4, 8, 24, 40 y 96 cuadros. La caché
`rc27flow1/scores.json` tiene SHA-256
`5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c`.
Conservar ambos intervalos originales. Una sola muestra de ambos
constituye mezcla. Contar contactos de controles, mezclas nuevas y
pérdidas de coberturas únicas en cualquier posición. Impedir la
promoción de toda regla que introduzca una mezcla, toque un control
nuevo o pierda un pedido previamente aislado. Tampoco se promueve
una regla por mejorar sólo en geometría. Para contrastar lectores
hay que volver a usar exactamente el mismo PCM y medir por separado
los controles, los cortes sin cierre y los errores de reconocimiento.
