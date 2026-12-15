# Segmentación acústica anterior a la activación

## Prerregistro experimental del 15 de diciembre de 2026

Evaluar sobre los 360 WAV sintéticos de [FLOW_PAIRS.md](FLOW_PAIRS.md) si
conviene conservar primero un episodio de voz y consultar después la evidencia
del nombre al comienzo. Son 72 pares repetidos en cinco márgenes. Se mantienen
las huellas y los 480 pedidos y 240 controles por posición acumulada. Es una
comparación de recortes para diagnóstico local sin efectos ni autorización.
La voz sin nombre no propone una ruta de producción. Se excluyen grabaciones
reales, seguimiento, órdenes, permisos, ASR y evaluación de identidad.

### Una sola regla fijada antes de medir

Reiniciar al comienzo de cada WAV. Procesar cuadros de 1.280 muestras a 16 kHz
sin conocer etiquetas, duración final, texto, posición de la frase, resultados
nativos ni cuadros futuros. Usar la caché validada de Silero y detectores
originales del par y el RMS mono del propio cuadro. La decisión acústica
ignora por completo los detectores de nombre.

1. Un cuadro quieto exige VAD inferior a 0,20 y RMS positivo inferior a
   0,0036. El nivel es 1,8 veces el piso nominal de 0,002. Un cero digital
   rompe la continuidad y nunca certifica silencio. Las señales fuera de
   rango invalidan el ensayo.
2. Abrir al primer cuadro no quieto y no nulo. Incluir hasta seis cuadros
   quietos anteriores, el margen ambiental de 480 ms. Exigir dentro del
   episodio al menos tres cuadros con VAD de 0,35 o más y RMS al menos
   0,002, aunque no sean contiguos. El cruce de nombre nunca abre,
   desplaza, prolonga ni divide un episodio.
3. Esperar 12 cuadros quietos consecutivos (960 ms) desde la última
   actividad. Una pausa más breve queda completa y la voz siguiente
   reinicia la espera. Conservar cuatro de esos cuadros (320 ms) en el
   recorte para proteger la terminación. El margen de seis cuadros del
   próximo inicio cabe sin superponer audio. El cierre se conoce 640 ms
   después del extremo derecho del recorte. Es tiempo en la señal.
4. Admitir como máximo 87 cuadros de audio por recorte (6,96 s), incluidos
   los márgenes. Descartar todo el episodio si el nuevo cuadro activo ya
   no permite conservar el final. Tras desborde o cero digital bloquear
   hasta otros 12 cuadros quietos consecutivos. El último de esos cuadros
   sólo libera el bloqueo. No reabrir en mitad del habla continua. Al
   agotarse una entrada, informar lo pendiente sin rellenar ni cerrar.
5. `speech` contiene todos los recortes completos según estas reglas. Es
   el máximo de sensibilidad de esta segmentación, sujeto a los límites
   anteriores. `named` es un subconjunto exacto. Exige 12 cuadros quietos
   anteriores al primer cuadro activo, sin cruces de detector, y el primer
   cruce observado desde ese comienzo en los primeros 15 cuadros (1,20 s),
   dentro del recorte. Usar los umbrales f32 vigentes del banco de prueba
   para cabeza principal (0,40), banco multivelocidad (0,55) y P12 (0,90),
   en ese orden si coinciden. Registrar el detector y cuadro de evidencia.
   Un cruce tardío no inicia otro recorte. La proximidad temporal por sí
   sola no demuestra que «Nexa» sea la primera palabra o una invocación.

### Medidas y refutación

Comparar `speech` y `named` con `current`, `h90` y `subordinate` a igual
entrada. Usar la integridad exacta de un solo cuerpo, cualquier contacto
con un control, mezcla, duplicado y pérdidas o ganancias por posición de
FLOW_PAIRS. Contar ambos pedidos completos y cambios pareados, general y por
margen. Medir comienzos perdidos en muestras desde el inicio conocido hasta
el primer contacto. Mantener ausencias separadas de inicios recortados.
Informar duración total seleccionada y segundos de silencio medido dentro de
los recortes, incluyendo fracciones de cuadro si la referencia lo requiere.
En las propuestas, comparar también el instante de decisión con el final
anotado de cada pedido íntegro. No mide latencia de cómputo ni servicio.

Auditar por separado los 24 cuadros posteriores al recorte. Informar cualquier
actividad y, en su ausencia, cero digital, falta de horizonte o silencio
completo. Es una inspección retrospectiva, sin efecto sobre lo ya decidido.
No equivale al certificado de cola de Nexa. Contar inicios inciertos,
descartes y ventanas pendientes. No descartar del denominador los casos
adversos ni elegir el mejor de varios recortes.

Una pérdida de cobertura de pedidos, una mezcla, una duplicación o una
exposición nueva frente a la vía habitual refutan una sustitución directa,
incluso con más aciertos netos. Explicar los contraejemplos por margen y
posición. Estos pares no son independientes entre márgenes. Los recortes
experimentales no han pasado el verificador ni las guardias del servicio.
Incluso resultados favorables requieren validación independiente.
