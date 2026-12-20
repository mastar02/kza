# VD54-R · Primera oportunidad en una casa simulada

Protocolo experimental del 19 de diciembre de 2026, antes de ejecutar el
recorrido en estos audios. Se conocen ya el inventario y la captura de
VD54-F. Las lecturas de CPU de VD54-I están en curso. No ajustar el
calendario ni el criterio de éxito a las respuestas de VD54-R.

## Población y repeticiones

VD54-E contiene dos generaciones de 120 guiones, en orden directo e
inverso, y dos condiciones near y far por generación. Las dos generaciones
coinciden muestra a muestra. Dos guiones por generación se truncaron en
la síntesis. Conservar las ocho posiciones ausentes. Las restantes 472
posiciones representan 236 señales distintas y 118 guiones leídos. No
tratar las dos réplicas, los dos niveles ni las voces sintéticas como
mediciones independientes de personas. Mantener separado diseño de
evaluación, además de la familia de controles.

La ida toma los 236 archivos válidos de la primera generación y la vuelta
los 236 de la segunda en orden inverso. Exigir que cada par tenga el mismo
guion, perfil y bytes. El primer lote de encendido parte de luz y Cosmos
apagados. El de apagado de habitación parte de ambos encendidos. Las
otras solicitudes empiezan con luz encendida y Cosmos apagado. Los
controles usan ese mismo estado. No entregar ninguna expectativa al
lector, al enrutador ni a la casa. El calendario Rust recibe un alias,
estado inicial, escena acústica, política del doble de modelo y política de
fallo del doble de Home Assistant. Cada ensayo inicia una casa nueva.
Las 5 tandas tienen 30, 76, 12, 80 y 38 casos en la ida y se invierten
dentro de cada tanda en la vuelta. Un piloto separado de cuatro casos
sólo valida el cableado.

## Ejecución y análisis

Procesar las cuatro salas en tiempo del ensayo con el test ignorado
`journey::live_synthetic_voice_design` de VD54-J. Mismo prefijo original
que la versión probada. Una única fuente, escritorio, en el ensayo base.
Usar Turbo en español, haz 5, en el servicio local de comandos de FJ1.
El doble de conversación no sugiere acciones y el dispositivo simulado
no inyecta fallos. Las variantes de escena, modelo y fallo se informan
aparte. No sumar resultados de esas variantes al escenario base.

Observar sólo la primera oportunidad para el acierto. Contar también
las publicaciones y acciones posteriores como posibles daños. Informar
detección, coincidencia inicial del nombre, WER, cobertura del intervalo
de actividad acústica, admisión, respuesta completa, recibos, cambios,
intentos sin respaldo y duplicados. Separar consultas, aclaraciones,
transiciones y controles. Una condición recortada informa riesgo de
pérdida de contenido, no prueba la pérdida de una palabra. Publicar tanto
el denominador generado como la fracción recibida. Conservar los dos
sentidos sin elegir el mejor. Rechazar la mezcla de PCM, lector, modelos,
origen, esquema y réplicas distintas. Conservar divergencias de resultado.

Toda entrada es sintética. No hay permiso de actuación ni prueba de que
una persona haya oído una respuesta. Una regresión de seguridad requiere
aislar la causa y repetir el ensayo antes de promover cambios.
