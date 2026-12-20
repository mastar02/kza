# FT63 — Qué pasa después de la primera entrega

## Protocolo previo del 20 de diciembre de 2026

Se quiere localizar dónde se pierde un pedido sintético que sí llegó al
cerebro. FT59 comparó el texto sobre la primera publicación. Aquí se
reproducen también la evidencia que la acompañó y las respuestas del
cerebro ante una casa de prueba. No se sustituye la medición de FJ2 en
tiempo real. No se atribuye autorización a un modelo ni a una grabación.

Se reutilizan los 16 lotes de ida de FJ2 en 2.5.52, en orden BA1.
Los 1.204 guiones se conservan en los denominadores. Hay 80 pedidos
literales, 142 variantes y 982 controles. En la comprobación de entradas
se contaron 44, 88 y 180 entregas de orden, respectivamente. Se distinguen
los 120 pedidos y 160 controles de evaluación de los demás resultados.
El inventario de FT63-I (`2662fc39`) tiene la huella SHA-256
`788942b1d323a51682b714ae53a3ff8ad605641ce12bf3d3ca86ff4b925db635`
sobre la lista de pares de identificador y entrega, incluidas las ausencias.
No hay tramos irreproducibles en esta serie. Una variación invalida el lote.

## Procedimiento

1. En cada publicación se conservan el tipo, tamaño, puntajes, nivel,
   posición del primer cuadro, fuente competidora, lectura complementaria,
   observación de fin de voz y edades estimadas de origen y captura.
   Las edades corresponden a la recepción en el puente. No son el reloj
   original dentro del cerebro. Una observación de cola ausente se ofrece
   como desconocida. Los 60 cotejos posteriores al turno quedan excluidos.
   No se repone una relectura no observada. Si se pide, queda registrada
   como faltante. Una captura ausente nunca se inventa.
2. Cada registro viaja por la prueba ignorada `echo63::synthetic_echo`
   de `voice_lab` en una instancia y una casa simulada nuevas. Se fija el
   estado original de la luz y Cosmos. Se envían ceros con la cantidad de
   muestras original. El doble de transcripción entrega la respuesta de
   la primera lectura con sus valores de precisión simple. No reejecuta
   ALSA, el arbitraje entre salas, la detección ni el motor de voz.
   La preparación crea un permiso de prueba. No hay acceso al hogar.
3. El piloto recorre sólo ajuste, hasta dos publicaciones por combinación
   de cohorte, tipo, inicio marcado y relectura en vivo. Se comprueba
   el cableado con generador silencioso en ambos sentidos. No se escoge
   ningún ejemplo según el resultado, la intención o la transcripción.
4. La serie principal comprende todas las entregas. Se usa la respuesta
   silenciosa y dos sugerencias adversas del doble de generación, encender
   y apagar. Se ejecuta cada condición en ida y vuelta. No se acumulan
   réplicas, no se borra una discordancia y no se cambia el ejemplo si falla.
   Una línea no válida, agotamiento del arnés, huellas distintas al releer
   los insumos o ausencia de un comprobante de salida abortan el informe.
   Un rechazo de la aplicación, fallo declarado o relectura faltante
   sí forman parte del resultado.

## Criterios y limitaciones

Se compara la decisión, el intento, las solicitudes HTTP, el orden de los
pasos, el destino, las operaciones, los parámetros, los comprobantes y el
estado final. Una confirmación del doble no prueba que hubiese transición
si el estado deseado ya se cumplía. Se registran por separado. En un
pedido de acción se exige el plan completo verificado sin generador ni
evidencia faltante. La respuesta completa exige además la locución del
doble. En una consulta se exige una respuesta local exacta sin acción y sin
generador. Para la hora sólo se mide la forma. Una frase silenciosa, una
orden aceptada o un formato plausible no bastan. Las afirmaciones falsas
sólo se reconocen en las expresiones cerradas del simulador.

Se distinguen saltos antes de decisión y errores declarados sin veredicto
booleano. El indicador de reproducción fallida puede incluir fallo de turno
sin evento de voz. El número de eventos y las partes habladas se contabilizan
por separado. El historial y el estado final no demuestran una lectura
intermedia ni el éxito de un dispositivo físico. La estadística de cambios
frente a FJ2 es diagnóstica. Cambian el reloj, la presencia del resto del
tráfico y algunos criterios de comprobación. Queda prohibido interpretar
la diferencia como ganancia de producción.

## Reproducción

En un árbol limpio con destino de Cargo propio, compilar con
`cargo test --release --locked --offline -p nexa-brain --test voice_lab --no-run`.
Verificar la huella del binario y que `--list --ignored` incluya el caso
exacto. Con el entorno del laboratorio y rutas absolutas, usar
`python -B -m delivery_echo_run ROOT BINARY SHA256 --pilot`. Repetir sin
`--pilot` para la serie completa. Añadir `--verify SELLO` para verificar
cada entrada y recalcular el informe a partir de las respuestas guardadas,
sin ejecutar el binario. Se requieren el mismo commit y el mismo archivo
ejecutable para comprobar sus huellas. La verificación no es otra réplica.
El piloto y la campaña completa son ejecuciones independientes. En cada
una, la falta de un texto consumido deja a cero los bits de reconocimiento
y coincidencia exacta. Los contadores de lecturas solicitadas y usadas y
los de descartes permiten distinguirlo de una lectura vacía.

La raíz de evidencias es privada, fuera de Git. Se guardan sólo resultados
sintéticos, el índice de huellas y el informe. El arnés no hereda el entorno
del servicio ni su configuración. Queda fuera de cualquier ruta de voz
real. No se usan aquí los audios de las salas.
