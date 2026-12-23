# HP1037 · Acondicionar el mismo audio en los dos lectores

Protocolo del 23 de diciembre de 2026. Esta es una prueba de diagnóstico
con señales sintéticas ya usadas en [FT64](DELIVERY_SIGNALS.md).
El objetivo es separar desacuerdo por señal de desacuerdo entre lectores.
El archivo de casa registra resultados del lector principal con otros
niveles, pero no conserva el texto del verificador por cada variante.
No se incorpora audio de casa, no se abre ningún micrófono y no se llama
a Home Assistant. Ningún resultado autoriza un cambio en producción.

## Población y conocimiento previo

[FT64](DELIVERY_SIGNALS.md) ya probó varios acondicionamientos en Turbo.
Se conocen sus resultados y los vetos. Se reabrió el simulador histórico
y su índice completo el 23 de diciembre antes de fijar esta prueba. El
universo sigue siendo BA1, con 222 pedidos y 982 controles conocidos.
En las primeras entregas hay 247 de tipo 1 y 65 de tipo 5. El experimento
concierne sólo a las 65 que usan el verificador. Son 35 pedidos y
30 controles. De ellas, 12 tienen evidencia de cola tranquila y en 53
no se conoce la cola. Un veto temprano en la referencia no permite
concluir que el entorno estaba en silencio.

Restaurar las evidencias de FT64 mediante el código en
`deb475303bbc72fe463e1d1bc96848a59382cc69`. Validar el índice
de lecturas `f6e8df8a2f9479226b7c6c74c1822f01b251ea2ac3f2eb10bc0ff1d2ad5f4134`,
el de efectos `aa751265cb2b9e42e03b0a7405c1c35dd8ed34f2d86f09f79e5e48ceb1e42d77`
y los datos de los dos órdenes. Congelar orden, ordinal global desde cero,
onda, comienzo y final, meta, evidencia nativa de la casa, lecturas de
Turbo y huellas de PCM de las tres vistas. Comprobar los 1.204 lugares,
aun donde no hubo publicación. No repetir una onda para aumentar la
muestra, ni elegir el mejor sentido o la mejor lectura de cada fila.

## Intervención y controles

Volver a abrir el WAV sintético mono a 16 kHz y comprobar cada huella.
Usar el intervalo completo sin recortar, ampliar ni buscar palabras. Las
vistas son la original, la normalización al pico y el pasaaltos causal
de 100 Hz con esa normalización. Las dos últimas son las de revisión
de FT64, con ganancia máxima de cuatro y una cuantización a S16.
Para Parakeet agregar después 5.120 ceros a cada lado, también en la
referencia. Ejecutar el mismo adaptador nativo que en WE4, únicamente
en CPU. No sustituir errores por vacíos ni eliminar vacíos verdaderos.

Rotar el primer perfil por ordinal de entrega secundaria, invirtiendo
después el orden de los 195 trabajos en otro proceso. Validar tanto
la entrada como el resultado de cada llamada. Se requiere que la lectura
de Parakeet en la vista original coincida exactamente con el testigo
guardado y que la otra dirección reproduzca los tres textos. Informar
diferencias y no usar una pareja inválida para sostener una mejora.

La única candidata es el pasaaltos de revisión aplicado a ambos lectores.
Para atribuir los cambios, medir las nueve combinaciones posibles
entre las tres vistas, incluyendo ambos lectores sin tratar. Ninguna
otra combinación sustituye a la candidata. Mantener las probabilidades
de Turbo correspondientes a cada lectura. La duración, el nivel que
observó el capturador, el corte, la habitación, el arbitraje, la cola y
las edades del recibo quedan fijos. No es una medición de la latencia
completa. Medir aparte el coste de Parakeet y los resultados disponibles
antes de 1.800 ms con espera hipotética de 0, 300 y 800 ms.

## Simulación y descarte

Reproducir las nueve parejas y ambos sentidos en FT63, modelo silencioso
y estado inicial original. Conservar la cola desconocida. Informar
coincidencias de palabras con nombre, coincidencias exactas con la
referencia sintética, discrepancias y acuerdos equivocados. Separar
predicciones, admisiones, efectos confirmados y aciertos completos.
Informar los cambios por partición, pedidos F02 y F04, controles y
exposición. Las llamadas al doble de casa son siempre simuladas.

Descartar ante discrepancias de fuente o entre repeticiones, pérdida
de un acierto, un nuevo acuerdo incorrecto con nombre, exposición nueva,
admisión en controles, acción accidental o duplicada, confirmación falsa,
o efecto sin cobertura suficiente. Pedir además tres aciertos nuevos
como mínimo, incluido F02, sin perder el plazo exclusivo de verificación
en esas ganancias aun con 300 ms de espera. Un resultado favorable
sólo justificaría evaluar en otro banco y medir la cola real. Siguen
vigentes las restricciones de captura y las razones de descarte de FT64.
