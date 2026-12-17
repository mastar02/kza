# WLA3 · Una lectura sin facultad para cambiar el destinatario

## Protocolo del 17 de diciembre de 2026 UTC

Propuesta experimental exclusivamente sintética. Los dos ajustes previos
recuperan el apagado literal en algunas voces. También convierten
controles en órdenes e insertan el nombre. No autorizan uso en vivo ni
una elección a posteriori de la mejor lectura. Los tres decodificadores
comparten arquitectura y entrenamiento previo. Su acuerdo no equivale
a confirmación independiente.

## Entradas congeladas

* Restituir desde [BA15](ADDRESSED_READS.md) las mismas 521 publicaciones
  únicas de [GR5](GRANITE_CTC.md). Las 1.152 ondas, sus límites, sus
  tres brazos y las transcripciones de referencia se verifican desde el
  productor original. Sólo se transmite entre procesos el catálogo de
  tuplas de onda, inicio, fin y SHA-256 del PCM, en el orden de GR5.
  Debe tener huella
  `9eddf90504f562f790904820b0d8c4725bbe046922337fe4f4082a9f0fc253cb`.
  El proceso de cálculo reconstruye cada señal desde las dos réplicas
  verificadas de BA15. No recibe un texto como entrada del motor.
* Usar la preparación y la matriz FP16 de Turbo de [WLA1](WHISPER_TRANSFER.md)
  en GPU de laboratorio. Sellar las matrices fuera de Git. Comprobar
  integridad, dimensiones, procedencia y valores finitos antes del uso.
  Medir aparte la carga, la generación y el pico de memoria del proceso.
  La representación se comparte sin mutación entre los tres lectores.
* Conservar ambos ajustes sin entrenar ni tocar parámetros. WLA1 en
  `8c6a5765df90963a4dd2973c6407b0ab81fc42fd` con sello de entrenamiento
  `b5a47f28916407e47a3c2e17da8c33802f337d58d2988d2869a72da701f0c886`. WLA2 en
  `2ed60e3ec8167fe446c917b1737c7530e0fb8cee` con sello
  `89cdd388d2233784dca8f218b707c70aa3c06ce48459ffc506453a04613296ac`. Misma receta CPU y prefijo de
  [WLA2](WHISPER_CONTRAST_FIT.md), lote uno, 48 tokens, decodificación
  voraz desde cero. Por señal leer base, WLA1 y WLA2. Invertir tanto
  señales como brazos en la segunda pasada. Registrar incluso fallos
  de fin, verificar el texto desde los tokens y comparar cada par.
  La primera pasada es la principal, sin reintentos ni selección.
* Informar por separado los cruces de voces, frases, ondas y recortes
  con los bancos de entrenamiento. Es una prueba de transferencia sobre
  casos ya estudiados. No constituye una reserva independiente.

## Contraste léxico sin acciones

La primera lectura neutral de Turbo es la única referencia operativa.
Conservar como diagnósticos el texto de cada uno de los tres lectores.
Fijar dos alternativas exclusivamente para comparar transcripción.
Siempre conservar íntegra la primera lectura cuando no corresponde
una sustitución. No sintetizar una frase nueva combinando palabras.

* **Posición.** Exigir en las cuatro lecturas el nombre literal inicial
  después de normalizar con `measure.words`. Los dos ajustes deben
  coincidir palabra por palabra. Exigir exactamente cuatro palabras,
  artículo `la` o `el`, sustantivo `luz` o `escritorio`, y los mismos
  artículo y sustantivo en las cuatro. En los ajustes el segundo lugar
  debe ser un imperativo de iluminación de la lista cerrada
  `prende, prendeme, encende, encendeme, enciende, apaga, apagame`.
  En las dos lecturas neutrales admitir sólo la misma palabra elegida
  o una forma de la lista de confusiones
  `paga, pagame, pagada, apagada, aprende, aprenda, prendele, apagale`.
  Rechazar un cambio de sentido o de verbo ya reconocido. No admitir
  otra palabra, negación, cita, pregunta o contenido adicional.
  Usar el texto completo de WLA2 si la primera lectura difiere y
  las condiciones anteriores se cumplen.
* **Evidencia.** Añadir al filtro anterior el requisito de que el
  decodificador congelado sin adaptar ya lea el mismo imperativo.
  Informar los casos de pago aparte. Una forma de pago puede ser la
  instrucción literal. Nunca sustituirla para accionar un equipo.

Excluir de ambas alternativas cualquier lectura sin fin o vacía. No
usar puntuación del detector, tipo de caso, identidad de voz, sala,
resultado esperado, etiquetas ni fronteras externas para proponer texto.
Para los signos de cita y pregunta revisar las cadenas sin normalizar.
Toda ambigüedad detectada por el filtro conserva la lectura de Turbo.
Mantener las negaciones y las palabras de cancelación.

## Medidas y exclusiones

Comparar frente a Turbo por brazo, grupo y orden, con los totales de
[BA15-W](ADDRESSED_READS.md), y por separado entre publicaciones.
Medir WER, exactos, nombre, sentido, pérdidas de marcadores, cambios,
ganancias y retrocesos por onda, riesgos léxicos y cuántos controles
se vuelven una de las frases de pedido. Conservar los casos sin
publicación como pérdida y las lecturas parciales como parciales.
Registrar tiempos de pared y CPU p50, p95 y p99 por brazo y memoria
del proceso. La latencia de una lectura excluye codificación, cambio
de adaptador y captura.

Descartar la alternativa ante divergencia entre órdenes, lecturas
truncadas elegidas, cualquier control alterado, ganancias nulas en los
pedidos o el apagado literal, pérdida de una lectura antes exacta, nueva
exposición, cambio de destinatario o de sentido, pérdida nueva de
negación o cancelación o empeoramiento de WER en pedidos. Ni siquiera
un resultado favorable resuelve los pares de pago, los errores comunes
a los lectores o el inicio de frase perdido. No cambiar admisión,
permisos, umbrales, historial, ejecución o ajustes de la casa.
