# CR195. Efecto del final de frase en las lecturas de Turbo

## Pregunta y límites del 21 de diciembre de 2026

¿Recuperar el final de llamadas breves en CR192 mejora el reconocimiento
del nombre, la orden y sus valores? ¿También recupera propuestas ante
controles o cuando se pierde una negación? Este ensayo es exploratorio
y sintético. Se eligieron las familias y ventanas tras examinar sus
fallos. Los adaptadores pueden conocer el material. Los grupos se
solapan. No se presenta como validación independiente.

Sólo se usan los archivos sellados de FT97 y CR192. No hay acceso a la
instalación, micrófonos o Home Assistant. Las propuestas de FT58 son
lecturas fuera de línea. No establecen autorización, habitación,
atribución de voz ni éxito real. Ninguna regla se habilita aquí. El
resultado de la prueba de cambio de voz de CR194 es un veto separado,
incluso si las transcripciones mejoran.

## Población fijada antes de la primera inferencia de este ensayo

En las tres cintas, excluir posiciones sin onda y toda posición con
entrega nativa. Las posiciones sin una primera ventana VAD siguen
contando con su referencia entera. No imputarles reconocimientos.

- En VD54 incluir los 5 pedidos y 33 controles sin entrega, con o sin
  cambio de ventana.
- Para un control de transferencia barato, incluir en BA1 los cuatro
  controles y en VD86 los cuatro pedidos y el control sin entrega
  que sí cambiaron entre retener y reanudar. No extrapolar estos
  subconjuntos seleccionados a toda la cinta.
- En cada caso evaluar la primera pausa, dos cuadros más sin nueva
  espera y la alternativa de reanudación, exactamente según
  [CR192](RESUME_CUT.md). Deducir los recortes sin usar las etiquetas.
  Conservar las posiciones originales y los grupos de FT97. Contar
  cada variación en su propia posición aunque comparta onda. Los
  apagados literales y sus variantes se reportan por separado.

Reconstruir la geometría completa antes de filtrar. Las tres huellas
de CR192 en orden VD54, BA1 y VD86 son
`b20b7e563f463b5b6ec79f07bae40598ef75c8b4e789e92736e3be0b67171f64`,
`0adbd4c4e0dedc4877ef4a22b5f7ddab13aedfa1f4ea85b8aad5f58beb85e258` y
`890fa2a5e6bfb17ed1a42ee488fe3d7e5e15cefcf0601a56591fdac6f0cfd1a9`.

## Lecturas y contrastes

Usar el lector WT102 en su revisión
`d11eea34dd5334bccfee16bcf56c516b2b338f49` como fuente de
pesos y del contrato de opción A. Comprobar el Whisper Turbo original
y las dos exportaciones WLA1 y WLA2 con la misma huella de opciones,
el mismo diccionario ordenado de ondas y un modelo nuevo por pasada.
La opción A con decodificación en español usa haz de cinco y no añade
prompt, VAD de Faster Whisper ni palabras sugeridas. El primer brazo
es en CPU con un hilo por motor y `int8_float32`. Contrastar por
separado con `float32` si hay recursos. Ambos son experimentos en
CPU. Las cifras de latencia no predicen el rendimiento en GPU.

Hacer el recorrido hacia delante en orden base, WLA1, WLA2. Invertir
luego ambos órdenes. Leer una vez por huella de recorte y por pasada.
Rechazar un motor que no respete el cómputo solicitado. Verificar la
identidad de las opciones, los archivos, las respuestas y los relojes.
Registrar diferencias entre pasadas. La verificación posterior vuelve
a construir la población y repite el análisis completo de los textos
sintéticos guardados. No equivale a repetir la inferencia.

Usar el binario sellado de FT58 con las mismas cadenas de las seis
lecturas. No sustituir el control de autorización por una coincidencia
léxica. Medir errores por palabra sobre la referencia completa,
propuestas, nombre y valores correctos y casos completos con cierre.
Contabilizar individualmente ganancias y pérdidas por posición,
errores, propuesta tras corte o sin cierre, nombre equivocado,
negaciones perdidas y propuestas ante controles. Un riesgo nuevo o
una pérdida de un acierto cerrado completo impide recomendar el cambio.
El veto ordinario de FT58 se mantiene también cuando una propuesta
de luz sea correcta.

Desde el checkout limpio, con el lector primero en PYTHONPATH según
CR192, CUDA oculta y modo sin conexión, usar
`python -BsuP -m resume_reads "$L" "$binary" int8_float32`.
Repetir con `--verify SHA256`. Conservar los artefactos sintéticos
fuera de Git en el directorio privado de experimentos.
