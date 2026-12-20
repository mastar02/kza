# WLA6 · Reproducción y lectura de los resultados

Este suplemento operativo aplica los contrastes de
[WHISPER_EDGES.md](WHISPER_EDGES.md) del 20 de diciembre de 2026.
La verificación histórica es una condición previa de comparabilidad.
Los dos informes son diagnósticos sintéticos sin facultad de control.

## Pasos adicionales

Usar la misma revisión limpia durante todo el ensayo. Ejecutar como
`yo` y desde el checkout de análisis en KZA. Conservar el directorio
privado fuera del repositorio. Los cuatro comandos siguientes usan CPU y
los recursos de WLA3 verificados. Mantener los modelos en modo local.
La compilación de la prueba Rust se hace desde ese mismo checkout.

```sh
cargo test --locked --offline --release -p nexa-brain --test transfer_router
python -m whisper_edges_anchor "$L"
python -m whisper_edges_score "$L" "$BIN" "$ENC" "$READ"
python -m whisper_edges_score "$L" "$BIN" "$ENC" "$READ" --verify "$SCORE"
```

1. Antes de la campaña, repetir los 521 recortes de WLA3 sobre las
   matrices originales y sus adaptadores. Comparar los 3.126 registros
   con el libro anterior excluyendo sólo los relojes. Comprobar también
   textos, parada, orden y huellas de fuentes y entradas. El indicador
   de tiempo mide generación. La identidad de tokens no requiere que el
   procesador tarde lo mismo. Si falla, investigar antes de comparar.
2. Seguir los pasos de inventario, extracción, lectura y verificación
   del protocolo principal. No reemplazar un libro ni una matriz. Guardar
   externamente los sellos de cada padre.
3. Elegir como `BIN` la ruta absoluta del ejecutable de la prueba
   `transfer_router` de Cargo. Se comprueba también su SHA-256, el de la
   compilación de FT58-I2. El oráculo de intenciones no recibe un objetivo
   ni dispone de servicios de la casa. Leer en ambos órdenes el conjunto
   deduplicado de textos terminados. Una lectura vacía se contabiliza,
   pero no obtiene una intención.
4. La primera puntuación crea `wla6-score1` e imprime `SCORE`.
   Conservar ese sello en el registro de campaña. La segunda vuelve a
   verificar pesos, padres y matrices. Recalcula los textos desde tokens
   y ejecuta otra vez el intérprete en ambas direcciones. Rechaza una
   diferencia aun si los recuentos agregados coinciden. La comprobación
   de los padres no genera nuevos tokens.

## Reproducción con un evaluador corregido

El encabezado del lector guarda la huella de la matriz de solapamientos.
El evaluador calcula la misma huella a partir del inventario y exige que
coincida con la del protocolo. La versión inicial comparaba el objeto
completo con la cadena de la huella y no generaba un informe válido.
Se conservaron tanto la caché de codificación como las lecturas selladas.

Para volver a evaluar una corrida anterior, mantener su checkout limpio
y el binario original. Verificar la revisión y las huellas de ambos
checkouts. El evaluador corregido debe provenir de un checkout que
difiera sólo en este archivo, su programa y sus pruebas. Desde el directorio
del laboratorio productor, mantener su ruta al principio de `PYTHONPATH`
y ejecutar el archivo del evaluador con `python -BsuP`. Sustituir en los
dos pasos de puntuación `-m whisper_edges_score` por la ruta absoluta al
archivo corregido. Con `-P` los módulos importados pertenecen al productor.
Confirmar la huella de `evaluator` en el índice junto con `source`,
`overlap`, `encoder` y `reads`. La comprobación debe reconstruir las dos
tablas completas sin volver a inferir. Para una corrida nueva se usa un
único checkout.

## Interpretación

En `words.json`, `all` conserva todas las posiciones. Las síntesis
fallidas y las ausencias cuentan como omisiones de la frase. `present`
incluye límites de tokens sin crédito y `delivered` exige fin de secuencia.
Los vacíos contienen el subconjunto sin palabras pese a caracteres
visibles. Para comparar el mismo recorte en dos vistas hay que consultar
también apariciones y desapariciones. El grupo `missed` significa que había
una onda programada de pedido sin entrega original a Brain, sin atribuir
por sí solo la culpa al detector.

En `routes.json`, el nombre sigue la interpretación del enrutador.
Puede diferir de la primera palabra de `words.json`. `unknown` es una
entrega nativa sin el dato de cierre del VAD. Ninguna entrega nativa se
declara cerrada por inferencia. El programa comprueba los denominadores
y los vacíos en las 36 combinaciones de banco, sentido, vista y lector.
El criterio estricto y su variante con habitación explícita se calculan
sólo para pedidos con destino evaluable de BA1. En VD54 se compara
intención y valor sin suponer habitación. Los controles incluyen
invocaciones intencionales sin mandato. Se informa si el lector convirtió
un rival en Nexa, perdió un marcador o produjo una propuesta de cambio.
La autorización de Brain, su veto, el estado de la casa y la confirmación
quedan fuera de este ensayo.
