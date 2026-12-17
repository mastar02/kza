# WN13-A · Cruce de las dos lecturas en la primera entrega

## Protocolo previo

Estado propuesto el 17 de diciembre de 2026. Sólo señales sintéticas.
En las mismas 521 ventanas de GR5, comprobar si una fórmula completa del
lector literal que coincide con ambos ajustes de Whisper recupera el
apagado local sin sacrificar aciertos de Turbo ni producir propuestas en
controles. Probar la regla principal `both_3` y los descartes fijados en
[WN13-S](LITERAL_DELIVERY_SCORE.md) antes de observar el cruce. El resto
de las celdas es exploratorio. No elegir una regla por su resultado.

[WN13-R](LITERAL_DELIVERY_RUN.md) reconstruye dos órdenes de adquisición
y valida los pesos, el lector, los límites, el catálogo y cada recibo CPU.
Volver a calcular [WLA3](WHISPER_LATERAL.md) con los árboles originales y
exigir el sello publicado. Reabrir su cinta, decodificar todas las filas y
comparar el inventario, el orden de intervalos, los límites y los costes
con lo verificado. Por cada orden cruzar sólo lecturas de esa pasada,
sin resolver por consenso las discrepancias entre pasadas. No unir brazos
ni sumar observaciones que comparten señal. Una diferencia en los votos,
en el decodificador (incluidos los tokens), en los recuentos o un límite de
tokens alcanzado impide concluir que la comparación es estable y utilizable.
Guardar aparte los vetos de WLA3, que juzgan otras reglas, y las limitaciones
del banco de origen.

El resultado contiene únicamente contadores, procedencia y huellas.
No exporta entradas individuales ni las propuestas por caso. Comprobar
los sellos antes y después. En la segunda ejecución reconstruir el informe
y exigir igualdad byte por byte. Un rechazo por evidencia corrupta no
produce un resultado científico. Los bancos comparten fuentes con el
ajuste. No es validación ciega, no reconstruye pedidos perdidos y no
autoriza admisión, promoción ni ejecución.

## Ejecución local

Usar árboles limpios separados. En `PYTHONPATH`, primero el laboratorio de
BA15 en `a70ef0dbfab586548968802f1de43fabfc4a1bb3`, después WLA3 en
`851ce79a082b3d44c1ff298d71a9d1311a9e8c25` y por último el de este
comparador junto con las dependencias locales de WLA3. Los recibos de
WN13-R pertenecen a `b229e85de7e5c1b53dbc813690473e583c885509`.
Con red de modelos deshabilitada y sin GPU, usar el directorio privado
del banco externo a Git y los dos sellos en orden de réplica.

```bash
python -BsuP -m literal_delivery_compare "$L" --reviews "$R1" "$R2"
python -BsuP -m literal_delivery_compare "$L" --reviews "$R1" "$R2" --verify "$S"
```

El primer comando devuelve `S` y escribe una sola vez
`wn13-score1/index.json`. El segundo sólo comprueba. No hay cliente
de servicios domésticos ni inferencia adicional en el comparador.
