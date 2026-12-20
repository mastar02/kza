# FT68. ¿Qué contesta el servicio cuando se le consulta por el final de la frase?

## Hipótesis y límite de la prueba

En FJ2 sólo se pidieron 60 respuestas del servicio entre las 312
primeras entregas. Las 60 marcaron silencio. FT66 reconstruyó actividad
junto al borde en otras nueve entregas y dejó una indeterminada.
La hipótesis es que al preguntar en cada publicación sobre las mismas
ondas, el servicio separa continuación, silencio y ausencia de evidencia.
Una discrepancia ante la misma captura refuta la equivalencia entre esa
reconstrucción y el servicio. Si cambió la captura no corresponde hacer
esa comparación.

Se conserva el banco sintético completo de 1.204 posiciones para validar
el inventario. La población condicional comprende 132 pedidos y 180
controles publicados por la referencia. No permite estimar activación de
la casa, ni aceptación del asistente, ni cobertura de los 90 pedidos que
faltaron. La muestra ya se observó y la segunda pasada comprueba orden
y estabilidad. No agrega observaciones independientes.

## Protocolo previo

1. Reconstruir las 312 primeras entregas de BA1 y las observaciones FT66.
   Cada una de las tres pruebas recibe un sello aparte.
   El piloto contiene 16 posiciones de ajuste e incluye los cuatro apagados
   literales entregados, nueve continuaciones estimadas y un final sin
   clasificar. Nunca se acumula con las pasadas completas.
2. Reproducir la onda entera en tiempo real con el servicio de audio de
   la candidata y sus modelos ONNX de CPU. Se utiliza una suscripción por
   ensayo y se consulta una vez por cada comando en el orden en que llega.
   El servidor puede contestar fuera de orden. Conservar la primera
   publicación aunque haya otras. No se inicia Brain, transcripción,
   cliente doméstico ni servidor de red.
3. Ejecutar las 312 posiciones en orden directo y luego inverso en seis
   bloques de 52 cada uno. Publicar el conjunto de una pasada sólo si se
   completa y se verifica. Un error del proceso no equivale a que faltó
   una entrega. Contar por separado ausencia, duplicado, cambio de captura,
   discrepancia de sala o clase, espera agotada y telemetría incompleta.
4. Comparar sólo publicaciones únicas con captura y telemetría válidas.
   Desglosar por pedido, control, clase, estado de corte y presencia de la
   consulta histórica. Distinguir los pares determinados de los que tienen
   un extremo desconocido. Comparar por separado respuesta histórica,
   etiqueta y estimación, incluyendo denominadores, sentidos de cambio
   y repeticiones por caso. Registrar tiempos de espera y consulta del
   primer comando aparte del tiempo total de proceso. La memoria máxima
   es la mayor de los hijos observados hasta ese bloque por el proceso
   de medición (`RUSAGE_CHILDREN`). Se informa para la pasada completa.
5. Mantener las respuestas del ensayo separadas del historial. Ningún
   estado reconstruido concede permiso para ejecutar, ni sustituye una
   consulta faltante o un veto en otra versión.

## Reproducción local

Usar en Linux un checkout limpio, el entorno y los activos sintéticos de
FJ2. Compilar la prueba de voz con el perfil release y la característica
`journey-lab`. Registrar la revisión nativa y el SHA-256 del ejecutable.
Verificar que los archivos Rust, los manifiestos y protocolos no cambiaron
si el lector se terminó después de compilar. En el entorno del laboratorio,
con la ruta del directorio de voz en `PYTHONPATH`, usar para cada orden
`pilot`, `forward` y `reverse` lo siguiente.

```sh
python -BsuP -m delivery_tail_run "$L" "$binary" "$pin" "$order" --preflight
seal=$(python -BsuP -m delivery_tail_run "$L" "$binary" "$pin" "$order")
python -BsuP -m delivery_tail_run "$L" "$binary" "$pin" "$order" --verify "$seal"
```

La primera invocación sella el plan sin ejecutar el proceso hijo.
La verificación reconstruye el informe desde los recibos y vuelve
a comprobar el banco, el código y el ejecutable. Registrar los sellos
por fuera de la carpeta de salida. Los recibos crudos, identificadores
efímeros, modelos y cachés se conservan sólo en el laboratorio local.
