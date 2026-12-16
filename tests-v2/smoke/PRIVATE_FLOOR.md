# HF4 · Lectura privada de los dos canales

El [protocolo de medición](../voice_lab/PRIVATE_FLOOR.md) permite observar
si el otro canal conserva señal cuando el activo se mantiene cerca del
silencio digital. Usar dentro de KZA con revisión privada vigente y sin
visitas. La consulta respeta la pausa y carece de mecanismos para habilitar
permisos, grabar, reproducir o cambiar la captura.

## Una consulta aislada

En la cuenta de ejecución `nexa`, desde el directorio aislado que contiene
el lector verificado, ejecutar una vez en una terminal privada. Mantener la
salida fuera de archivos, registros e índices.

```sh
/opt/nexa/ml-venv/bin/python -IB - private-floor < watch_audio.py
```

El lector de desarrollo es `deploy/nexa/watch_audio.py`. Para esta revisión
su SHA256 es `268c43d5caf52ba9c6bf48076164b753f741854c068248555f164c1bfb19cca0`.
La única petición es `AudioService/GetMicrophones` por el socket local
`/run/user/<uid>/nexa/audio.sock`, con una única cabecera
`x-nexa-probe-coverage: hf4` y dos segundos de plazo. El servidor verifica
el usuario del socket y el permiso vigente. El cliente exige evidencia en
esa misma respuesta y nunca vuelve a consultar con otro protocolo.

| Código | Resultado |
| --- | --- |
| 0 | Una línea JSON con las cuatro salas medidas. |
| 3 | Una línea JSON con al menos una sala medida y `null` en las que carecen de bloque publicado. |
| 1 | Sin salida ante fallo de transporte, respuesta inválida o ausencia de todo bloque, incluida una versión incompatible. |
| 2 | Argumentos inválidos. |

Se exige una entrada por cada sala física. Un mensaje de cobertura
presente debe incluir `channel_floor` y excluir `starts`. Su ausencia
completa en una sala se representa con `null` si hay otra medición válida.
El lector comprueba los recuentos de activación que acompañan al bloque y
los descarta antes de emitir el informe.

## Interpretación por sala

El bloque acumula cuadros de 80 ms bajo el mismo permiso. Se publica
cada 750 cuadros medidos después del calentamiento. Se excluye el límite
de seis horas, equivalente a 270 000 cuadros. Las consultas sucesivas
pueden repetir el mismo bloque. Sumarlas duplicaría las observaciones.

| Campo | Qué cuenta |
| --- | --- |
| `measured_frames` | Cuadros de cobertura privada en bloques completos. |
| `paired_frames` | Cuadros medidos con ambos canales válidos a la vez. |
| `low_frames` | Pares con las 1280 muestras activas entre −1 y +1 en S16. |
| `runs` | Rachas de estos pares que alcanzaron 75 cuadros seguidos. |
| `sustained` | Cuadros desde el 75 inclusive en cada racha. |
| `peer_quiet` | Cuadros de `sustained` con RMS del otro canal ≤ 1/32768. |
| `peer_raised` | Cuadros de `sustained` con RMS del otro canal ≥ 0,004. |
| `peer_strong` | Subconjunto de `peer_raised` con RMS ≥ 0,012. |

Cada racha deja fuera de `sustained` sus primeros 74 cuadros. Los huecos
rompen la continuidad y pueden quedar fuera de la medición. El rango entre
1/32768 y 0,004 se mantiene en el denominador. Con cero pares falta la
comparación y con cero cuadros sostenidos la proporción del otro canal
queda indefinida. Una diferencia puede deberse a eco, interferencia o
procesado. Por sí sola no demuestra avería, voz ni pedidos perdidos.

## Verificación sin dispositivos

Desde la raíz del checkout de desarrollo, con respuestas artificiales y
sockets de prueba aislados, ejecutar las tres suites.

```sh
python -IB -m pytest -q -p no:cacheprovider tests-v2/smoke/test_private_floor.py tests-v2/smoke/test_watch_audio.py tests-v2/smoke/test_quiet_levels.py
ruff check deploy/nexa/watch_audio.py tests-v2/smoke/test_private_floor.py
```
