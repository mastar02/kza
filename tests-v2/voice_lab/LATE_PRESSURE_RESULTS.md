# LP1 · Resultados de la presión previa en captura primaria

**16 de diciembre de 2026. Se descarta B para instalación.** A y B dieron
idénticas observaciones en los controles sin pulso y en las cinco distancias.
La corrección no tuvo ocasión de rescatar ningún inicio. El pulso sí produjo
pérdidas de cobertura y publicaciones dobles en ambas versiones.

## Pedidos sintéticos

El [protocolo LP1](LATE_PRESSURE.md) aisló el primario con umbral 0,40.
La caché contiene un cruce en 34 de 102 pedidos de ajuste y 63 de 120 de
primera reserva. Estos 97 WAV admitieron las cinco distancias. Los 125
restantes conservan ambos controles y quedan fuera del contraste con pulso.
Sin pulso se publicaron los 34 y los 63. De ellos 33 y 56, respectivamente,
tuvieron una única publicación íntegra, sin marca de corte. En los otros
ocho faltó parte del principio sin marca de corte.

| Cuadros desde el pulso | Ajuste publicados / 34 | Ajuste íntegros / 34 | Reserva publicados / 63 | Reserva íntegros / 63 | Reserva perdieron / ganaron integridad |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 31 | 34 | 34 | 63 | 51 | 12 / 7 |
| 32 | 32 | 32 | 63 | 51 | 12 / 7 |
| 33 | 32 | 32 | 63 | 51 | 12 / 7 |
| 34 | 31 | 31 | 62 | 50 | 13 / 7 |
| 35 | 31 | 31 | 61 | 49 | 14 / 7 |

En ajuste faltaron 0, 2, 2, 3 y 3 publicaciones por toma incompleta. En
reserva faltaron 0, 0, 0, 1 y 2. Las ausencias afectaron pedidos de acción.
Al contar cada onda una sola vez, **3/34 (8,8 %) de ajuste y 14/63 (22,2 %)
de reserva** perdieron muestras anotadas en el primer recorte en alguna
distancia, incluidas las ausencias. Perdieron la condición de íntegro 2 y
14, respectivamente. El tercer caso de ajuste ya perdía el principio en
el control. A la vez, recuperaron integridad en alguna distancia 1 y 7.

En las cinco distancias se repitieron **los mismos 12/63 pedidos de reserva
con dos publicaciones** (19,0 %, incluidos 8 de los 41 pedidos de acción).
En los 12, el primer recorte terminó antes del final anotado y el segundo
empezó después del inicio. Sin concatenar audio, el segundo cubrió todo el
pedido en 0/12 casos, al menos uno en 0/12 y ambos en 0/12. Los primeros
recortes perdieron en conjunto 332.274 muestras de cola por distancia.
Todos pertenecen al grupo de 20 ondas sin dos cuadros consecutivos de VAD ≥0,35 justo antes del cruce.
Las otras 43 no tuvieron dobles publicaciones. La asociación es exploratoria.
También hubo dos publicaciones en 23 controles distintos sin pedido, 16 de
guard y 7 de reserva. Son 35 ondas repetidas en 175 posiciones. El ensayo
no evalúa duplicación de acciones.

## Por qué B no pudo intervenir

Hubo 1.204 WAV y 3.555 recorridos por versión, incluidos dos controles por
onda y 1.147 pulsos elegibles. Todos los pulsos cayeron en cuadros originales
del WAV con quietud previa verificada. Ninguno cayó en el prefijo artificial.
En los 1.147 casos hubo al menos un cuadro con VAD archivado ≥0,50 **entre**
el pulso y el cruce. Hubo 127 tomas incompletas, cero bloqueos del
guard y cero rechazos `NoSpeech`. En las 1.020 posiciones con publicación,
el primer score coincidió sólo con el valor del pulso entre los servidos
hasta la selección.

En `crates/nexa-audiod/src` de B, `runtime/rejected_onset.rs` (84–108, 145–166, 193–215) requiere
`NoSpeech` en el cuadro 32, un inicio fuerte de uno o dos cuadros y una
segunda toma aislada. El ensayo carece de casos para estimar ese rescate.
Según `runtime.rs` (2319, 2423–2439, 2582) un nuevo cruce durante una toma
activa conserva el score y el reloj originales. Si la toma sigue activa al
terminar ese cuadro quedan entre 2,52 y 2,20 s hasta el límite de cinco
segundos de `endpoint.rs` (8, 312–318, 399–405).

Priorizar en sombra la distinción entre pausa, final temprano y vencimiento
de la toma iniciada por el pulso. Medir la posición de ambos recortes frente
al habla y al cruce, preservando interrupciones, citas y dos órdenes
independientes como controles. Mantener el límite de captura y la autorización
separada de cada pedido. Este ensayo acelerado carece de ASR y acciones.

## Reproducción y huellas

Linux, cuenta `yo`. En el segundo bloque de la [receta](LATE_PRESSURE.md)
insertar `cd "$A"` tras el bucle y antes de `compare` y `verify`. Ambos
verificadores se ejecutaron desde A con los dos commits disponibles en Git.
El bucle termina en B. La comparación desde B quedó sin ensayar.
Para repetir el análisis de ondas distintas desde el commit
`a1e9d868b2a2adca3eb17b56d3436b7fe0be96fe` con esas evidencias exactas
y las mismas rutas de la receta, ejecutar

```bash
python "$V/late_pressure_union.py" "$L" "$D/plan.json" "$D/A.jsonl" \
    "$D/B.jsonl" "$D/report.json" "$D/union.json"
```

Agregar `--verify "$SU"` para recalcular contra el SHA-256 guardado de
`union.json`. La unión verifica el informe original, usa una sola fuente tras
exigir igualdad A/B y vuelve a cotejar los recuentos por distancia en ambas.

- A `9d74becdaadb6b1366dd940e5dff9adcdef2a21b` y B `df00a93aa1dd460bd7927929308d1e090fb2a030`.
- Plan `8c46976e8342befda45e5882396608514a7b1fdd379bed0350bf34977eda7d0f`.
- Observaciones A `f593acd6279a52b8c38caef605c5613d7640a9e5e95197436d759c4081815b17`.
- Observaciones B `b6f08e20b50c8785055c027e5b03279363028b947b4752b1ad6ab3bdfe09fec5`.
- Informe `8e635891ebf96bc5095de5b8a2dd5dedcc127916bb4c121d0c009e6500921579`.
- Unión `4927aaad6e8ec1db5e8c00a42d9deab35d176d8b7953570b6f41b61556a2a640`.
