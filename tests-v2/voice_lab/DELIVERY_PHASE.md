# FT69. Media ventana de salto y un lector independiente

## Motivo

Turbo recibe las órdenes primarias de FJ2 sin el verificador de las
activaciones alternativas. En BA1 entregó cuatro de los seis apagados
literales de luz. Aun con cobertura de la región anotada, no obtuvo la
acción en ninguno. Se desconoce si el inicio de una ventana de entrada
influyó en los errores del nombre y del verbo.

El extractor local de Faster Whisper y el preprocesador del modelo
especifican 16.000 muestras por segundo, FFT de 400 muestras y un paso
de 160. Los 160 y 320 ms de silencio probados en FT64 mantienen la fase
del salto. Un desplazamiento de 5 ms la mueve medio paso. Este ensayo
cambia también la cantidad de silencio y el contexto del borde. No
permite atribuir todo el efecto a la fase.

## Comparaciones fijadas antes de leer los resultados

Se conservan las 1.204 posiciones del banco sintético para los
denominadores y las 312 primeras publicaciones para las dos lecturas.
Son 132 pedidos y 180 controles. La señal procede de la captura de
FJ2, con cada corte, veto y sala originales. Ningún dato de contenido
elige el perfil.

| Brazo | Ceros previos | Ceros posteriores | Lector |
| --- | ---: | ---: | --- |
| native | 0 | 0 | Turbo COMMAND |
| left5 | 80 | 0 | Turbo COMMAND |
| left160 | 2.560 | 0 | Turbo COMMAND |
| left165 | 2.640 | 0 | Turbo COMMAND |
| parakeet | 5.120 | 5.120 | Parakeet TDT de audiod |

La comparación principal es `left165` contra `native`. También se mide
el paso de 0 a 5 y de 160 a 165 ms. Se rota el orden de las cuatro
lecturas de Turbo para cada posición y se repite en orden inverso.
El trabajador usa el contrato de FT64. Parakeet recibe el mismo margen
que el verificador de activaciones alternativas. Sus dos pasadas se
cargan y calientan por separado. En las primarias es una prueba fuera
de línea. En las alternativas no representa un segundo verificador
independiente del que ya se usó durante la captura.

Se informa la tasa de error de palabras sobre las entregas y se
contabilizan aparte todas las ausencias. Se comparan los perfiles por
posición y se preservan ganancias y pérdidas en ambas direcciones.
El router sólo describe una propuesta a partir del texto, incluso si
falta un veto posterior. Una lectura vacía cuenta como omisión. Una
coincidencia tipada puede ocultar una negación perdida, una cita o un
cambio de tiempo verbal. La lectura completa y el riesgo sobre los
controles se miden por separado.

Descartar como reemplazo general si no se recuperan pedidos de forma
repetible, si se pierden aciertos previos o si aparecen propuestas de
cambio adicionales sobre controles. Aun si mejora la lectura, exigir
comprobación nueva en la cadena íntegra, con sus permisos, sus vetos y
la respuesta de continuidad de la misma captura. Un televisor puede
producir texto idéntico en ambos motores. Una conversación ambiental
nunca autoriza una acción. BA1 ya se había observado y este ensayo no
constituye una validación independiente.

## Ejecución

En Linux usar el entorno privado de FT64 fuera del repositorio, los
activos sintéticos, el ejecutable release de `voice_lab` con
`journey-lab` y el ejecutable release de `transfer_router` del mismo
código Rust. Registrar por separado revisión y SHA-256. La adquisición
del verificador usa CPU. La del trabajador de transcripción requiere
el turno exclusivo de GPU del laboratorio. Reservar la GPU de la casa.

```sh
python -BsuP -m delivery_phase_run "$L" "$binary" "$pin" verifier --preflight
cpu=$(python -BsuP -m delivery_phase_run "$L" "$binary" "$pin" verifier)
python -BsuP -m delivery_phase_run "$L" "$binary" "$pin" verifier --verify "$cpu"
python -BsuP -m delivery_phase_run "$L" "$binary" "$pin" turbo --preflight
gpu=$(python -BsuP -m delivery_phase_run "$L" "$binary" "$pin" turbo)
python -BsuP -m delivery_phase_run "$L" "$binary" "$pin" turbo --verify "$gpu"
join=(--join "$router" "$router_pin" "$cpu" "$gpu")
out=$(python -BsuP -m delivery_phase_run "$L" "$binary" "$pin" report "${join[@]}")
python -BsuP -m delivery_phase_run "$L" "$binary" "$pin" report "${join[@]}" --verify "$out"
```

Guardar los sellos fuera de los resultados. Cada verificación reconstruye
el informe correspondiente. La verificación de `report` vuelve a calcular
el recorrido textual en ambos sentidos sin abrir los motores de voz.
Las mediciones de CPU y GPU cubren diferentes etapas. Ninguna incluye
la espera de la persona, la adquisición en vivo o el tiempo del hogar.
