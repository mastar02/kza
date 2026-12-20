# WT127. Primera entrega de un pedido con y sin la confianza propia de CT2

Protocolo de laboratorio del 20 de diciembre de 2026, fijado antes de leer las
seis salidas CT2 de WT102. BA1 ya se usó en el desarrollo. Ninguna partición
constituye una validación independiente de los ajustes. Ningún resultado
autoriza a un modelo ni a un dispositivo.

## Pregunta y población

FT82 sustituyó palabras con una decodificación voraz y conservó tres números
del lector original. Medir por separado cuánto cambia al sustituir texto con
el lector CT2 de KZA y cuánto cambia al usar sus tres números también.
Los 1204 guiones están fijados aunque la adquisición FJ2 no haya publicado.
En la comprobación de geometría previa, 312 primeras entregas coincidieron
en ambos orígenes y en 892 posiciones ambos carecían de entrega. Mantener los
222 pedidos y 982 controles en los denominadores externos. Separar los seis
apagados literales del resto y mostrar los grupos de reserva. El porcentaje
interno de cada grupo tiene como denominador las entregas de ese grupo.

## Intervención

- Repetir en cada sentido el lote FT82 original, la lectura nativa y los tres
  brazos con palabras voraces. Exigir identidad binaria de entradas y recibos
  frente a los cinco lotes anteriores de cada recorrido y recomputar la tabla
  FT82 completa con sus dieciséis recibos sellados.
- Usar sólo la vista nativa de WT102 después de validar los 2720 recortes
  únicos de cada cinta y la misma posición de cada guion. Cada brazo
  `base`, `wla1` y `wla2` tiene dos intervenciones CT2. `*_text` conserva la
  confianza histórica. `*_full` usa exactamente texto, logprobabilidad
  media, compresión y probabilidad de ausencia de habla de la misma llamada.
  Una lectura vacía sigue vacía. CT2 no acredita fin de decodificación.
- Sólo `original` conserva el fin de voz histórico. El resto usa la prueba
  FT68 de ese sentido. Mantener el prefijo, reloj, habitación, sombra,
  modelo silencioso y permisos de FT82. Sin segunda lectura, rescate por
  recortes alternativos, acciones físicas ni clientes de la casa.
- Las dos pasadas repiten los guiones. Informar tanto cada dirección como
  la intersección de éxitos y la unión de riesgos por posición, admisiones
  en controles, efectos con evidencia incompleta, ausencias, duplicados,
  intentos sin confirmar y respuestas de consulta. Comparar cada brazo
  completo con su versión de texto, su lector voraz y el control nativo.
  Un efecto con cobertura parcial impide promover esa opción. El mismo
  límite rige para una acción indebida o duplicada. El informe solo mide
  la respuesta del doble a una lectura guionada.

## Reproducción

Usar tres worktrees limpios y los activos sintéticos locales, fuera de Git.
El primero contiene WT102 (`d11eea34dd5334bccfee16bcf56c516b2b338f49`), el
segundo el ejecutable FT82 (`44a446663950421892c34bedf2542aa93c7eb1a8`) y el
tercero el evaluador WT127. Fijar `PYTHONPATH` en orden con los paquetes
del trabajador y laboratorio de WT102, luego el laboratorio WT127. Así el
lector y sus verificadores siguen en la revisión que emitió las cintas.
Usar la cuenta de desarrollo, un entorno offline de CPU del laboratorio,
`CUDA_VISIBLE_DEVICES` vacío y los modelos montados en modo local.
Conservar los seis SHA-256 externos en orden de adquisición.

```sh
python -BsuP -m ct2_delivery_run "$LAB" "$FT82" "$ECHO" --preflight
python -BsuP -m ct2_delivery_run "$LAB" "$FT82" "$ECHO" "${PINS[@]}"
python -BsuP -m ct2_delivery_run "$LAB" "$FT82" "$ECHO" "${PINS[@]}" --verify "$SEAL"
```

La primera orden valida inventarios, procedencia, las observaciones y un
lote testigo del doble. La segunda publica un único resumen con huellas y
contadores, sin transcripciones. La tercera repite la medición completa y
exige los mismos bytes. No se aceptan rutas a audio, entradas de producción,
modelos arbitrarios, archivos parciales ni sobrescrituras.
