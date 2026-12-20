# FT122. Descartes de la vía secundaria al repetir diez controles de BA1

## Qué pregunta responde

En 982 controles sin orden válida cambió la entrega de cinco casos al
comparar la referencia de código 2.5.52 con 2.5.60. Ambos recorridos
seleccionaron escritorio una vez en cada uno de los cinco casos. En el
primero hubo entrega secundaria y rechazo de la vía adicional. En el
segundo hubo un descarte contado antes de la entrega. Este ensayo busca
reproducir la ausencia y, si se repite con el registro habilitado, observar
en qué etapa y con qué motivo se cuenta. No hay información suficiente
para atribuir un motivo retrospectivo.

## Selección fijada antes de habilitar el registro

El sello de la comparación de controles es
`e550f7bfd166aeddfb46e6363bf35b85e3ed446fa597b164ddcb560c3f382bd3`.
Se tomaron las cinco diferencias de entrega en el orden de BA1 y cinco
referencias con una entrega de tipo 5 en los dos recorridos. Para las
referencias se exigió pertenencia al panel de 312 entregas de FT68,
igualdad de los contadores comparados de escritorio, una detección y
selección, al menos un cruce adicional, ninguno primario y cero descartes.
Se excluyeron variantes de los cinco originales y, después de elegir una
referencia, las demás variantes del mismo original. Entre los candidatos
restantes se priorizó en orden la misma partición, la misma clase de
control, el mismo perfil acústico, la menor distancia en muestras y el
identificador. La lista completa está en `delivery_tail_repeat.PAIRS`.

No había una referencia elegible de ajuste para la primera onda.
Se usó una de la serie de guardia. Las cuatro restantes conservan
partición. Las parejas no siempre comparten clase o distancia. Éste es
un diagnóstico condicionado por resultados ya vistos. Cada par mantiene
su etiqueta. Ninguna fila de validación pasa al ajuste ni constituye una
evaluación independiente de una mejora.

## Repetición aislada

Ambos ejecutables usan `journey-lab`, la ruta de FT68 y el prefijo
original. Se reconstruyen las mismas cuatro salas sintéticas por caso,
con una sola pista activa. No se conecta ningún micrófono, servicio
de la casa ni cliente de transcripción externo. El verificador secundario
nativo sí corre en CPU. No se usa la GPU. El consumidor pide el final de
cada entrega. No corre el intérprete doméstico. El registro de una
entrega en este ensayo no significa que la orden hubiera sido admitida.

| Bloque | Binario | Orden | Motivos por sala |
| --- | --- | --- | --- |
| af | original 2.5.60 | directo | sin instrumentación |
| bf | prueba FT122-D | directo | observados |
| br | prueba FT122-D | inverso | observados |
| ar | original 2.5.60 | inverso | sin instrumentación |

Cada proceso recibe un entorno explícito. Sólo los dos bloques centrales
reciben `FT122_DROP_RECEIPT=1`. La prueba nativa se suscribe al trabajo
de cada sala durante su ejecución, aunque cambie de hilo. Espera a todos
los trabajadores y al cierre del verificador antes de comparar el número
de eventos con el contador de la sala. El verificador de Python exige los
37 pares de etapa y causa admitidos sin `voice-lab`. Excluye tres causas
que sólo se compilan con esa opción. El ensayo se invalida ante una causa
desconocida o un recuento incongruente. Los motivos válidos con idéntica
cardinalidad no identifican por sí solos qué proceso los produjo. Por eso
se conserva el sello externo del índice con cada bloque y su orden.

Con el directorio de evidencia privada y los dos árboles limpios que
contienen los binarios de prueba fijados en `TARGETS`, ejecutar desde el
checkout del lector y con `tests-v2/voice_lab` en `PYTHONPATH`.

```sh
python -m delivery_tail_repeat "$LAB" --original "$A" --trace "$B" --preflight
python -m delivery_tail_repeat "$LAB" --original "$A" --trace "$B" --acquire "$PLAN"
python -m delivery_tail_repeat "$LAB" --verify "$SELLO"
```

`PLAN` es el resumen devuelto por la primera llamada y `SELLO` el de
la segunda. La adquisición exige una carpeta de salida nueva. La
comprobación vuelve a calcular el informe con las cuatro pruebas
selladas, las mismas fuentes y el inventario de referencia completo,
sin volver a invocar los ejecutables.

## Interpretación

En `ft122-repeat/per_case.json` se conservan los órdenes de publicación
y las advertencias de FT68. La ausencia de un recibo puede coincidir
con un contador de publicación positivo. Revisar en particular
`publication_mismatch`, `incomplete_frames` y el conteo por sala.
Los tiempos están en microsegundos. El p95 usa rango entero superior
sobre las tramas disponibles, incluidas las de una captura incompleta.
Una lista de motivos vacía en un bloque instrumentado corresponde a
cero descartes. Un valor nulo en el brazo original indica que la causa
se desconoce. La secuencia de causas conserva el orden dentro de cada sala.

Dos repeticiones por condición no estiman tasas de fallos ni demuestran
que un retardo sea la causa de un descarte. El registro puede modificar
los tiempos de ejecución. Un cambio de publicación sin cambio de efecto
doméstico tampoco demuestra una mejora de la comprensión.
