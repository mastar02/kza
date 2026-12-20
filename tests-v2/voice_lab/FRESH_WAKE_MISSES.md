# WT129 · Pérdidas de publicación en VD86

Propuesta de laboratorio sobre el banco sintético ya observado. Una sola
lectura por posición, sin ejecutar el detector, reconocer texto ni acceder a
dispositivos. El análisis describe el punto alcanzado en una traza. No prueba
una causa física ni autoriza acciones o cambios de sensibilidad.

## Entradas y reproducibilidad

Se acepta únicamente el informe FT97-V de VD86 con SHA-256
`68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253`.
Se reconstruyen VD86-M y FT97-V completos, en ambos sentidos y con sus
validadores originales. Se mantienen los huecos y los vetos. Los relojes
excluidos por la comparación de VD86-M conservan sus validaciones y sus
archivos siguen sujetos a las huellas originales.

La métrica WT129-C v1 tiene SHA-256
`1688eae4324493f064c41fe3d1640d08fbb0111d54db3d4a048f2cf861febbf3`.
El nuevo resumen fija la huella del protocolo y de las fuentes, las versiones
de Python y NumPy y las declaraciones de binario de los dos ensayos. Estas
últimas no identifican por sí solas al proceso que produjo las trazas.
El cotejo exige contenido idéntico de las fuentes e inventarios estables
de las entradas durante el cálculo.

## Denominadores y tiempos

Las 1.536 posiciones corresponden a 768 pedidos y 768 controles. Se informa
el subconjunto de 24 pedidos literales de apagado local. Cada posición aporta
una vez a cada estrato aplicable. Los estratos se solapan y las dos pasadas
no añaden votos. Rige la etapa más avanzada observada entre ausencia de onda,
sin cruce, cruce sin detección, detección sin publicación y publicación.
La vía del primer clip y los cruces de ambas vías en la onda completa se
registran por separado. Los indicadores de veto pueden coincidir.

El pico por vía usa su primera aparición. Un pico cero cuenta para el nivel
y carece de instante. Se expresa el fin del cuadro de 80 ms del pico y del
primer cruce respecto del inicio nominal y del inicio activo. Se conservan
signos y denominadores propios. Las marcas caen en múltiplos de 320
muestras a 16 kHz, de modo que los milisegundos son exactos. No se deduce quién habló en una mezcla.

La sensibilidad compara sólo cruces primarios a 0,20, 0,30 y 0,40 con
comparaciones inclusivas en f32 y referencia 0,40. La segunda vía conserva
0,55 y sus condiciones acústicas propias. Un cruce adicional puede coincidir
con un cruce secundario o una publicación previa. Se cuentan también los
controles expuestos, sin convertir los cruces en admisiones o aciertos.

## Ejecución

```sh
python -BsuP -m fresh_wake_misses_run ROOT FT97_PIN
python -BsuP -m fresh_wake_misses_run ROOT FT97_PIN --verify SEAL
```

La primera ejecución crea exclusivamente `ROOT/wt129-vd86/summary.json`
en almacenamiento privado y devuelve su SHA-256. No reemplaza resultados.
La segunda reconstruye y compara los bytes completos sin escribir. No se
guardan textos, señales, identificadores de casos ni tiempos por posición.
