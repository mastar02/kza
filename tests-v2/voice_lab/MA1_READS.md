# MA1-R · Dos lecturas por intervalo del banco MA1

**Estado** `proposed` · 16 de diciembre de 2026 UTC. Extiende
[MA1](MAC_TRANSFER.md) sólo en la verificación de insumos. La generación
en `4d001d7f` se ejecutó dos veces en el mismo Mac. Coincidieron los
640 WAV y ambos manifiestos. Esto no implica que otros paquetes de voz
o sistemas operativos sinteticen los mismos bytes. La entrada comparada
es el banco sellado. Los archivos permanecen privados fuera de Git.

- Manifiesto `657dc9b9ef2a62dfc8d090669558528c0953ca038d9953c8db49813754277e2b`.
- Inventario en orden de receta `d6b19aaf3e42ac686ef2ed4be46db12a66f8cc9b7fc353c4afea7e15ba92a784`.
- Validación reforzada en `8425c7ad`. Exigir, además de huellas y
  geometría, al menos una muestra no nula por cuadro, sin alcanzar los
  dos extremos S16. Las dos mitades de una frase con pausa están
  recortadas y cada una tiene al menos una muestra.
- Productor de captura `024652b7bbf7816c69f635626bcb8579c1374290`.
  Sin cambios en producción. Se añadió al adaptador de pruebas el par
  (manifiesto, cantidad). Validar todas las tramas de ambos brazos con
  su caché nativa y los modelos fijados antes de leer.

Usar `ma1_reads.py ROOT ROOT/ma1-rc47ma1r1 --capture rc47ma1b1 PIN`
como `yo` en el entorno desconectado del laboratorio. `ROOT` debe ser
una carpeta absoluta privada fuera de Git. GPU 0 con exclusión entre
experimentos, holgura de memoria y presupuesto térmico de KS2. Conservar
todas las primeras entregas y las posteriores, también los fallos. Una
señal sin recortes permanece en el denominador. Compartir una lectura
sólo cuando coincidan el intervalo y su señal. Mantener el desplazamiento
de 320 ms y los dos textos de Turbo, la evidencia auxiliar de la captura
y los parámetros fijos de KS2. Repetir con `--seal SHA256` sin inferencia.
Exigir ambos éxitos, las mismas dependencias y las cantidades reconstruidas.

El informe no autoriza actuar. Para TR1 congelar la huella de lectura
y la de captura antes de simular la casa. Conservar ambos Brain y las
cuatro condiciones de estado de [MA1](MAC_TRANSFER.md). No cruzar
lecturas de otros bancos aunque coincidan el texto o el número de voz.
Si se interrumpe la síntesis o la medición, desechar el resultado
incompleto y repetir desde un destino libre, sin agregar reintentos
al mismo denominador. Los tiempos no deben interpretarse como retardo
del sistema doméstico.
