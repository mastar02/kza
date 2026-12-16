# SC2 · Comprobaciones previas al ajuste

El 16 de diciembre de 2026, después de fijar [el protocolo](SPANISH_ADAPTER.md)
en `d5a4e810` y antes de extraer características o entrenar, se
identificaron dos límites en la definición de la medición.

1. VP1-D usa Piper. LQ1 comparte voces de ese sintetizador. Identificar
   las coincidencias de modelo, voz, señal y texto. Una coincidencia de
   señal con el entrenamiento invalida la medición. No llamar reservada
   por voz a toda la colección. Presentar los tres bancos por separado.
2. Los indicadores históricos de Q17 omiten «apagad», «prended» y
   «encended». Mantenerlos y añadir un diagnóstico independiente para
   inversiones frente a la referencia y exposiciones nuevas de controles
   con un solo verbo de esas formas. Un riesgo de la base ya contado con
   un verbo singular no es un riesgo nuevo de la variante plural. Este
   diagnóstico no añade aciertos. Una alerta impide recomendar la variante.

El orden numérico es FP32. Fijar dos hilos intraoperación, uno entre
operaciones, los algoritmos deterministas de PyTorch y el proveedor CPU.
No incluir en la latencia de una lectura el tiempo para comprobar la ruta
voraz de la red sin ampliar. Informar por separado el tiempo de ajuste.
