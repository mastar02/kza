# EA13 · Transcribir una vez cada corte de la comparación de cierres

**Estado propuesto, 16 de diciembre de 2026 UTC.** Ensayo de laboratorio.
Las ondas, textos y pulsos son sintéticos. Los recibos deben proceder de la
casa simulada. El informe no autoriza acciones ni selecciona un modelo.

Se fijan tres variantes antes de conocer resultados de ejecución en EA3.
B conserva el último cuadro con voz al comenzar la vigilancia de la cola.
F permite una prórroga de captura temprana. G la restringe a los inicios
breves de la vía principal. Ver [EA2](BOUNDARY.md) y [EA3](ENDPOINT_RESERVE.md).
Usar la activación acústica propia de cada onda, sin pulsos inyectados.
Comparar por separado el perfil habitual y H90 de laboratorio. No trasladar
los resultados de H90 a las habitaciones de la casa.

1. Ejecutar la captura nativa con los tres cierres. Exigir las huellas de
   los manifiestos y de cada lote, los SHA de Git y la misma caché de
   inferencias por banco. En EA1 usar ajuste, controles y primer contraste
   por separado. En EA3 conservar los 384 pares incluso sin detecciones.
   Son frases nuevas con condiciones repetidas y algunas voces conocidas.
2. Sobre las ondas de cada banco, usar Turbo neutral, español, haz cinco,
   FP16 en GPU 0. Mantener la primera lectura completa y otra con 320 ms
   de ceros al inicio. Compartir inferencia únicamente para la misma
   onda y los mismos límites con iguales muestras. Conservar canal, cola,
   inicio perdido, árbitro y segunda lectura acústica de cada entrega.
   No usar palabras esperadas para seleccionar cortes o lecturas.
3. Revalidar las lecturas, ejecutar Brain aislado y conservar los POST
   simulados. Medir por perfil y caso la primera respuesta o acción exacta
   y si estaba íntegro el primer recorte. Desglosar también silencios,
   propuestas, controles admitidos, efectos, duplicaciones y cambios
   emparejados. Las latencias compartidas no miden concurrencia del hogar.
4. Una respuesta sobre información incompleta, nuevos efectos en controles,
   duplicaciones o pérdidas de pedidos válidos impiden promover un cambio
   de cierre. La validación acústica no exime de la prueba de seguridad
   de EA2. Este ensayo no habilita promociones por sí solo.

Los argumentos de cada brazo son letra, nombre del lote, commit y
SHA-256 de `output.pins`. El análisis comprueba las huellas antes de
leer y después de generar. Solo `report.json` indica un lote completo.
Una salida interrumpida queda sin sello y no se reutiliza.

```sh
python -B tests-v2/voice_lab/endpoint_reads.py "$L" "$L/ea13-trial" \
  --bank ea3 --arm b "$B" "$B_GIT" "$B_PIN" \
  --arm f "$F" "$F_GIT" "$F_PIN" --arm g "$G" "$G_GIT" "$G_PIN"
```

Para verificar sin inferencia agregar `--verify` y el sello impreso.
Guardar en directorio privado fuera de Git. La entrada está limitada
a manifiestos sintéticos concretos. La marca de integridad verifica
procedencia y correspondencia, sin certificar la corrección del texto.
