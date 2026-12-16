# Detección causal de Nexa con contraste entre frases completas

## Prerregistro

**Propuesto, 16 de diciembre de 2026 UTC.** Base
`b2ab0be05e55a04da6f85e11f436a82487df615c`. Experimento acústico sintético
sin permiso de despliegue ni de acción doméstica. Se fija antes de implementar,
entrenar o abrir las evaluaciones. Se conservan el [inventario y la métrica
de v1](WAKE_CONTRAST.md) y la [calibración de v2](WAKE_CONTRAST_V2.md).

**Hipótesis.** Un detector causal con pesos compartidos en el tiempo puede
distinguir la trayectoria acústica de Nexa de la de otro nombre seguido por
la misma orden. En operación basta un pico para disparar. Entrenar contra el
peor pico de cada control puede evitar que muchos cuadros fáciles de fondo
oculten un error. El experimento prueba la combinación de arquitectura y
objetivo. Una diferencia por sí sola no identifica cuál de ambos la causa.

### Una receta fija

1. Volver a generar las 1.548 señales Piper de `wake_contrast_fit`. Conservar
   los 172 textos, las tres voces, los tres perfiles, el emparejamiento, los
   ritmos, las semillas y los 76 cuadros de 80 ms. Usar el extractor OWW
   causal de v1. Cada señal empieza con historial independiente. Solo se
   admiten los pesos verificados de esas voces y del extractor. No hay
   entradas de audio, P12, informes históricos ni bancos en el ajuste.
2. Entrenar desde cero cuatro veces. Primero excluir una voz completa por
   pliegue, con todas sus señales y derivados. Después de calibrar, ajustar
   con las tres voces. Calcular en cada entrenamiento la media y desviación
   poblacional de cada una de las 96 dimensiones sobre todos sus cuadros.
   Dividir por al menos 0,000001 y limitar el resultado a [−6, 6].
3. Proyectar cada cuadro a 24 unidades tanh con una misma matriz. Concatenar
   las últimas 12 proyecciones en orden temporal, aplicar 16 unidades tanh
   y una salida afín. Cada uno de los 65 logits usa exclusivamente su ventana
   de 12 × 96. Las anotaciones temporales solo dan soporte a la pérdida de
   entrenamiento. El modelo exportado ignora posición, texto, sala y voz.
4. Para un conjunto de logits usar `H(x) = τ log Σ exp(x/τ)` y
   `L(x) = H(x) − τ log |x|`, con τ = 0,25. Así L no supera el máximo y H
   no lo subestima. Para cada positivo, P es L en el intervalo de v1
   [0,56, 1,04] s escalado por duración. F es H sobre todos los cuadros
   claramente negativos del positivo, hasta 0,16 s o desde 1,75 s escalados
   por duración en este último extremo. Para cada control, N es H en toda
   la señal. R es N del rival emparejado por voz, continuación, puntuación
   y perfil. Con `s(x) = log(1 + exp(x))` la pérdida por lote es

   `media_positivos[s(−P) + 0,25 s(F) + 0,3 s(1 + R − P)] + media_controles[s(N)] + 0,00005 Σ W²`

   Solo se penalizan matrices, incluidos los pesos de salida. Las transiciones
   ambiguas del positivo no tienen etiqueta. Se incluyen todos los picos de
   rivales, menciones posteriores, nombres aislados y ambiente.
5. Usar float64 y NumPy PCG64 con semilla 20261216 reiniciada en cada
   entrenamiento. Inicializar las matrices en orden con Glorot uniforme y
   los sesgos en cero. En cada época permutar los pares y, por separado, los
   controles restantes. Cada lote incluye 16 pares completos y 11 controles
   adicionales. Cada señal aparece una vez por época. Durante el aprendizaje
   aplicar dropout invertido de 0,15 a las dimensiones de entrada con una
   máscara por señal constante en el tiempo y compartida por cada par.
   Actualizar con Adam, β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸, con corrección de
   sesgo. Hacer 32 épocas con paso `0,0002 + 0,0009 (1 + cos(π e / 31))`
   para e de 0 a 31. Conservar los pesos finales. No explorar hiperparámetros,
   semillas, épocas, cortes o variantes a partir de ninguna evaluación.

### Sellado y bloqueos

- Usar el máximo de todos los logits de cada señal excluida sin dropout.
  Reutilizar sin cambios el corte de v2, con costo negativo doble, mediana
  de las tres raíces, mínimo cero y cota del segundo máximo ambiental de
  cada voz más 0,002. Desplazar únicamente el último sesgo del modelo final
  en `log(9) − corte` y aplicar sigmoide. Verificar el ONNX de entrada
  [1, 12, 96] y salida [1, 1] float32 contra los 100.620 puntajes float64
  de entrenamiento. Exigir error absoluto máximo de 0,00001 y cero cambios
  de cruce a 0,90 float32. Sellar la receta, fuentes, insumos, PCM, vectores,
  picos excluidos, modelos e informe mediante SHA-256 antes de evaluar.
- Comparar siempre con P12 a 0,90 sobre las mismas ventanas como en v2.
  Conservar cruces, tiempos, aciertos, anticipaciones, ganancias y pérdidas
  por ejemplo, distinguiendo menciones con nombre y controles sin nombre.
  Bloquear si hay menos de 98/102 pedidos en ajuste, si bajan los aciertos
  totales frente a P12 o si suben los cruces sin nombre o los prematuros.
  En `guard` exigir además menos de 15/288 cruces sin nombre y mejora
  estricta frente a P12. Abrir `guard` solo tras ajuste aprobado y `holdout`
  solo tras aprobar ambos con la misma cabeza. Repetir las comprobaciones
  de identidad antes y después. La segunda reserva queda cerrada.
- Ejecutar aparte los 528 controles de v2 con su mismo relleno, categorías
  y prueba de igualdad para sufijos idénticos. Comparar también, solo tras
  sellar el resultado de ajuste, las dos regresiones históricas sobre cada
  ejemplo coincidente. Exigir los mismos WAV y la misma referencia P12.
  Un resultado completo bloqueado admite diagnóstico. Ninguno de estos dos
  análisis abre reservas ni modifica el corte.
- Para hablar de mejora sobre una referencia exigir al menos un pedido
  adicional o un cruce sin nombre menos, sin pérdidas netas de pedidos
  ni aumento de cruces sin nombre o anticipados respecto de ella. Informar
  por separado el resultado frente a cada referencia y los bloqueos de v2.
  Un cruce no demuestra ni intención, ni ejecución, ni seguridad doméstica.

### Huellas externas fijadas

| Evidencia | SHA-256 |
| --- | --- |
| Ajuste, manifiesto | `c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da` |
| Guard, manifiesto | `c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07` |
| Holdout, manifiesto | `ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140` |
| Controles, manifiesto | `38983081721c13b084cd6492dda8d7ff9251b50d0e3e135aae32be53bafc922c` |
| Ajuste v1, informe | `f5bd4950e1f20c75cbe9136d53ba2514df3967f1999f8ba54d4a4d02e33217a6` |
| Ajuste v2, informe | `a3f2ed2a5b0140507b2413b82fcc2cde7c58e5d16a3cdba3ef08bfa24db2d4a3` |

## Reproducción

En Linux, ejecutar como `yo` desde el checkout limpio y el entorno local de
v2 con NumPy, SciPy, Piper, ONNX y ONNX Runtime. No se usa GPU. El proceso
limita BLAS a dos hilos y cada sesión ONNX a uno. Fijar `LAB`, `D`, `CONTROLS`,
`V1_TUNE` y `V2_TUNE` a directorios externos a Git. Los dos últimos contienen
los respectivos `run.json` históricos. Todas las salidas deben ser nuevas.

El código de salida 0 indica que terminó la etapa, 3 que la comparación
terminó bloqueada y 2 que la evidencia es inválida o hubo un error. Guardar
los SHA-256 de los informes al terminar cada etapa. La comparación copia el
manifiesto sintético para poder recalcular aciertos, tiempos y bloqueos desde
cada fila antes de abrir otra etapa. El ajuste guarda solo los picos de
calibración sintéticos en orden de inventario para volver a calcular el
corte sin abrir las ondas ni entrenar. El modelo lo incorpora una sola vez. El archivo se llama `wake-nonlinear.onnx`.

```sh
set -eu
umask 077
export PYTHONDONTWRITEBYTECODE=1
RUNNER=tests-v2/voice_lab/wake_nonlinear.py
FIT="$D/nonlinear-fit"
TUNE="$D/nonlinear-tune"
GUARD="$D/nonlinear-guard"
TUNE_MANIFEST=c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da
GUARD_MANIFEST=c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07
HOLDOUT_MANIFEST=ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140
CONTROL_MANIFEST=38983081721c13b084cd6492dda8d7ff9251b50d0e3e135aae32be53bafc922c
nice -n 10 python "$RUNNER" fit "$LAB/assets" "$FIT"
FIT_SHA=$(sha256sum "$FIT/run.json" | cut -d' ' -f1)
TUNE_STATUS=0
nice -n 10 python "$RUNNER" compare "$LAB/assets" "$TUNE" \
  --fit "$FIT/run.json" "$FIT_SHA" --bank "$LAB/tune" "$TUNE_MANIFEST" \
  || TUNE_STATUS=$?
case "$TUNE_STATUS" in 0|3) true ;; *) exit "$TUNE_STATUS" ;; esac
TUNE_SHA=$(sha256sum "$TUNE/run.json" | cut -d' ' -f1)
nice -n 10 python "$RUNNER" controls "$LAB/assets" "$D/nonlinear-controls" \
  --fit "$FIT/run.json" "$FIT_SHA" --controls "$CONTROLS" "$CONTROL_MANIFEST"
nice -n 10 python "$RUNNER" history "$D/nonlinear-history" \
  --fit "$FIT/run.json" "$FIT_SHA" --tune "$TUNE/run.json" "$TUNE_SHA" \
  --v1 "$V1_TUNE/run.json" --v2 "$V2_TUNE/run.json"
if [ "$TUNE_STATUS" -ne 0 ]; then exit "$TUNE_STATUS"; fi
nice -n 10 python "$RUNNER" compare "$LAB/assets" "$GUARD" \
  --fit "$FIT/run.json" "$FIT_SHA" --qualified "$TUNE/run.json" "$TUNE_SHA" \
  --bank "$LAB/guard" "$GUARD_MANIFEST"
GUARD_SHA=$(sha256sum "$GUARD/run.json" | cut -d' ' -f1)
nice -n 10 python "$RUNNER" compare "$LAB/assets" "$D/nonlinear-holdout" \
  --fit "$FIT/run.json" "$FIT_SHA" --qualified "$TUNE/run.json" "$TUNE_SHA" \
  --guard "$GUARD/run.json" "$GUARD_SHA" --bank "$LAB/holdout" "$HOLDOUT_MANIFEST"
```

`history` no vuelve a inferir. Reconstruye las métricas de los tres informes
contra el manifiesto fijado, exige igualdad del primer cruce y del pico P12
por WAV y calcula las diferencias del candidato contra cada cabeza en
`comparisons`. La condición `improved` es descriptiva. Consultar siempre
`candidate_blockers`. Los cruces en controles son conteos de señales
sintéticas con voces compartidas. No permiten inferir falsos positivos por
hora de escucha ni rendimiento en una sala real.
