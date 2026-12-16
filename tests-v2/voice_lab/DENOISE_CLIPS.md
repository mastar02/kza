# DN1 · Atenuación espectral conservadora en los mismos recortes

## Protocolo previo al ensayo

La pregunta es si una única reducción de ruido preserva mejor el nombre
inicial y el verbo «apagá». El ensayo sólo mide reconocimiento local en
recortes sintéticos. Los bancos se usaron antes. La reserva ciega queda
intacta. Ninguna lectura pasa a Brain, a una cuenta de servicio o a la casa.

### Inventario y comparación

Congelar los 977 recortes de [PHASE_REPEAT](PHASE_REPEAT.md#inventario-cerrado)
con los cuatro SHA-256 de `phase_repeat_inputs.PINS` vigentes en
`78376047b5b6e1f0c0d042030e10df9d21000851`. En orden, son 112 de
`tune`, 185 de `guard`, 152 de `holdout` y 528 de `controls`. Validar
cada manifiesto, grilla, recorte, primera lectura, fuente y modelo antes
de inferir y al cierre. Rechazar faltantes, repeticiones, cambios de
orden, mezclas de bancos, números no finitos y claves JSON repetidas.

Usar como referencia principal la primera lectura neutra fijada en el
archivo H90 o `plain`. Medir también una lectura neutra nueva de los
mismos bytes para controlar la deriva. Ejecutar una vez por recorte
`neutral` y `dn1`. En los índices pares de cada conjunto comienza
`neutral`, en los impares comienza `dn1`. Un proceso, una carga local
de Turbo FP16 en GPU 0, dos hilos CPU, español, haz 5, opciones `plain`
de PHASE_REPEAT y los mismos dos calentamientos de ceros. Registrar los
dos órdenes y la discrepancia entre archivo y neutro actual. No cambiar
el filtro según el resultado de un banco.

### Único tratamiento

- Entrada mono 16 kHz F32LE que proviene exactamente de S16 dividido
  por 32768. Rechazar ceros negativos y muestras ajenas a la grilla.
  Calcular en unidades S16 con NumPy en precisión doble.
- Ventana de 512 muestras con salto de 256. Extender por simetría
  incluyendo el borde, 256 muestras a la izquierda y
  `256 + (-N mod 256)` a la derecha. Aplicar
  `sin(pi * (j + 0,5) / 512)` tanto en análisis como en síntesis.
- FFT real por cuadro. Para cada frecuencia estimar el piso de potencia
  con el elemento de índice `(m - 1) // 5` de las potencias ordenadas
  de los `m` cuadros con al menos una muestra distinta de cero. Usar
  piso cero si hay menos de cinco. Excluir silencios digitales evita
  confundir relleno con el piso del entorno.
- Para potencia P y piso Q, ganancia
  `sqrt(max(0,25, 1 - 0,75 * Q / max(P, 1e-20)))`.
  Suavizar una vez entre frecuencias adyacentes con pesos
  `[1, 2, 1] / 4` y replicar los extremos. Conservar la fase.
  La ganancia espectral queda entre 0,5 y 1. El piso usa el recorte
  completo, así que el coste medido corresponde a trabajo diferido.
- Invertir la FFT, aplicar la ventana, sumar solapes y dividir por
  la suma de ventanas al cuadrado. Quitar sólo la extensión interna.
  Redondear una vez al par y saturar a S16, contabilizando desbordes
  previos y extremos finales. Devolver exactamente N muestras F32LE
  en las mismas posiciones. Omitir normalización, estiramiento,
  relleno de contexto, VAD y selección de fragmentos.
- Validar con ganancia unidad, silencio, impulsos en ambos extremos,
  ambas polaridades, ruido determinista y longitudes fuera de grilla.
  La unidad debe reproducir bit a bit la entrada. Es una calibración
  de CPU, ajena a la comparación de motores.

### Medidas y criterio

Publicar cada conjunto por separado. Comparar DN1 con ambas referencias
y el neutro nuevo con el archivo. Usar `measure.words`, distancia de
edición y las observaciones y vetos de `time_origin_score`. Contar por
separado ganancias, pérdidas y saldo. Incluir denominadores y los
cambios por recorte para poder distinguir los dos sentidos de un saldo.

- Resultado primario en los pedidos cuya única forma verbal del léxico de
  encendido y apagado es `apaga`. Exigir `nexa` como primera palabra y la
  secuencia verbal exacta. Registrar aciertos sobre recibidos y sobre todos
  los pedidos de ese grupo. Desglosar también apagados, encendidos y todos
  los pedidos. Sólo cuenta el primer recorte entregado de cada pedido.
- Medir WER en pedidos recibidos y con omisiones completas, texto exacto
  normalizado, nombre, verbo, primera palabra tras el nombre, dirección y
  negaciones. Separar cortes y recortes adicionales, negativos con y sin
  nombre, controles positivos, rivales, prefijos dañados y contexto.
  No asignar texto completo a un prefijo dañado. Informar WER de controles
  sólo sobre referencias íntegras.
- Conservar todos los vetos de TIME_ORIGIN por fila, incluidos direcciones
  opuestas, pérdida de negaciones o correcciones, falsos nombres y órdenes
  añadidas en controles. Añadir veto por nuevo encendido o apagado dirigido
  opuesto en controles, por ganar una negación en un pedido antes correcto
  en ese aspecto y por toda saturación necesaria en DN1.
- Justificar otra medición sólo si DN1 aumenta estrictamente los aciertos
  primarios frente a **ambas** referencias en tune y holdout, sin empeorar
  WER de pedidos en ningún banco ni incurrir en vetos en ninguna fila
  frente a ninguna referencia. Informar los aciertos primarios ganados en
  común y perdidos frente a cualquiera. Un conjunto vacío o sin mejora
  demostrable en el criterio primario no habilita otra medición.
- Registrar huellas de entradas y salidas, coste de preparación,
  decodificación, total y CPU p50, p95 y p99, máximos de memoria observados,
  carga y calentamiento. Verificar en CPU a partir del SHA-256 externo de
  `run.json`, reconstruyendo los dos PCM, unión, métricas y resúmenes.
  La verificación conserva las inferencias y tiempos registrados. No
  acredita su origen por sí sola ni vuelve a ejecutar la GPU.

Las tasas son descriptivas. Las voces sintéticas se repiten y los pedidos
omitidos por captura no se pueden recuperar en esta etapa. El resultado
no autoriza despliegues, permisos ni conclusiones sobre acciones reales.
